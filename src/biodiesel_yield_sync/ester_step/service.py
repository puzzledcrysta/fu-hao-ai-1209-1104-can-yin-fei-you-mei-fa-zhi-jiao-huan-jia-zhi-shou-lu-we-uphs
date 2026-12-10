"""Gradient clipping, lipase activity-decay scheduling, and version-pinned commits."""

from __future__ import annotations

import math
from decimal import Decimal, localcontext
from typing import Sequence

from biodiesel_yield_sync.acid_gate.contracts import GateArbitrationResult
from biodiesel_yield_sync.ester_step.contracts import (
    EsterStepError,
    StepConfig,
    StepOutcome,
)
from biodiesel_yield_sync.kettle_store.contracts import (
    EnzymeProfile,
    FameCheckpoint,
    OptimisticLockConflictError,
    ProfileVersionMismatchError,
)
from biodiesel_yield_sync.kettle_store.service import KettleStore
from biodiesel_yield_sync.reactor_sum.contracts import GradientAccumulator


def compute_decayed_lr(
    base_lr: float,
    activity_decay: float,
    step_count: int,
    min_lr: float = 0.004,
) -> float:
    """Adjust step size smoothly according to cumulative lipase-cycle activity decay."""
    if base_lr <= 0.0:
        raise EsterStepError("base_lr must be positive")
    if activity_decay < 0.0:
        raise EsterStepError("activity_decay must be non-negative")
    if step_count < 0:
        raise EsterStepError("step_count must be non-negative")
    decayed = base_lr / (1.0 + activity_decay * step_count)
    return max(min_lr, decayed)


def clip_gradient_vector(
    mean_grads: Sequence[float],
    mean_bias_grad: float,
    max_norm: float,
) -> tuple[tuple[float, ...], float, float, float, bool]:
    """Apply deterministic L2 norm clipping across weight and bias gradients."""
    if max_norm <= 0.0:
        raise EsterStepError("max_norm must be strictly positive")
    combined = [float(g) for g in mean_grads] + [float(mean_bias_grad)]
    raw_norm = math.sqrt(math.fsum(g * g for g in combined))
    if not math.isfinite(raw_norm):
        raise EsterStepError("Encountered non-finite gradient norm during clipping")
    if raw_norm <= max_norm or raw_norm == 0.0:
        return tuple(combined[:-1]), combined[-1], raw_norm, raw_norm, False

    ratio = max_norm / raw_norm
    clipped = [g * ratio for g in combined]
    clipped_norm = math.sqrt(math.fsum(g * g for g in clipped))
    return tuple(clipped[:-1]), clipped[-1], raw_norm, clipped_norm, True


def compute_next_parameters(
    checkpoint: FameCheckpoint,
    accumulator: GradientAccumulator,
    profile: EnzymeProfile,
    config: StepConfig | None = None,
) -> tuple[tuple[float, ...], float, float, float, float, bool]:
    """Derive updated FAME yield weights and bias from a deterministic accumulator."""
    step_cfg = config or StepConfig()
    step_cfg.validate()

    if accumulator.profile_version != profile.profile_version:
        raise ProfileVersionMismatchError(
            f"Accumulator profile '{accumulator.profile_version}' mismatches active profile '{profile.profile_version}'"
        )
    if checkpoint.profile_version != profile.profile_version:
        raise ProfileVersionMismatchError(
            f"Checkpoint revision {checkpoint.revision} belongs to '{checkpoint.profile_version}', "
            f"not active profile '{profile.profile_version}'"
        )
    if accumulator.active_lot_count <= 0 or accumulator.volume_tick <= 0:
        raise EsterStepError("Cannot step model parameters with zero active accepted feedstock volume")
    if len(checkpoint.weights) != len(accumulator.grad_ticks):
        raise EsterStepError("Checkpoint weight dimension does not match gradient accumulator dimension")

    effective_lr = compute_decayed_lr(
        base_lr=step_cfg.base_lr,
        activity_decay=profile.activity_decay,
        step_count=checkpoint.step_count,
        min_lr=step_cfg.min_lr,
    )
    mean_grads = accumulator.mean_gradients()
    mean_bias_grad = accumulator.mean_bias_gradient()
    clipped_grads, clipped_bias, raw_norm, clipped_norm, was_clipped = clip_gradient_vector(
        mean_grads=mean_grads,
        mean_bias_grad=mean_bias_grad,
        max_norm=step_cfg.grad_clip_norm,
    )

    updated_weights: list[float] = []
    with localcontext() as ctx:
        ctx.prec = 34
        d_lr = Decimal(str(effective_lr))
        d_l2 = Decimal(str(step_cfg.l2_reg))
        bound = Decimal(str(step_cfg.max_weight_abs))

        for w_val, g_val in zip(checkpoint.weights, clipped_grads):
            dw = Decimal(str(w_val))
            dg = Decimal(str(g_val))
            next_w = dw - d_lr * (dg + d_l2 * dw)
            if next_w > bound:
                next_w = bound
            elif next_w < -bound:
                next_w = -bound
            updated_weights.append(float(next_w))

        next_bias_dec = Decimal(str(checkpoint.bias)) - d_lr * Decimal(str(clipped_bias))
        if next_bias_dec < Decimal("0"):
            next_bias_dec = Decimal("0")
        elif next_bias_dec > Decimal("100"):
            next_bias_dec = Decimal("100")
        next_bias = float(next_bias_dec)

    return tuple(updated_weights), next_bias, effective_lr, raw_norm, clipped_norm, was_clipped


def apply_accumulated_step(
    store: KettleStore,
    accumulator: GradientAccumulator,
    batch_id: str,
    idempotency_key: str,
    expected_revision: int,
    config: StepConfig | None = None,
    gate_result: GateArbitrationResult | None = None,
) -> StepOutcome:
    """Verify enzyme profile alignment, update parameters, and commit atomically to KettleStore."""
    step_cfg = config or StepConfig()
    step_cfg.validate()

    # Check whether this idempotency key was already committed before rejecting on revision drift.
    for existing in store.list_commits(limit=500, include_rolled_back=False):
        if existing.idempotency_key == idempotency_key:
            ckpt = store.get_checkpoint(existing.new_revision)
            return StepOutcome(
                revision=ckpt.revision,
                previous_revision=existing.base_revision,
                profile_version=ckpt.profile_version,
                idempotency_key=idempotency_key,
                idempotent_replay=True,
                effective_lr=0.0,
                raw_grad_norm=existing.grad_norm,
                clipped_grad_norm=existing.grad_norm,
                was_clipped=False,
                accepted_lots=existing.lot_count,
                accepted_volume_l=existing.accepted_volume_l,
                checkpoint=ckpt,
            )

    active_profile = store.get_active_profile()
    if accumulator.profile_version != active_profile.profile_version:
        raise ProfileVersionMismatchError(
            f"Refusing stale gradient batch '{batch_id}' built under '{accumulator.profile_version}'; "
            f"active enzyme profile is '{active_profile.profile_version}'"
        )

    active_ckpt = store.get_active_checkpoint()
    if active_ckpt.revision != expected_revision:
        raise OptimisticLockConflictError(
            f"Optimistic lock mismatch for batch '{batch_id}': "
            f"expected revision {expected_revision}, active revision is {active_ckpt.revision}"
        )

    new_weights, new_bias, eff_lr, raw_norm, clipped_norm, was_clipped = compute_next_parameters(
        checkpoint=active_ckpt,
        accumulator=accumulator,
        profile=active_profile,
        config=step_cfg,
    )

    isolated_entries = gate_result.isolated_records if gate_result is not None else ()
    committed_ckpt, replayed = store.commit_checkpoint(
        idempotency_key=idempotency_key,
        batch_id=batch_id,
        profile_version=active_profile.profile_version,
        expected_revision=expected_revision,
        new_weights=new_weights,
        new_bias=new_bias,
        lot_count=accumulator.active_lot_count,
        accepted_volume_l=accumulator.total_volume_l(),
        grad_norm=clipped_norm,
        isolated_entries=isolated_entries,
    )

    return StepOutcome(
        revision=committed_ckpt.revision,
        previous_revision=expected_revision,
        profile_version=committed_ckpt.profile_version,
        idempotency_key=idempotency_key,
        idempotent_replay=replayed,
        effective_lr=eff_lr,
        raw_grad_norm=raw_norm,
        clipped_grad_norm=clipped_norm,
        was_clipped=was_clipped,
        accepted_lots=accumulator.active_lot_count,
        accepted_volume_l=accumulator.total_volume_l(),
        checkpoint=committed_ckpt,
    )
