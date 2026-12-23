"""EbbFlow interval sampling for AMF (Yuan et al., arXiv:2611.11220v2, Eqs. 10–11).

Allocation of FM rows is controlled separately by mean_flow_schedule.
"""

import numpy as np


INTERVAL_MODES = ("original", "ebbflow", "left_full")
START_HORIZON = 0.2


def interval_horizon(mode, optimizer_steps, total_updates, *, max_horizon=1.0):
    """Use the whole update budget, including FM, and scale the quadratic ramp to its endpoint."""
    if mode not in INTERVAL_MODES:
        raise ValueError(f"Unknown interval sampler: {mode}")
    if type(max_horizon) not in (int, float) or not START_HORIZON <= max_horizon <= 1.0:
        raise ValueError("ebbflow_max_horizon must be a number in [0.2, 1.0]")
    if mode != "ebbflow" and max_horizon != 1.0:
        raise ValueError("A custom ebbflow_max_horizon requires interval_sampler=ebbflow")
    if total_updates <= 0 or not 0 <= optimizer_steps <= total_updates:
        raise ValueError("Invalid optimizer step or training budget")
    if mode == "original":
        return None
    if mode == "left_full":
        return 1.0
    fraction = optimizer_steps / total_updates
    progress = min(1.0, max(0.0, (fraction - 0.25) / 0.625))
    return START_HORIZON + (max_horizon - START_HORIZON) * progress ** 2


def left_anchored_times(shape, horizon):
    """Draw independent interval and anchor coordinates at each action position."""
    if not 0 < horizon <= 1:
        raise ValueError("Expected 0 < interval horizon <= 1")
    logits = np.random.normal(-0.4, 1.0, size=(2, *shape))
    eta_h, eta_r = 1.0 / (1.0 + np.exp(-logits))
    h = horizon * eta_h
    r = (1.0 - h) * eta_r
    return (r + h).astype(np.float32), r.astype(np.float32)
