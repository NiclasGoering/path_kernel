"""Schedule utilities for regularization strength over training."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal


@dataclass
class RegularizationSchedule:
    """
    Flexible schedule for regularization strength λ over epochs.
    
    Schedule types:
        - "constant": λ_max for all epochs
        - "ramp_constant": linear ramp 0→λ_max over ramp_epochs, then constant
        - "ramp_cosine_decay": ramp up, hold at plateau, then cosine decay to λ_min
    
    Args:
        schedule_type: one of "constant", "ramp_constant", "ramp_cosine_decay"
        lambda_max: maximum regularization strength
        lambda_min: minimum strength after decay (for cosine_decay)
        ramp_epochs: number of epochs to ramp from 0 to λ_max
        decay_start_epoch: epoch to begin cosine decay (for ramp_cosine_decay)
        total_epochs: total training epochs (needed for cosine computation)
    """
    schedule_type: Literal["constant", "ramp_constant", "ramp_cosine_decay"] = "ramp_constant"
    lambda_max: float = 1e-3
    lambda_min: float = 0.0
    ramp_epochs: int = 10
    decay_start_epoch: int = 50
    total_epochs: int = 200


def compute_schedule_weight(schedule: RegularizationSchedule, epoch: int) -> float:
    """
    Compute the regularization weight λ for a given epoch.
    
    Args:
        schedule: RegularizationSchedule config
        epoch: current epoch (1-indexed)
    
    Returns:
        Regularization strength for this epoch
    """
    if schedule.lambda_max == 0.0:
        return 0.0
    
    if schedule.schedule_type == "constant":
        return schedule.lambda_max
    
    # Ramp phase: linear from 0 to λ_max over ramp_epochs
    if epoch <= schedule.ramp_epochs:
        return schedule.lambda_max * (epoch / max(1, schedule.ramp_epochs))
    
    if schedule.schedule_type == "ramp_constant":
        return schedule.lambda_max
    
    # ramp_cosine_decay: plateau then decay
    if schedule.schedule_type == "ramp_cosine_decay":
        if epoch < schedule.decay_start_epoch:
            # Plateau phase
            return schedule.lambda_max
        else:
            # Cosine decay from decay_start_epoch to total_epochs
            decay_progress = (epoch - schedule.decay_start_epoch) / max(1, schedule.total_epochs - schedule.decay_start_epoch)
            decay_progress = min(1.0, max(0.0, decay_progress))
            # Cosine decay: λ_max → λ_min
            cosine_weight = 0.5 * (1.0 + math.cos(math.pi * decay_progress))
            return schedule.lambda_min + (schedule.lambda_max - schedule.lambda_min) * cosine_weight
    
    return schedule.lambda_max

