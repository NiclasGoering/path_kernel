"""Regularization modules for CNN training."""
from src.cnn.regularization.gate_stability import (
    GateStabilityConfig,
    GateStabilityRegularizer,
    compute_soft_gates,
    compute_gate_stability_loss,
)
from src.cnn.regularization.contribution_balance import (
    ContributionBalanceConfig,
    ContributionBalanceRegularizer,
    compute_contribution_balance_loss,
)
from src.cnn.regularization.schedules import (
    RegularizationSchedule,
    compute_schedule_weight,
)

__all__ = [
    "GateStabilityConfig",
    "GateStabilityRegularizer",
    "compute_soft_gates",
    "compute_gate_stability_loss",
    "ContributionBalanceConfig",
    "ContributionBalanceRegularizer",
    "compute_contribution_balance_loss",
    "RegularizationSchedule",
    "compute_schedule_weight",
]

