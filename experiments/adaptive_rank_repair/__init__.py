"""Opt-in gradient-budgeted rank repair for AnchorBank."""

from .module import AdaptiveRankModule, TrainRivals
from .repair import RepairSettings

__all__ = ["AdaptiveRankModule", "RepairSettings", "TrainRivals"]
