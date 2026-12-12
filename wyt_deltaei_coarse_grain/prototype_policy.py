"""Stage-local stopping and occupancy settings for the Prototype experiment."""

from dataclasses import dataclass
from math import isfinite
from statistics import median


@dataclass(frozen=True)
class PrototypePolicy:
    gap_max: float = 0.30
    hard_k_min: int = 2
    stage1_min: int = 1800
    stage1_patience: int = 600
    stage1_min_delta: float = 0.02
    stage2_min: int = 1500
    stage2_patience: int = 500
    stage2_min_delta: float = 0.005
    check_every: int = 50
    stability_window: int = 200
    cq_tolerance: float = 0.005
    delta_ei_tolerance: float = 0.03
    stage2_min_eligible_fraction: float | None = None

    def validate(self, k, stage1_cap, stage2_cap):
        integers = (self.hard_k_min, self.stage1_min, self.stage1_patience, self.stage2_min,
                    self.stage2_patience, self.check_every, self.stability_window)
        if any(type(value) is not int or value < 1 for value in integers):
            raise ValueError("Prototype epoch settings and Hard K minimum must be positive integers.")
        if not 2 <= self.hard_k_min <= k:
            raise ValueError(f"Prototype Hard K minimum must be in [2, {k}].")
        thresholds = (self.gap_max, self.stage1_min_delta, self.stage2_min_delta,
                      self.cq_tolerance, self.delta_ei_tolerance)
        if any(not isfinite(value) or value <= 0 for value in thresholds):
            raise ValueError("Prototype gap, improvement and stability thresholds must be finite and positive.")
        if self.stage1_min > stage1_cap or self.stage2_min > stage2_cap:
            raise ValueError("Prototype stage minimum exceeds its epoch cap.")
        fraction = self.stage2_min_eligible_fraction
        if fraction is not None and not 0.0 < fraction <= 1.0:
            raise ValueError("Stage 2 minimum eligible fraction must be in (0, 1].")

    def occupancy_passes(self, row):
        return (row["L_gap"] <= self.gap_max
                and min(row["hardK_t"], row["hardK_tp"]) >= self.hard_k_min)

    def stage2_stable(self, history, local_epoch):
        window = self.stability_window
        if local_epoch < 2 * window:
            return False
        prior, recent = history[-2 * window:-window], history[-window:]
        eligible_fraction = sum(bool(row["stage2_strict_eligible"]) for row in recent) / window
        return (eligible_fraction > 0.0
                and eligible_fraction >= (self.stage2_min_eligible_fraction or 0.0)
                and all(abs(median(r[key] for r in prior) - median(r[key] for r in recent)) <= tolerance
                        for key, tolerance in (("closure_quality", self.cq_tolerance),
                                               ("delta_EI", self.delta_ei_tolerance))))


class Improvement:
    """Track cumulative meaningful gains independently of checkpoint ranking."""

    def __init__(self, min_delta):
        self.min_delta = min_delta
        self.value = float("-inf")
        self.epoch = None

    def observe(self, epoch, value):
        if value >= self.value + self.min_delta:
            self.value = value
            self.epoch = epoch

    def plateau(self, epoch, minimum, patience, interval):
        return (epoch >= minimum and epoch % interval == 0 and self.epoch is not None
                and epoch - self.epoch >= patience)
