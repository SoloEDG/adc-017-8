"""Summarize weighted alignment rows across and within cohorts."""

from dataclasses import asdict, dataclass, field
from typing import Iterable, Mapping


@dataclass
class _Totals:
    samples: int = 0
    exposure: float = 0.0
    feasible: int = 0
    feasible_exposure: float = 0.0
    frame_mass: float = 0.0
    feasible_frame_mass: float = 0.0
    label_mass: float = 0.0
    loss_sum: float = 0.0
    probability_sum: float = 0.0
    occupancy: dict[int, float] = field(default_factory=dict)

    def add(self, weight, frames, labels, loss, probability, posterior):
        self.samples += 1
        self.exposure += weight
        frame_mass = weight * frames
        self.frame_mass += frame_mass
        self.label_mass += weight * labels
        self.probability_sum += weight * probability
        if loss is None:
            return
        self.feasible += 1
        self.feasible_exposure += weight
        self.feasible_frame_mass += frame_mass
        self.loss_sum += weight * loss
        for frame in posterior:
            for symbol, mass in enumerate(frame):
                self.occupancy[symbol] = self.occupancy.get(symbol, 0.0) + weight * mass

    def summary(self):
        result = asdict(self)
        loss_sum = result.pop("loss_sum")
        probability_sum = result.pop("probability_sum")
        result["mean_loss"] = loss_sum / self.feasible_exposure if self.feasible_exposure else None
        result["mean_probability"] = probability_sum / self.exposure if self.exposure else None
        return result


def report(rows: Iterable[Mapping]) -> dict:
    """Aggregate rows with frame/label counts or sequences and a dense posterior.

    The posterior has one row per frame, with blank at index zero. An impossible row has loss
    None and probability zero. Mean loss uses feasible exposure and mean
    probability uses total exposure. Occupancy holds weighted expected frame
    counts for feasible rows, including those whose probability underflowed.
    """
    total = _Totals()
    cohorts = {}
    for row in rows:
        cohort = row["cohort"]
        if cohort not in cohorts:
            cohorts[cohort] = _Totals()
        frames = row["frames"]
        labels = row["labels"]
        args = (
            row["weight"],
            frames if isinstance(frames, int) else len(frames),
            labels if isinstance(labels, int) else len(labels),
            row["loss"],
            row["probability"],
            row["posterior"],
        )
        total.add(*args)
        cohorts[cohort].add(*args)
    return {
        "global": total.summary(),
        "cohorts": {cohort: stats.summary() for cohort, stats in sorted(cohorts.items())},
    }
