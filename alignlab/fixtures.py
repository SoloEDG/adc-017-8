"""Reproducible input fixtures with signal around a feasible alignment."""

import random
from typing import Iterator

from .data import Sample


def generate(
    seed: int = 17, count: int = 12, time: int = 12, width: int = 4, vocab: int = 5
) -> Iterator[Sample]:
    if count < 0 or time < 0 or width < 1 or vocab < 2:
        raise ValueError("require count/time >= 0, width >= 1, and vocab >= 2")

    rng = random.Random(seed)
    for index in range(count):
        labels = []
        path = []
        if time >= 3 and index % 4 == 0:
            token = rng.randrange(1, vocab)
            labels.extend((token, token))
            path.extend((token, 0, token))
        else:
            target_length = rng.randint(1, min(time, 4)) if time else 0
            for _ in range(target_length):
                token = rng.randrange(1, vocab)
                repeated = bool(labels and labels[-1] == token)
                if len(path) + 1 + repeated > time:
                    break
                if repeated:
                    path.append(0)
                path.append(token)
                labels.append(token)

        cohort = "field" if index % 3 == 0 else "studio"
        noise = 0.65 if cohort == "field" else 0.3
        frames = []
        for position in range(time):
            symbol = path[position * len(path) // time]
            frame = tuple(
                (1.25 if channel == symbol % width else 0.0) + rng.uniform(-noise, noise)
                for channel in range(width)
            )
            frames.append(frame)
        weight = rng.choice((0.5, 1.0, 2.0))
        yield Sample(f"sample-{index:04d}", tuple(frames), tuple(labels), weight, cohort)


def demo() -> tuple[Sample, ...]:
    blank = (1.4, -0.1, 0.2, 0.0)
    one = (-0.3, 1.6, 0.1, 0.2)
    two = (0.1, -0.2, 1.2, 0.4)
    four = (0.8, 0.2, 0.0, 0.4)
    return (
        Sample("repeated", (one, blank, one, blank), (1, 1), 2.0, "studio"),
        Sample("ordinary", (blank, two, two, four), (2, 4), 1.0, "field"),
        Sample("empty-target", (blank, blank), (), 0.5, "field"),
        Sample("empty", (), (), 1.0, "studio"),
        Sample("cold-repeat", (one, one), (1, 1), 0.75, "cold"),
    )
