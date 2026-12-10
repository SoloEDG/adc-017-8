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


def long_sequence(
    seed: int = 17,
    frames: int = 180,
    target_count: int = 29,
    width: int = 8,
    vocab: int = 9,
    weight: float = 1.0,
    key: str = "long-seq-17",
) -> Sample:
    """One deterministic long sequence for segmented-resume acceptance.

    Defaults are the fixed acceptance load: seed 17, 180 frames, 29 target
    symbols and 8 feature columns (vocab 9 = blank plus eight symbols). The
    target stream is drawn first; a slow monotone path (with blanks inserted
    at adjacent repeated targets) drives a seeded 8-column signal, matching
    the generator's signal-around-alignment style.
    """
    if frames < 1 or target_count < 0 or width < 1 or vocab < 2:
        raise ValueError("require frames >= 1, target_count >= 0, width >= 1, vocab >= 2")
    if target_count > 0 and vocab <= 1:
        raise ValueError("a non-empty target needs vocab >= 2")
    rng = random.Random(seed)
    labels = tuple(rng.randrange(1, vocab) for _ in range(target_count))

    path: list[int] = []
    for index, token in enumerate(labels):
        if index > 0 and labels[index - 1] == token:
            path.append(0)
        path.append(token)
    if not path:
        path = [0]

    noise = 0.35
    rows = []
    for position in range(frames):
        symbol = path[position * len(path) // frames]
        rows.append(tuple(
            (1.25 if channel == symbol % width else 0.0) + rng.uniform(-noise, noise)
            for channel in range(width)
        ))
    return Sample(key, tuple(rows), labels, weight, "long")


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
