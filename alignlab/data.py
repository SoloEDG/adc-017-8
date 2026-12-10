"""Sample records and streaming NDJSON input."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import BinaryIO, Iterable, Iterator


DEFAULT_MAX_RECORD = 1 << 20


@dataclass(frozen=True)
class Sample:
    key: str
    frames: tuple[tuple[float, ...], ...]
    labels: tuple[int, ...]
    weight: float = 1.0
    cohort: str = "all"


class SampleError(ValueError):
    """Invalid input at a zero-based byte offset in the stream."""

    def __init__(self, offset: int, detail: str):
        super().__init__(f"byte {offset}: {detail}")
        self.offset = offset


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _number(value, field):
    if type(value) not in (int, float):
        raise ValueError(f"{field} must be a finite number")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{field} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{field} must be a finite number")
    return number


def _name(value, field):
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be a nonempty string")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError(f"{field} must contain valid Unicode") from exc
    return value


def _sample(record):
    if not isinstance(record, dict):
        raise ValueError("expected a JSON object")
    unknown = record.keys() - {"id", "frames", "labels", "weight", "cohort"}
    if unknown:
        raise ValueError(f"unknown field {min(unknown)!r}")

    key = _name(record.get("id"), "id")
    cohort = _name(record.get("cohort", "all"), "cohort")
    weight = _number(record.get("weight", 1.0), "weight")
    if weight <= 0:
        raise ValueError("weight must be positive")

    raw_frames = record.get("frames")
    if not isinstance(raw_frames, list):
        raise ValueError("frames must be an array")
    width = None
    frames = []
    for row in raw_frames:
        if not isinstance(row, list) or not row:
            raise ValueError("each frame must be a nonempty array")
        if width is None:
            width = len(row)
        if len(row) != width:
            raise ValueError("frames must have the same width within a record")
        frames.append(tuple(_number(value, "frame value") for value in row))

    labels = record.get("labels")
    if not isinstance(labels, list) or any(type(label) is not int or label <= 0 for label in labels):
        raise ValueError("labels must be an array of positive integers")
    return Sample(key, tuple(frames), tuple(labels), weight, cohort)


def _decode_record(line, offset, seen):
    carriage_return = line.find(b"\r")
    if carriage_return != -1:
        raise SampleError(offset + carriage_return, "unexpected carriage return")
    try:
        source = line.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SampleError(offset + exc.start, "invalid UTF-8") from exc
    try:
        sample = _sample(json.loads(source, object_pairs_hook=_unique_object))
    except json.JSONDecodeError as exc:
        position = len(source[:exc.pos].encode("utf-8"))
        raise SampleError(offset + position, exc.msg) from exc
    except (ValueError, RecursionError) as exc:
        raise SampleError(offset, str(exc)) from exc

    if sample.key in seen:
        raise SampleError(offset, f"duplicate sample id {sample.key!r}")
    seen.add(sample.key)
    return sample


def read_samples(
    binary_stream: BinaryIO, chunk_size: int = 4096, max_record: int = DEFAULT_MAX_RECORD
) -> Iterator[Sample]:
    """Read UTF-8 records separated by LF or CRLF, with an optional final newline.

    The size limit excludes line endings. Schema and identity errors point to
    the start of the record. Syntax and UTF-8 errors point into the record.
    """
    if type(chunk_size) is not int or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    if type(max_record) is not int or max_record <= 0:
        raise ValueError("max_record must be a positive integer")

    seen = set()
    pending = bytearray()
    offset = 0
    while True:
        block = binary_stream.read(chunk_size)
        if not block:
            break
        start = 0
        while start < len(block):
            end = block.find(b"\n", start)
            part_end = len(block) if end == -1 else end
            has_cr = block[part_end - 1] == 13 if part_end > start else pending.endswith(b"\r")
            record_size = len(pending) + part_end - start
            if record_size - has_cr > max_record:
                raise SampleError(offset + max_record, "record exceeds max_record")
            pending.extend(block[start:part_end])
            if end == -1:
                break

            if has_cr:
                pending.pop()
            yield _decode_record(pending, offset, seen)
            pending.clear()
            offset += record_size + 1
            start = end + 1

    if pending:
        if len(pending) > max_record:
            raise SampleError(offset + max_record, "record exceeds max_record")
        yield _decode_record(pending, offset, seen)


def encode_samples(samples: Iterable[Sample]) -> bytes:
    """Encode samples as compact UTF-8 NDJSON with sorted object keys."""
    lines = []
    for sample in samples:
        record = {
            "id": sample.key,
            "frames": sample.frames,
            "labels": sample.labels,
            "weight": sample.weight,
            "cohort": sample.cohort,
        }
        line = json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
        lines.append(line + "\n")
    return "".join(lines).encode("utf-8")
