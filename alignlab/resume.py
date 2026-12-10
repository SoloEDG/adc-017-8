"""Resumable frame-segmented training for one long sequence.

The baseline checkpoint only publishes parameters after a whole step. This
module adds a durable *segment confirmation ledger* for a single long
sequence processed as time partitions:

* a ``ticket.json`` binds one training step to the base parameter version,
  the target (sequence id, labels, vocab, width, frame count and frame
  hashes) and the original partition;
* each completed frame range is published as a content-addressed
  ``acks/<ack_id>.json`` confirmation. Publication is locked with
  ``flock`` and idempotent: the same position resent by another process
  returns ``duplicate`` and never adds to the accumulated result twice;
* a confirmation stores the exact per-frame projection terms and the
  compensated CTC boundary message (``Q[lo-1]`` pairs) needed to continue
  the segment to its left without the released frames;
* the replacement process recomputes only the remaining frames through the
  native segmented kernel, chains boundary messages across a changed
  partition, merges confirmed term streams in frame order and runs the
  shared ``finalize_step`` update. The result is the same model and report
  as an uninterrupted full-frame run.

Persistence I/O and process startup are deliberately outside the numerical
continuation hot path (:func:`continue_pending`).
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Iterable, Sequence

from .data import Sample, read_samples
from .kernel import align_segment
from .train import (
    Model,
    _contribution,
    align_sample,
    finalize_step,
    frame_projection_terms,
    model_logits,
    read_checkpoint,
    reduce_terms,
    write_checkpoint,
)


TICKET_NAME = "ticket.json"
BASE_MODEL_NAME = "base-model.json"
SEQUENCE_RESULT_NAME = "sequence.json"
ACKS_DIRNAME = "acks"
LOCK_NAME = "ledger.lock"

TICKET_KIND = "segmented-step"
TICKET_FORMAT = 1


class ResumeError(ValueError):
    """A resume ticket, confirmation or source violates the protocol."""


class ResumeConflict(ResumeError):
    """A confirmation id was reused with different payload content."""


class ReleasedFramesError(ResumeError):
    """The source no longer holds a frame range a resume tried to read."""


# ---------------------------------------------------------------------------
# Deterministic fingerprints and JSON-safe boundary messages
# ---------------------------------------------------------------------------

def canonical_json(obj) -> bytes:
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def sha256_hex(obj) -> str:
    return hashlib.sha256(canonical_json(obj)).hexdigest()


def model_fingerprint(model: Model) -> str:
    """Content version of the parameter/velocity state at the step start."""
    return sha256_hex({
        "iteration": model.iteration,
        "weights": model.weights,
        "velocity": model.velocity,
    })


def target_fingerprint(sample: Sample, vocab: int) -> str:
    return sha256_hex({
        "id": sample.key,
        "labels": list(sample.labels),
        "vocab": vocab,
        "width": len(sample.frames[0]) if sample.frames else None,
        "frames": len(sample.frames),
        "weight": sample.weight,
        "cohort": sample.cohort,
    })


def frames_fingerprint(frames: Sequence[Sequence[float]]) -> str:
    return sha256_hex([list(row) for row in frames])


def ticket_target_fingerprint(ticket: dict) -> str:
    seq = ticket["sequence"]
    return sha256_hex({
        "id": seq["id"],
        "labels": seq["labels"],
        "vocab": seq["vocab"],
        "width": seq["width"],
        "frames": seq["frames"],
        "weight": seq["weight"],
        "cohort": seq["cohort"],
    })


def encode_message(message) -> list:
    """Encode (high, low) LogWeight pairs as JSON-safe arrays; unreachable."""
    if message is None:
        return None
    encoded = []
    for pair in message:
        high, low = float(pair[0]), float(pair[1])
        if math.isfinite(high) and math.isfinite(low):
            encoded.append([high, low])
        else:
            encoded.append(None)
    return encoded


def decode_message(encoded) -> tuple[tuple[float, float], ...] | None:
    if encoded is None:
        return None
    return tuple(
        (float(pair[0]), float(pair[1])) if pair is not None else (-math.inf, 0.0)
        for pair in encoded
    )


# ---------------------------------------------------------------------------
# Atomic JSON persistence
# ---------------------------------------------------------------------------

def atomic_json_write(path: Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=f".{path.name}.", delete=False, mode="w", encoding="utf-8"
    ) as handle:
        temp = Path(handle.name)
        try:
            json.dump(payload, handle, separators=(",", ":"), allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def read_json(path: Path) -> dict:
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ResumeError(f"cannot read JSON state {path}: {error}") from error
    if not isinstance(raw, dict):
        raise ResumeError(f"state file {path} must contain a JSON object")
    return raw


# ---------------------------------------------------------------------------
# Ticket
# ---------------------------------------------------------------------------

def parse_cuts(boundaries: Iterable[int], frames: int) -> list[int]:
    cuts = sorted({int(cut) for cut in boundaries})
    if any(cut <= 0 or cut >= frames for cut in cuts):
        raise ResumeError(f"partition boundaries must lie strictly inside [1,{frames - 1}]")
    return cuts


def build_partition(frames: int, boundaries: Sequence[int]) -> list[dict]:
    cuts = [0, *parse_cuts(boundaries, frames), frames]
    return [{"lo": cuts[i], "hi": cuts[i + 1]} for i in range(len(cuts) - 1)]


def create_ticket(
    state_dir: str | Path,
    sample: Sample,
    model: Model,
    boundaries: Sequence[int] = (),
    rate: float = 0.05,
    momentum: float = 0.8,
    seed: int = 17,
    created_ns: int | None = None,
) -> dict:
    """Create the resume workspace: base model checkpoint and immutable ticket."""
    state_dir = Path(state_dir)
    ticket_path = state_dir / TICKET_NAME
    if ticket_path.exists():
        raise ResumeError(f"resume state already initialized at {state_dir}")
    if any(len(row) != model.width for row in sample.frames):
        raise ResumeError(f"sample {sample.key!r} frame width does not match model width")
    if any(not 1 <= label < model.vocab for label in sample.labels):
        raise ResumeError(f"sample {sample.key!r} labels must be in [1,{model.vocab})")
    if not math.isfinite(rate) or rate <= 0 or not 0 <= momentum < 1:
        raise ResumeError("invalid optimization parameters")

    frames = len(sample.frames)
    partition = build_partition(frames, boundaries)
    range_hashes = {
        f"{segment['lo']}:{segment['hi']}": frames_fingerprint(
            sample.frames[segment["lo"]:segment["hi"]]
        )
        for segment in partition
    }
    fingerprint = model_fingerprint(model)
    target_fp = target_fingerprint(sample, model.vocab)
    ticket_id = "ticket-" + sha256_hex({
        "sequence": sample.key,
        "model": fingerprint,
        "target": target_fp,
        "partition": partition,
    })[:20]
    ticket = {
        "kind": TICKET_KIND,
        "format": TICKET_FORMAT,
        "ticket_id": ticket_id,
        "created_ns": time.time_ns() if created_ns is None else created_ns,
        "sequence": {
            "id": sample.key,
            "labels": list(sample.labels),
            "vocab": model.vocab,
            "width": model.width,
            "frames": frames,
            "weight": sample.weight,
            "cohort": sample.cohort,
            "frames_sha256": frames_fingerprint(sample.frames),
            "range_hashes": range_hashes,
        },
        "model": {
            "iteration": model.iteration,
            "fingerprint": fingerprint,
            "base_checkpoint": BASE_MODEL_NAME,
            "seed": seed,
            "rate": rate,
            "momentum": momentum,
        },
        "partition": partition,
        "boundaries": [segment["hi"] for segment in partition[:-1]],
        "status": "open",
    }
    state_dir.mkdir(parents=True, exist_ok=True)
    (state_dir / ACKS_DIRNAME).mkdir(exist_ok=True)
    write_checkpoint(state_dir / BASE_MODEL_NAME, model)
    atomic_json_write(ticket_path, ticket)
    return ticket


def read_ticket(state_dir: str | Path) -> dict:
    ticket = read_json(Path(state_dir) / TICKET_NAME)
    if ticket.get("kind") != TICKET_KIND or ticket.get("format") != TICKET_FORMAT:
        raise ResumeError("unknown resume ticket format")
    seq = ticket.get("sequence")
    model_info = ticket.get("model")
    if not isinstance(seq, dict) or not isinstance(model_info, dict):
        raise ResumeError("malformed resume ticket")
    if type(seq.get("frames")) is not int or seq["frames"] < 0:
        raise ResumeError("ticket missing valid frame count")
    return ticket


def ticket_model(state_dir: str | Path, ticket: dict) -> Model:
    model = read_checkpoint(Path(state_dir) / ticket["model"]["base_checkpoint"])
    if model_fingerprint(model) != ticket["model"]["fingerprint"]:
        raise ResumeError("base checkpoint parameter version does not match the ticket")
    if model.vocab != ticket["sequence"]["vocab"] or model.width != ticket["sequence"]["width"]:
        raise ResumeError("base model shape does not match the ticket target")
    if model.iteration != ticket["model"]["iteration"]:
        raise ResumeError("base checkpoint iteration does not match the ticket")
    return model


def validate_ticket_for_sample(ticket: dict, sample: Sample) -> None:
    seq = ticket["sequence"]
    if sample.key != seq["id"]:
        raise ResumeError(f"source sequence {sample.key!r} != ticket target {seq['id']!r}")
    if list(sample.labels) != seq["labels"]:
        raise ResumeError("source labels differ from the ticketed target")
    if len(sample.frames) > seq["frames"]:
        raise ResumeError("source contains more frames than the ticketed sequence")
    if sample.weight != seq["weight"] or sample.cohort != seq["cohort"]:
        raise ResumeError("source weight/cohort differ from the ticket")


# ---------------------------------------------------------------------------
# Confirmation records and the idempotent store
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AckRecord:
    ack_id: str
    sequence_id: str
    model_fingerprint: str
    target_fingerprint: str
    lo: int
    hi: int
    loss: float | None
    feasible: bool
    gradient: tuple[tuple[float, ...], ...]
    terms: tuple[tuple[tuple[float, ...], ...], ...]
    boundary_q: tuple[tuple[float, float], ...] | None
    payload_sha256: str
    producer: str = "worker"
    pid: int = 0
    created_ns: int = 0

    def to_dict(self) -> dict:
        return {
            "ack_id": self.ack_id,
            "sequence_id": self.sequence_id,
            "model_fingerprint": self.model_fingerprint,
            "target_fingerprint": self.target_fingerprint,
            "lo": self.lo,
            "hi": self.hi,
            "loss": self.loss,
            "feasible": self.feasible,
            "gradient": [list(row) for row in self.gradient],
            "terms": [[list(cell) for cell in frame] for frame in self.terms],
            "boundary_q": encode_message(self.boundary_q),
            "payload_sha256": self.payload_sha256,
            "producer": self.producer,
            "pid": self.pid,
            "created_ns": self.created_ns,
        }

    @classmethod
    def from_dict(cls, raw: dict) -> "AckRecord":
        try:
            return cls(
                ack_id=str(raw["ack_id"]),
                sequence_id=str(raw["sequence_id"]),
                model_fingerprint=str(raw["model_fingerprint"]),
                target_fingerprint=str(raw["target_fingerprint"]),
                lo=int(raw["lo"]),
                hi=int(raw["hi"]),
                loss=raw["loss"],
                feasible=bool(raw["feasible"]),
                gradient=tuple(tuple(float(x) for x in row) for row in raw["gradient"]),
                terms=tuple(
                    tuple(tuple(float(x) for x in cell) for cell in frame)
                    for frame in raw["terms"]
                ),
                boundary_q=decode_message(raw.get("boundary_q")),
                payload_sha256=str(raw["payload_sha256"]),
                producer=str(raw.get("producer", "worker")),
                pid=int(raw.get("pid", 0)),
                created_ns=int(raw.get("created_ns", 0)),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ResumeError("malformed confirmation record") from error


def ack_identity(*, sequence_id: str, model_fingerprint: str, target_fingerprint: str,
                 lo: int, hi: int) -> str:
    return "ack-" + sha256_hex({
        "sequence_id": sequence_id,
        "model": model_fingerprint,
        "target": target_fingerprint,
        "lo": lo,
        "hi": hi,
    })[:24]


def ack_payload_hash(*, lo: int, hi: int, loss, feasible: bool, gradient, terms,
                     boundary_q) -> str:
    return sha256_hex({
        "lo": lo,
        "hi": hi,
        "loss": loss,
        "feasible": feasible,
        "gradient": gradient,
        "terms": terms,
        "boundary_q": encode_message(boundary_q),
    })


@dataclass(frozen=True)
class PublishOutcome:
    ack_id: str
    new: bool
    duplicate: bool
    producer: str


class ConfirmationStore:
    """Durable ack directory with cross-process idempotent publication."""

    def __init__(self, state_dir: str | Path):
        self.dir = Path(state_dir)
        self.acks_dir = self.dir / ACKS_DIRNAME
        self.lock_path = self.dir / LOCK_NAME
        self.dir.mkdir(parents=True, exist_ok=True)
        self.acks_dir.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def _lock(self):
        with open(self.lock_path, "w", encoding="utf-8") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def ack_path(self, ack_id: str) -> Path:
        if not ack_id.startswith("ack-") or "/" in ack_id or ".." in ack_id:
            raise ResumeError("invalid confirmation id")
        return self.acks_dir / f"{ack_id}.json"

    def publish(self, ack: AckRecord) -> PublishOutcome:
        expected_id = ack_identity(
            sequence_id=ack.sequence_id,
            model_fingerprint=ack.model_fingerprint,
            target_fingerprint=ack.target_fingerprint,
            lo=ack.lo, hi=ack.hi,
        )
        if ack.ack_id != expected_id:
            raise ResumeConflict("confirmation id does not match its position/version key")
        expected_hash = ack_payload_hash(
            lo=ack.lo, hi=ack.hi, loss=ack.loss, feasible=ack.feasible,
            gradient=ack.gradient, terms=ack.terms, boundary_q=ack.boundary_q,
        )
        if ack.payload_sha256 != expected_hash:
            raise ResumeConflict("confirmation payload hash does not match its contents")
        path = self.ack_path(ack.ack_id)
        with self._lock():
            if path.exists():
                existing = AckRecord.from_dict(read_json(path))
                if (existing.ack_id == ack.ack_id and
                        existing.payload_sha256 == ack.payload_sha256 and
                        existing.lo == ack.lo and existing.hi == ack.hi):
                    return PublishOutcome(ack.ack_id, False, True, existing.producer)
                raise ResumeConflict(
                    f"position [{ack.lo},{ack.hi}) already confirmed with different content"
                )
            atomic_json_write(path, ack.to_dict())
            return PublishOutcome(ack.ack_id, True, False, ack.producer)

    def load_acks(self) -> list[AckRecord]:
        records = []
        for path in sorted(self.acks_dir.glob("ack-*.json")):
            records.append(AckRecord.from_dict(read_json(path)))
        records.sort(key=lambda ack: (ack.lo, ack.hi, ack.ack_id))
        return records

    def applied_ids(self) -> list[str]:
        return [ack.ack_id for ack in self.load_acks()]


def validate_ack_against_ticket(ack: AckRecord, ticket: dict, model: Model) -> None:
    seq = ticket["sequence"]
    if ack.sequence_id != seq["id"]:
        raise ResumeError(f"confirmation {ack.ack_id} belongs to another sequence")
    if ack.model_fingerprint != ticket["model"]["fingerprint"]:
        raise ResumeError(f"confirmation {ack.ack_id} was computed at another parameter version")
    if ack.target_fingerprint != ticket_target_fingerprint(ticket):
        raise ResumeError(f"confirmation {ack.ack_id} targets a different label set")
    if not (0 <= ack.lo < ack.hi <= seq["frames"]):
        raise ResumeError(f"confirmation {ack.ack_id} range outside the sequence")
    expected_states = 2 * len(seq["labels"]) + 1
    if ack.boundary_q is not None and len(ack.boundary_q) != expected_states:
        raise ResumeError(f"confirmation {ack.ack_id} boundary message has the wrong state count")
    expected_cells = (ack.hi - ack.lo) * seq["vocab"]
    if sum(len(row) for row in ack.gradient) != expected_cells or any(
        len(row) != seq["vocab"] for row in ack.gradient
    ):
        raise ResumeError(f"confirmation {ack.ack_id} gradient shape is invalid")
    expected_terms = (ack.hi - ack.lo) * seq["vocab"] * (seq["width"] + 1)
    actual_terms = sum(len(cell) for frame in ack.terms for cell in frame)
    if len(ack.terms) != ack.hi - ack.lo or actual_terms != expected_terms:
        raise ResumeError(f"confirmation {ack.ack_id} projection terms shape is invalid")
    if model.vocab != seq["vocab"] or model.width != seq["width"]:
        raise ResumeError("ticket model shape inconsistent")


def disjoint_covered_ranges(covered: Sequence, frames: int | None = None) -> list[tuple[int, int]]:
    ranges = sorted(
        (item.lo, item.hi) if hasattr(item, "lo") else (int(item[0]), int(item[1]))
        for item in covered
    )
    for lo, hi in ranges:
        if lo < 0 or hi <= lo or (frames is not None and hi > frames):
            raise ResumeError("invalid confirmed frame range")
    for previous, current in zip(ranges, ranges[1:]):
        if current[0] < previous[1]:
            raise ResumeError(
                f"confirmed ranges overlap: {previous} and {current}; "
                "duplicate or conflicting segment positions"
            )
    return ranges


def complement_ranges(covered: Sequence[tuple[int, int]], frames: int) -> list[tuple[int, int]]:
    pending = []
    cursor = 0
    for lo, hi in covered:
        if lo > cursor:
            pending.append((cursor, lo))
        cursor = max(cursor, hi)
    if cursor < frames:
        pending.append((cursor, frames))
    return pending


# ---------------------------------------------------------------------------
# Numerical continuation of the remaining frames
# ---------------------------------------------------------------------------

def _split_cuts(splits: Sequence[int], lo: int, hi: int) -> list[int]:
    cuts = sorted({int(cut) for cut in splits})
    if any(cut <= lo or cut >= hi for cut in cuts):
        raise ResumeError(f"partition cuts for [{lo},{hi}) must be strictly inside the range")
    return cuts


def continue_pending(
    model: Model,
    frames: Sequence[Sequence[float]],
    labels: Sequence[int],
    *,
    lo: int,
    hi: int,
    total_frames: int,
    right_message=None,
    left_message=None,
    splits: Sequence[int] = (),
):
    """Numerically continue the unprocessed span [lo, hi).

    ``frames`` are the available rows in global order (``hi-lo`` rows).
    Boundary messages are ``(high, low)`` pairs; ``right_message`` is
    Q[hi-1] (``None`` only when ``hi == total_frames``, terminal seed) and
    ``left_message`` is alpha[lo-1] (``None`` only when ``lo == 0``).

    A changed partition may subdivide the span with ``splits`` (global cut
    points); boundary messages are chained through message-only sweeps and
    every sub-range is then graded with both seeds. Returns
    ``(gradient_rows, terms)`` in global frame order; this is the hot,
    persistence-free numerical core whose median cost is bounded.
    """
    frames = tuple(tuple(row) for row in frames)
    if len(frames) != hi - lo:
        raise ResumeError("available frame count does not match the pending range")
    if hi > total_frames:
        raise ResumeError("pending range exceeds total_frames")
    cuts = _split_cuts(splits, lo, hi)
    boundaries = [lo, *cuts, hi]
    subranges = list(zip(boundaries[:-1], boundaries[1:]))
    vocab = model.vocab

    if len(subranges) == 1:
        logits = model_logits(model, frames)
        result = align_segment(
            logits, labels, lo, hi, total_frames=total_frames,
            left=left_message, right=right_message,
            gradients=True, vocab=vocab,
        )
        gradient_rows = result.gradient
    else:
        # Forward messages propagate left -> right.
        forward_seeds = [left_message]
        for index, (a, b) in enumerate(subranges):
            segment_frames = frames[a - lo:b - lo]
            logits = model_logits(model, segment_frames)
            sweep = align_segment(
                logits, labels, a, b, total_frames=total_frames,
                left=forward_seeds[-1], right=None,
                gradients=False, forward=True, vocab=vocab,
            )
            forward_seeds.append(sweep.forward_message)
        # Backward messages propagate right -> left. Each sub-range's
        # gradient pass needs the same RIGHT seed that seeded its backward
        # sweep (Q[b-1]); the sweep output Q[a-1] becomes the right seed of
        # the sub-range immediately to the left.
        backward_inputs = [None] * len(subranges)
        right_seed = right_message
        for index in range(len(subranges) - 1, -1, -1):
            a, b = subranges[index]
            segment_frames = frames[a - lo:b - lo]
            logits = model_logits(model, segment_frames)
            backward_inputs[index] = right_seed
            sweep = align_segment(
                logits, labels, a, b, total_frames=total_frames,
                left=None, right=right_seed,
                gradients=False, backward=True, vocab=vocab,
            )
            right_seed = sweep.backward_message
        gradient_parts = []
        for index, (a, b) in enumerate(subranges):
            segment_frames = frames[a - lo:b - lo]
            logits = model_logits(model, segment_frames)
            result = align_segment(
                logits, labels, a, b, total_frames=total_frames,
                left=forward_seeds[index], right=backward_inputs[index],
                gradients=True, vocab=vocab,
            )
            gradient_parts.append(result.gradient)
        gradient_rows = tuple(row for part in gradient_parts for row in part)

    local_sample = Sample("pending", frames, tuple(labels), 1.0, "pending")
    terms = frame_projection_terms(model, local_sample, gradient_rows, 0, len(frames))
    return gradient_rows, terms


def build_tail_ack(
    ticket: dict,
    model: Model,
    sample: Sample,
    full_result,
    lo: int,
    *,
    producer: str = "worker",
    created_ns: int | None = None,
) -> AckRecord:
    """Build the confirmation for a completed released tail [lo, F).

    The segment's frame gradients come from the process's full-sequence
    alignment (it still held all frames when the segment finished); the
    stored Q[lo-1] boundary message is produced by the native backward
    tail sweep with the terminal seed and is what the replacement prefix
    continuation needs.
    """
    frames_total = ticket["sequence"]["frames"]
    if lo <= 0 or lo >= frames_total:
        raise ResumeError("tail confirmation requires 0 < lo < frames")
    hi = frames_total
    target_fp = ticket_target_fingerprint(ticket)
    model_fp = ticket["model"]["fingerprint"]
    tail_frames = sample.frames[lo:hi]
    tail_logits = model_logits(model, tail_frames)
    boundary = align_segment(
        tail_logits, sample.labels, lo, hi, total_frames=frames_total,
        right=None, gradients=False, backward=True, vocab=model.vocab,
    )
    gradient = tuple(tuple(row) for row in full_result.gradient[lo:hi])
    terms = frame_projection_terms(model, sample, full_result.gradient, lo, hi)
    loss = full_result.loss if full_result.feasible and math.isfinite(full_result.loss) else None
    feasible = bool(full_result.feasible)
    ack_id = ack_identity(
        sequence_id=sample.key, model_fingerprint=model_fp,
        target_fingerprint=target_fp, lo=lo, hi=hi,
    )
    payload_hash = ack_payload_hash(
        lo=lo, hi=hi, loss=loss, feasible=feasible,
        gradient=gradient, terms=terms, boundary_q=boundary.backward_message,
    )
    return AckRecord(
        ack_id=ack_id,
        sequence_id=sample.key,
        model_fingerprint=model_fp,
        target_fingerprint=target_fp,
        lo=lo, hi=hi,
        loss=loss,
        feasible=feasible,
        gradient=gradient,
        terms=terms,
        boundary_q=boundary.backward_message,
        payload_sha256=payload_hash,
        producer=producer,
        pid=os.getpid(),
        created_ns=time.time_ns() if created_ns is None else created_ns,
    )


def write_sequence_result(state_dir: str | Path, ack: AckRecord) -> None:
    atomic_json_write(Path(state_dir) / SEQUENCE_RESULT_NAME, {
        "sequence_id": ack.sequence_id,
        "model_fingerprint": ack.model_fingerprint,
        "target_fingerprint": ack.target_fingerprint,
        "loss": ack.loss,
        "feasible": ack.feasible,
        "ack_id": ack.ack_id,
    })


def read_source_sample(source: str | Path | None) -> Sample:
    if source is None or source == "-":
        rows = tuple(read_samples(sys.stdin.buffer))
    else:
        path = Path(source)
        with open(path, "rb") as handle:
            rows = tuple(read_samples(handle))
    if len(rows) != 1:
        raise ResumeError("resume source must contain exactly one sequence record")
    return rows[0]


class FramePartitionSource:
    """Source-side frame store modeling time partitions and frame release.

    A worker releases a frame range only after its confirmation has been
    durably published. Once released, ``frames_for`` raises
    :class:`ReleasedFramesError`, so a replacement process can never read the
    already-confirmed segment back from the source.
    """

    def __init__(self, sample: Sample):
        self.key = sample.key
        self.labels = tuple(sample.labels)
        self.weight = sample.weight
        self.cohort = sample.cohort
        self._frames: list[tuple[float, ...]] = list(sample.frames)
        self._released: set[int] = set()

    @property
    def frame_count(self) -> int:
        return len(self._frames)

    def release(self, lo: int, hi: int) -> None:
        if not 0 <= lo < hi <= self.frame_count:
            raise ResumeError(f"cannot release frame range [{lo},{hi})")
        self._released.update(range(lo, hi))

    def is_released(self, lo: int, hi: int) -> bool:
        return any(t in self._released for t in range(lo, hi))

    def frames_for(self, lo: int, hi: int) -> tuple[tuple[float, ...], ...]:
        if not 0 <= lo < hi <= self.frame_count:
            raise ResumeError(f"frame range [{lo},{hi}) outside the source")
        for t in range(lo, hi):
            if t in self._released:
                raise ReleasedFramesError(
                    f"frames [{lo},{hi}) contain released frame {t}; "
                    "the confirmed segment must be reused from its ack"
                )
        return tuple(self._frames[lo:hi])

    def remaining_prefix(self, boundary: int) -> Sample:
        """Materialize the still-readable prefix as a resume Sample."""
        frames = self.frames_for(0, boundary)
        return Sample(self.key, frames, self.labels, self.weight, self.cohort)


# ---------------------------------------------------------------------------
# End-to-end resume
# ---------------------------------------------------------------------------

@dataclass
class ResumeOutcome:
    model: Model
    report: dict
    ack_ids: list[str]
    recomputed: list[dict]
    duplicates: list[str]
    feasible: bool
    loss: float | None
    terms: tuple
    gradient: tuple


def resume_sequence(
    state_dir: str | Path,
    source: Sample | str | Path,
    *,
    splits: Sequence[int] = (),
    rate: float | None = None,
    momentum: float | None = None,
) -> ResumeOutcome:
    """Recover one ticketed step from durable acks plus the remaining source.

    With no published acks the interruption predates any successful segment
    publication: the source must still hold the whole sequence and the
    ordinary full-chain contribution is rerun. Otherwise the confirmed tail
    terms are merged with a native continuation of the uncovered prefix.
    """
    state_dir = Path(state_dir)
    ticket = read_ticket(state_dir)
    model = ticket_model(state_dir, ticket)
    rate = ticket["model"]["rate"] if rate is None else rate
    momentum = ticket["model"]["momentum"] if momentum is None else momentum

    sample = source if isinstance(source, Sample) else read_source_sample(source)
    validate_ticket_for_sample(ticket, sample)
    seq = ticket["sequence"]
    frames_total = seq["frames"]

    store = ConfirmationStore(state_dir)
    acks = store.load_acks()
    for ack in acks:
        validate_ack_against_ticket(ack, ticket, model)

    # Defensive content-id dedupe even if a store ever lists a repeated id.
    unique_acks: dict[str, AckRecord] = {}
    duplicates: list[str] = []
    for ack in acks:
        if ack.ack_id in unique_acks:
            duplicates.append(ack.ack_id)
            continue
        unique_acks[ack.ack_id] = ack
    acks = [unique_acks[ack_id] for ack_id in sorted(unique_acks)]

    if not acks:
        if len(sample.frames) != frames_total:
            raise ReleasedFramesError(
                "no segment was confirmed and the source does not retain the full sequence"
            )
        expected_hash = seq["range_hashes"].get(f"0:{frames_total}") or seq["frames_sha256"]
        if frames_fingerprint(sample.frames) != expected_hash:
            raise ResumeError("full source frames do not match the ticketed sequence")
        contribution = _contribution(model, sample)
        new_model, report = finalize_step(model, [contribution], rate, momentum)
        return ResumeOutcome(
            model=new_model, report=report, ack_ids=[],
            recomputed=[{"lo": 0, "hi": frames_total, "partition": [0, frames_total],
                         "chain": "full-kernel"}],
            duplicates=duplicates,
            feasible=contribution[2] is not None,
            loss=contribution[2],
            terms=(), gradient=(),
        )

    covered = disjoint_covered_ranges(acks, frames_total)
    pending = complement_ranges(covered, frames_total)
    if len(pending) != 1:
        raise ResumeError(
            f"driver supports one contiguous uncovered span, got {pending}; "
            "provide a source per pending range"
        )
    p_lo, p_hi = pending[0]
    if len(sample.frames) != p_hi - p_lo:
        raise ReleasedFramesError(
            f"source holds {len(sample.frames)} frames but the uncovered boundary "
            f"[{p_lo},{p_hi}) needs {p_hi - p_lo}"
        )
    range_key = f"{p_lo}:{p_hi}"
    expected_hash = seq["range_hashes"].get(range_key)
    actual_hash = frames_fingerprint(sample.frames)
    if expected_hash is not None and actual_hash != expected_hash:
        raise ResumeError(
            f"remaining frames at boundary {p_lo} do not match the ticketed partition hash"
        )

    # Right boundary message: the ack immediately to the right stores Q[p_hi-1].
    right_message = None
    for ack in acks:
        if ack.lo == p_hi:
            right_message = ack.boundary_q
            break
    if p_hi == frames_total:
        right_message = None
    elif right_message is None:
        raise ResumeError(f"missing confirmed backward boundary at cut {p_hi}")

    pending_gradient, pending_terms = continue_pending(
        model, sample.frames, seq["labels"],
        lo=p_lo, hi=p_hi, total_frames=frames_total,
        right_message=right_message, left_message=None, splits=splits,
    )

    # Assemble the ordered per-frame term stream across confirmed + recomputed
    # ranges. Every global frame appears exactly once.
    all_terms: list = [None] * frames_total
    all_gradient: list = [None] * frames_total
    for ack in acks:
        if len(ack.terms) != ack.hi - ack.lo or len(ack.gradient) != ack.hi - ack.lo:
            raise ResumeError(f"confirmation {ack.ack_id} length mismatch")
        for offset in range(ack.hi - ack.lo):
            all_terms[ack.lo + offset] = ack.terms[offset]
            all_gradient[ack.lo + offset] = ack.gradient[offset]
    for offset in range(p_hi - p_lo):
        all_terms[p_lo + offset] = pending_terms[offset]
        all_gradient[p_lo + offset] = pending_gradient[offset]
    if any(cell is None for cell in all_terms) or any(row is None for row in all_gradient):
        raise ResumeError("frame coverage is incomplete after merging confirmations")
    terms = tuple(all_terms)
    gradient = tuple(all_gradient)

    sequence_result_path = state_dir / SEQUENCE_RESULT_NAME
    loss = None
    feasible = True
    if sequence_result_path.exists():
        sequence_result = read_json(sequence_result_path)
        if sequence_result.get("model_fingerprint") != ticket["model"]["fingerprint"]:
            raise ResumeError("sequence result belongs to another parameter version")
        if sequence_result.get("target_fingerprint") != ticket_target_fingerprint(ticket):
            raise ResumeError("sequence result targets a different label set")
        loss = sequence_result.get("loss")
        feasible = bool(sequence_result.get("feasible"))
    else:
        ack_losses = {ack.loss for ack in acks}
        ack_feasible = {ack.feasible for ack in acks}
        if len(ack_losses) != 1 or len(ack_feasible) != 1:
            raise ResumeError("confirmations disagree on the sequence result")
        loss = next(iter(ack_losses))
        feasible = next(iter(ack_feasible))

    if feasible and loss is not None and not math.isfinite(loss):
        raise ResumeError("confirmed sequence loss is outside the finite report range")

    if feasible:
        merged_gradient = reduce_terms(model, terms)
        contribution = (seq["id"], seq["weight"], loss, merged_gradient)
    else:
        contribution = (seq["id"], seq["weight"], None, ())
    new_model, report = finalize_step(
        model, [contribution],
        rate=ticket["model"]["rate"] if rate is None else rate,
        momentum=ticket["model"]["momentum"] if momentum is None else momentum,
    )
    partition_used = [p_lo, *sorted({int(c) for c in splits}), p_hi]
    return ResumeOutcome(
        model=new_model,
        report=report,
        ack_ids=[ack.ack_id for ack in acks],
        recomputed=[{"lo": p_lo, "hi": p_hi, "partition": partition_used,
                     "chain": "segment-kernel"}],
        duplicates=duplicates,
        feasible=feasible,
        loss=loss,
        terms=terms,
        gradient=gradient,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_range(text: str, frames: int) -> tuple[int, int]:
    try:
        lo_text, hi_text = text.split(":", 1)
        lo, hi = int(lo_text), int(hi_text)
    except (ValueError, AttributeError) as error:
        raise ResumeError(f"range must be LO:HI, got {text!r}") from error
    if not (0 <= lo < hi <= frames):
        raise ResumeError(f"range {text} outside [0,{frames}]")
    return lo, hi


def _split_list(text: str | None) -> list[int]:
    if not text:
        return []
    return [int(part) for part in text.split(",") if part.strip()]


def handle_resume_command(args) -> dict:
    command = args.command
    state_dir = Path(args.state_dir)

    if command == "resume-init":
        sample = read_source_sample(args.dataset)
        if getattr(args, "model", None):
            model = read_checkpoint(args.model)
            seed = getattr(args, "seed", 17)
        else:
            model = Model.initialize(args.width, args.vocab, args.seed)
            seed = args.seed
        ticket = create_ticket(
            state_dir, sample, model,
            boundaries=args.boundary, rate=args.rate, momentum=args.momentum,
            seed=seed,
        )
        return {
            "command": command,
            "state_dir": str(state_dir),
            "ticket_id": ticket["ticket_id"],
            "model_fingerprint": ticket["model"]["fingerprint"],
            "iteration": model.iteration,
            "partition": ticket["partition"],
            "boundaries": ticket["boundaries"],
        }

    ticket = read_ticket(state_dir)

    if command == "resume-confirm":
        sample = read_source_sample(args.dataset)
        validate_ticket_for_sample(ticket, sample)
        model = ticket_model(state_dir, ticket)
        frames_total = ticket["sequence"]["frames"]
        lo, hi = _parse_range(args.range, frames_total)
        if hi != frames_total:
            raise ResumeError(
                "resume-confirm publishes the released tail [lo, frames); "
                "confirm the range ending at the full frame count"
            )
        result = align_sample(model, sample)
        ack = build_tail_ack(
            ticket, model, sample, result, lo,
            producer=args.producer or f"pid-{os.getpid()}",
        )
        if args.emit:
            emit_path = Path(args.emit)
            atomic_json_write(emit_path, ack.to_dict())
            return {
                "command": command,
                "emitted": str(emit_path),
                "ack_id": ack.ack_id,
                "lo": ack.lo, "hi": ack.hi,
                "payload_sha256": ack.payload_sha256,
            }
        store = ConfirmationStore(state_dir)
        outcome = store.publish(ack)
        write_sequence_result(state_dir, ack)
        return {
            "command": command,
            "ack_id": outcome.ack_id,
            "new": outcome.new,
            "duplicate": outcome.duplicate,
            "producer": outcome.producer,
            "confirmed_ranges": [f"{a.lo}:{a.hi}" for a in store.load_acks()],
        }

    if command == "resume-send":
        envelope = read_json(Path(args.ack_file))
        ack = AckRecord.from_dict(envelope)
        store = ConfirmationStore(state_dir)
        outcome = store.publish(ack)
        if outcome.new:
            write_sequence_result(state_dir, ack)
        return {
            "command": command,
            "ack_id": outcome.ack_id,
            "new": outcome.new,
            "duplicate": outcome.duplicate,
            "producer": outcome.producer,
            "confirmed_ranges": [f"{a.lo}:{a.hi}" for a in store.load_acks()],
        }

    if command == "resume-run":
        sample = read_source_sample(args.source)
        outcome = resume_sequence(
            state_dir, sample, splits=_split_list(args.split),
        )
        saved = None
        if args.save:
            saved = str(Path(args.save))
            write_checkpoint(saved, outcome.model)
        if args.report:
            atomic_json_write(Path(args.report), outcome.report)
        summary = {
            "command": command,
            "state_dir": str(state_dir),
            "ticket_id": ticket["ticket_id"],
            "iteration": outcome.model.iteration,
            "used_acks": outcome.ack_ids,
            "duplicate_acks_ignored": outcome.duplicates,
            "recomputed": outcome.recomputed,
            "feasible": outcome.feasible,
            "loss": outcome.loss,
            "report": outcome.report,
            "saved_model": saved,
        }
        if args.summary:
            atomic_json_write(Path(args.summary), summary)
        return summary

    raise ResumeError(f"unknown resume command {command!r}")
