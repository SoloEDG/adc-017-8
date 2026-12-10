"""Python interface to the C++ full-sequence CTC kernel."""

import ctypes
from dataclasses import dataclass
from functools import lru_cache
import math
import operator
import os
from pathlib import Path
import sys


@dataclass(frozen=True)
class AlignmentResult:
    loss: float
    gradient: tuple[tuple[float, ...], ...]
    posterior: tuple[tuple[float, ...], ...]
    feasible: bool


@dataclass(frozen=True)
class SegmentResult:
    """DP outputs for one contiguous global frame span [lo, hi).

    Messages are state vectors of (high, low) compensated log-weight pairs;
    they round-trip the kernel's internal arithmetic exactly through JSON.
    Empty tuples mark sweeps that were not requested.
    """

    gradient: tuple[tuple[float, ...], ...]
    posterior: tuple[tuple[float, ...], ...]
    forward_message: tuple[tuple[float, float], ...]
    backward_message: tuple[tuple[float, float], ...]


_SEG_FORWARD = 1 << 0
_SEG_BACKWARD = 1 << 1
_SEG_GRADIENTS = 1 << 2


@lru_cache(maxsize=1)
def _native_library():
    suffix = ".dylib" if sys.platform == "darwin" else ".so"
    default_path = Path(__file__).resolve().parent.parent / "build" / f"libctc{suffix}"
    path = Path(os.environ.get("ALIGNLAB_CTC_LIB", default_path)).resolve()
    try:
        library = ctypes.CDLL(str(path))
    except OSError as error:
        raise RuntimeError(f"Could not load the CTC library at {path}. Run make check first.") from error
    double_pointer = ctypes.POINTER(ctypes.c_double)
    size_pointer = ctypes.POINTER(ctypes.c_size_t)
    align = library.ctc_align
    align.argtypes = (
        double_pointer, ctypes.c_size_t, ctypes.c_size_t,
        size_pointer, ctypes.c_size_t,
        double_pointer, double_pointer, double_pointer,
    )
    align.restype = ctypes.c_int
    segment = library.ctc_segment
    segment.argtypes = (
        double_pointer, ctypes.c_size_t, ctypes.c_size_t,
        size_pointer, ctypes.c_size_t,
        ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
        ctypes.c_int,
        double_pointer, double_pointer,
        double_pointer, double_pointer,
        double_pointer, double_pointer,
        double_pointer, double_pointer,
        double_pointer, double_pointer,
    )
    segment.restype = ctypes.c_int
    return library


@lru_cache(maxsize=1)
def _native_align():
    return _native_library().ctc_align


def _integer(value, name):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    try:
        return operator.index(value)
    except TypeError as error:
        raise ValueError(f"{name} must be an integer") from error


def _logit(value):
    if isinstance(value, (str, bytes, bool)):
        raise ValueError("logits must contain finite numbers")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("logits must contain finite numbers") from error
    if not math.isfinite(result):
        raise ValueError("logits must contain finite numbers")
    return result


def align(logits, labels, vocab=None):
    """Align raw logits to labels with blank 0, returning loss, gradient and posterior.

    Logits have shape [frames, vocab]. The width is inferred from the first
    row unless provided explicitly and is required when there are zero frames.
    Labels are integer IDs in [1, vocab). An infeasible target returns positive
    infinity and zero-filled gradient and posterior matrices. When a feasible
    loss exceeds the range of float, the loss is infinite and the matrices
    still describe the valid alignment.
    """
    try:
        rows = tuple(tuple(row) for row in logits)
        targets = tuple(_integer(label, "label") for label in labels)
    except TypeError as error:
        raise ValueError("expected an iterable of logit rows and an iterable of labels") from error

    if vocab is None:
        if not rows:
            raise ValueError("vocab is required when there are no frames")
        vocab = len(rows[0])
    vocab = _integer(vocab, "vocab")
    if not 1 <= vocab <= ctypes.c_size_t(-1).value:
        raise ValueError("vocab must be a positive size_t")
    if any(len(row) != vocab for row in rows):
        raise ValueError("every logit row must have vocab entries")
    if any(not 1 <= label < vocab for label in targets):
        raise ValueError("labels must be in [1, vocab)")

    cells = len(rows) * vocab
    logit_array = (ctypes.c_double * cells)(*(_logit(value) for row in rows for value in row))
    target_array = (ctypes.c_size_t * len(targets))(*targets)
    gradient = (ctypes.c_double * cells)()
    posterior = (ctypes.c_double * cells)()
    loss = ctypes.c_double()
    status = _native_align()(
        logit_array, len(rows), vocab, target_array, len(targets),
        ctypes.byref(loss), gradient, posterior,
    )
    if status == 2:
        raise ValueError("invalid dimensions or values for the CTC kernel")
    if status == 3:
        raise MemoryError("the CTC kernel could not allocate its working arrays")
    if status not in (0, 1):
        raise RuntimeError(f"unexpected CTC status {status}")

    return AlignmentResult(
        loss.value,
        tuple(tuple(gradient[start:start + vocab]) for start in range(0, cells, vocab)),
        tuple(tuple(posterior[start:start + vocab]) for start in range(0, cells, vocab)),
        status == 0,
    )


def _message_arrays(message, states, name):
    if message is None:
        return None, None
    try:
        pairs = tuple((float(pair[0]), float(pair[1])) for pair in message)
    except (TypeError, IndexError, ValueError) as error:
        raise ValueError(f"{name} must be a sequence of (high, low) pairs") from error
    if len(pairs) != states:
        raise ValueError(f"{name} must contain {states} state pairs")
    high = (ctypes.c_double * states)(*(pair[0] for pair in pairs))
    low = (ctypes.c_double * states)(*(pair[1] for pair in pairs))
    return high, low


def align_segment(
    logits,
    labels,
    lo,
    hi,
    total_frames=None,
    left=None,
    right=None,
    *,
    gradients=True,
    forward=False,
    backward=False,
    vocab=None,
):
    """Run the CTC forward/backward chain for one frame segment [lo, hi).

    `logits` are the segment rows only (``hi - lo`` rows). Boundary
    messages are ``(high, low)`` pair sequences over ``2*len(labels)+1``
    states: `left` is alpha[lo-1] (omit exactly when lo == 0) and `right`
    is the beta vector at frame hi-1 (omit exactly when hi == total_frames).

    With ``gradients=True`` the segment rows' gradient/posterior are
    returned and both boundary seeds must be available. Request
    ``forward``/``backward`` to also receive the outgoing cut messages
    (alpha[hi-1] / Q[lo-1]); message-only sweeps need no gradient buffers.
    """
    try:
        rows = tuple(tuple(row) for row in logits)
        targets = tuple(_integer(label, "label") for label in labels)
        lo = _integer(lo, "lo")
        hi = _integer(hi, "hi")
    except TypeError as error:
        raise ValueError("expected an iterable of logit rows and an iterable of labels") from error

    if vocab is None:
        if not rows:
            raise ValueError("vocab is required when the segment has no frames")
        vocab = len(rows[0])
    vocab = _integer(vocab, "vocab")
    if not 1 <= vocab <= ctypes.c_size_t(-1).value:
        raise ValueError("vocab must be a positive size_t")
    segment_frames = len(rows)
    if segment_frames == 0 or lo < 0 or hi <= lo:
        raise ValueError("segment must cover a non-empty [lo, hi) range")
    if total_frames is None:
        total_frames = hi
    total_frames = _integer(total_frames, "total_frames")
    if hi > total_frames or total_frames == 0:
        raise ValueError("segment range must fit inside total_frames")
    if any(len(row) != vocab for row in rows):
        raise ValueError("every logit row must have vocab entries")
    if any(not 1 <= label < vocab for label in targets):
        raise ValueError("labels must be in [1, vocab)")

    flags = 0
    if gradients:
        flags |= _SEG_GRADIENTS
    if forward:
        flags |= _SEG_FORWARD
    if backward:
        flags |= _SEG_BACKWARD
    if flags == 0:
        raise ValueError("request at least one segment output")

    states = 2 * len(targets) + 1
    left_high, left_low = _message_arrays(left, states, "left message")
    right_high, right_low = _message_arrays(right, states, "right message")
    if (flags & _SEG_GRADIENTS) or forward or backward:
        if lo > 0 and left_high is None and (gradients or forward):
            raise ValueError("lo > 0 requires the left alpha boundary message")
        if hi < total_frames and right_high is None and (gradients or backward):
            raise ValueError("hi < total_frames requires the right beta boundary message")

    cells = segment_frames * vocab
    logit_array = (ctypes.c_double * cells)(*(_logit(value) for row in rows for value in row))
    target_array = (ctypes.c_size_t * len(targets))(*targets)
    gradient = (ctypes.c_double * cells)() if gradients else None
    posterior = (ctypes.c_double * cells)() if gradients else None
    out_fwd_high = (ctypes.c_double * states)() if forward or gradients else None
    out_fwd_low = (ctypes.c_double * states)() if forward or gradients else None
    out_bwd_high = (ctypes.c_double * states)() if backward or gradients else None
    out_bwd_low = (ctypes.c_double * states)() if backward or gradients else None

    status = _native_library().ctc_segment(
        logit_array, segment_frames, vocab,
        target_array, len(targets),
        lo, hi, total_frames, flags,
        left_high, left_low, right_high, right_low,
        gradient, posterior,
        out_fwd_high, out_fwd_low, out_bwd_high, out_bwd_low,
    )
    if status == 2:
        raise ValueError("invalid dimensions or values for the segmented CTC kernel")
    if status == 3:
        raise MemoryError("the segmented CTC kernel could not allocate its working arrays")
    if status not in (0, 1):
        raise RuntimeError(f"unexpected segmented CTC status {status}")

    gradient_rows = (
        tuple(tuple(gradient[start:start + vocab]) for start in range(0, cells, vocab))
        if gradients else ()
    )
    posterior_rows = (
        tuple(tuple(posterior[start:start + vocab]) for start in range(0, cells, vocab))
        if gradients else ()
    )

    def pairs(high, low):
        if high is None:
            return ()
        return tuple((high[s], low[s]) for s in range(states))

    return SegmentResult(
        gradient_rows,
        posterior_rows,
        pairs(out_fwd_high, out_fwd_low),
        pairs(out_bwd_high, out_bwd_low),
    )
