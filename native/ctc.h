#ifndef ALIGNLAB_CTC_H
#define ALIGNLAB_CTC_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

enum ctc_status {
    CTC_OK = 0,
    CTC_INFEASIBLE = 1,
    CTC_INVALID_INPUT = 2,
    CTC_ALLOCATION_FAILED = 3,
};

// Logits and outputs are disjoint row-major buffers of frames * vocab doubles.
// Blank is 0 and labels are in [1, vocab). Zero-length buffers may be null.
// Infeasible targets yield positive infinity and zero output matrices.
enum ctc_status ctc_align(
    const double* logits, size_t frames, size_t vocab,
    const size_t* labels, size_t label_count,
    double* loss, double* gradient, double* posterior
);

/*
 * Segmented continuation of one sequence's forward-backward chain.
 *
 * `logits` holds only the rows of the contiguous global frame range
 * [lo, hi), so `frames` must equal hi - lo. `total_frames` is the length
 * of the whole sequence; it selects the same power-of-two arithmetic
 * scale as ctc_align, which keeps a resumed segment bit-for-bit aligned
 * with a full-sequence run.
 *
 * Boundary messages are vectors of `states = 2*label_count + 1`
 * compensated log-weights, each value passed as its exact (high, low)
 * pair (the internal LogWeight representation). A NULL seed means the
 * corresponding sequence end:
 *   left_high/left_low   = alpha[lo-1], required when lo > 0
 *   right_high/right_low = beta at frame hi-1 (Q[hi-1]), required when hi < total_frames
 *
 * Flags select the sweeps. Output message buffers (states doubles each
 * for high and low) receive alpha[hi-1] and Q[lo-1] respectively when
 * the matching sweep runs. GRADIENTS requires both seeds and fills
 * `gradient`/`posterior` for the segment rows with the same formulas as
 * ctc_align.
 */
enum ctc_segment_flags {
    CTC_SEG_FORWARD   = 1 << 0,
    CTC_SEG_BACKWARD  = 1 << 1,
    CTC_SEG_GRADIENTS = 1 << 2,
};

enum ctc_status ctc_segment(
    const double* logits, size_t frames, size_t vocab,
    const size_t* labels, size_t label_count,
    size_t lo, size_t hi, size_t total_frames,
    int flags,
    const double* left_high, const double* left_low,
    const double* right_high, const double* right_low,
    double* gradient, double* posterior,
    double* out_forward_high, double* out_forward_low,
    double* out_backward_high, double* out_backward_low
);

#ifdef __cplusplus
}
#endif

#endif
