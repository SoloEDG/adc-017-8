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

#ifdef __cplusplus
}
#endif

#endif
