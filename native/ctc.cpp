#include "ctc.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <new>
#include <stdexcept>
#include <vector>

namespace {

// A low component retains log-add corrections when a path's loss is large
// enough that adding log(2) to its score would otherwise round away.
struct LogWeight {
    double high;
    double low = 0.0;
};

constexpr LogWeight unreachable{-std::numeric_limits<double>::infinity()};

bool operator<(LogWeight left, LogWeight right) {
    return left.high < right.high || (left.high == right.high && left.low < right.low);
}

LogWeight operator+(LogWeight left, LogWeight right) {
    if (left.high == unreachable.high || right.high == unreachable.high) {
        return unreachable;
    }
    const double sum = left.high + right.high;
    const double right_part = sum - left.high;
    const double roundoff = (left.high - (sum - right_part)) + (right.high - right_part);
    const double tail = roundoff + (left.low + right.low);
    const double high = sum + tail;
    return {high, tail - (high - sum)};
}

double natural_log(LogWeight weight, int scale) {
    return std::scalbn(weight.high + weight.low, scale);
}

LogWeight log_add(LogWeight left, LogWeight right, int scale) {
    if (left.high == unreachable.high || right.high == unreachable.high) {
        return std::max(left, right);
    }
    const LogWeight larger = std::max(left, right);
    const LogWeight offset{-larger.high, -larger.low};
    const double difference = natural_log(std::min(left, right) + offset, scale);
    return larger + LogWeight{std::scalbn(std::log1p(std::exp(difference)), -scale)};
}

bool can_skip(const std::vector<size_t>& symbols, size_t state) {
    return state >= 2 && symbols[state] != 0 && symbols[state] != symbols[state - 2];
}

}  // namespace

ctc_status ctc_align(
    const double* logits, size_t frames, size_t vocab,
    const size_t* labels, size_t label_count,
    double* loss, double* gradient, double* posterior
) {
    const size_t max_cells = std::vector<LogWeight>().max_size();
    if (vocab == 0 || frames > max_cells / vocab ||
        label_count > (max_cells - 1) / 2 || loss == nullptr ||
        (label_count != 0 && labels == nullptr)) {
        return CTC_INVALID_INPUT;
    }

    const size_t cells = frames * vocab;
    if (cells != 0 && (logits == nullptr || gradient == nullptr || posterior == nullptr)) {
        return CTC_INVALID_INPUT;
    }
    for (size_t i = 0; i < cells; ++i) {
        if (!std::isfinite(logits[i])) {
            return CTC_INVALID_INPUT;
        }
    }

    size_t minimum_frames = label_count;
    for (size_t i = 0; i < label_count; ++i) {
        if (labels[i] == 0 || labels[i] >= vocab) {
            return CTC_INVALID_INPUT;
        }
        if (i > 0 && labels[i] == labels[i - 1]) {
            ++minimum_frames;
        }
    }

    if (frames < minimum_frames) {
        *loss = -unreachable.high;
        if (cells != 0) {
            std::fill_n(gradient, cells, 0.0);
            std::fill_n(posterior, cells, 0.0);
        }
        return CTC_INFEASIBLE;
    }
    if (frames == 0) {
        *loss = 0.0;
        return CTC_OK;
    }

    const size_t states = 2 * label_count + 1;
    if (frames > max_cells / states) {
        return CTC_INVALID_INPUT;
    }

    try {
        std::vector<size_t> symbols(states, 0);
        for (size_t i = 0; i < label_count; ++i) {
            symbols[2 * i + 1] = labels[i];
        }

        // Use power-of-two units with room for a whole path even at the limits
        // of finite double inputs. Convert to natural log units for exp/log1p.
        const int scale = static_cast<int>(std::bit_width(frames)) + 2;
        std::vector<LogWeight> log_probabilities(cells);
        for (size_t t = 0; t < frames; ++t) {
            const double* row = logits + t * vocab;
            LogWeight* log_row = log_probabilities.data() + t * vocab;
            const double* maximum = std::max_element(row, row + vocab);
            const double peak = std::scalbn(*maximum, -scale);
            double remaining_mass = 0.0;
            for (size_t k = 0; k < vocab; ++k) {
                log_row[k] = LogWeight{std::scalbn(row[k], -scale)} + LogWeight{-peak};
                if (row + k != maximum) {
                    remaining_mass += std::exp(natural_log(log_row[k], scale));
                }
            }
            const LogWeight normalization{-std::scalbn(std::log1p(remaining_mass), -scale)};
            for (size_t k = 0; k < vocab; ++k) {
                log_row[k] = log_row[k] + normalization;
            }
        }

        // Alpha includes the current frame emission.
        std::vector<LogWeight> alpha(frames * states, unreachable);
        alpha[0] = log_probabilities[0];
        if (states > 1) {
            alpha[1] = log_probabilities[symbols[1]];
        }
        for (size_t t = 1; t < frames; ++t) {
            const LogWeight* previous = alpha.data() + (t - 1) * states;
            for (size_t s = 0; s < states; ++s) {
                LogWeight incoming = previous[s];
                if (s > 0) {
                    incoming = log_add(incoming, previous[s - 1], scale);
                }
                if (can_skip(symbols, s)) {
                    incoming = log_add(incoming, previous[s - 2], scale);
                }
                alpha[t * states + s] = incoming + log_probabilities[t * vocab + symbols[s]];
            }
        }

        // Paths end at the last blank or at the last label.
        LogWeight log_mass = alpha.back();
        if (states > 1) {
            log_mass = log_add(log_mass, alpha[alpha.size() - 2], scale);
        }
        *loss = std::max(0.0, -natural_log(log_mass, scale));

        // Beta excludes the current frame emission.
        std::vector<LogWeight> beta(states, unreachable);
        std::vector<LogWeight> previous_beta(states);
        beta[states - 1] = {0.0};
        if (states > 1) {
            beta[states - 2] = {0.0};
        }
        for (size_t t = frames; t-- > 0;) {
            const LogWeight* alpha_row = alpha.data() + t * states;
            const LogWeight* log_row = log_probabilities.data() + t * vocab;
            double* posterior_row = posterior + t * vocab;
            std::fill_n(posterior_row, vocab, 0.0);

            LogWeight peak = unreachable;
            for (size_t s = 0; s < states; ++s) {
                peak = std::max(peak, alpha_row[s] + beta[s]);
            }
            const LogWeight offset{-peak.high, -peak.low};
            double mass = 0.0;
            for (size_t s = 0; s < states; ++s) {
                const double weight = std::exp(natural_log(alpha_row[s] + beta[s] + offset, scale));
                posterior_row[symbols[s]] += weight;
                mass += weight;
            }
            for (size_t k = 0; k < vocab; ++k) {
                posterior_row[k] /= mass;
                gradient[t * vocab + k] = std::exp(natural_log(log_row[k], scale)) - posterior_row[k];
            }

            if (t > 0) {
                for (size_t s = 0; s < states; ++s) {
                    LogWeight outgoing = beta[s] + log_row[symbols[s]];
                    if (s + 1 < states) {
                        outgoing = log_add(outgoing, beta[s + 1] + log_row[symbols[s + 1]], scale);
                    }
                    if (s + 2 < states && can_skip(symbols, s + 2)) {
                        outgoing = log_add(outgoing, beta[s + 2] + log_row[symbols[s + 2]], scale);
                    }
                    previous_beta[s] = outgoing;
                }
                beta.swap(previous_beta);
            }
        }
    } catch (const std::bad_alloc&) {
        return CTC_ALLOCATION_FAILED;
    } catch (const std::length_error&) {
        return CTC_ALLOCATION_FAILED;
    }

    return CTC_OK;
}

namespace {

// Build the per-row normalized log-probability table for one frame span,
// using the global frame count to pick the arithmetic scale (must match
// ctc_align for the same sequence).
std::vector<LogWeight> segment_log_probabilities(
    const double* logits, size_t frames, size_t vocab, int scale
) {
    std::vector<LogWeight> log_probabilities(frames * vocab);
    for (size_t t = 0; t < frames; ++t) {
        const double* row = logits + t * vocab;
        LogWeight* log_row = log_probabilities.data() + t * vocab;
        const double* maximum = std::max_element(row, row + vocab);
        const double peak = std::scalbn(*maximum, -scale);
        double remaining_mass = 0.0;
        for (size_t k = 0; k < vocab; ++k) {
            log_row[k] = LogWeight{std::scalbn(row[k], -scale)} + LogWeight{-peak};
            if (row + k != maximum) {
                remaining_mass += std::exp(natural_log(log_row[k], scale));
            }
        }
        const LogWeight normalization{-std::scalbn(std::log1p(remaining_mass), -scale)};
        for (size_t k = 0; k < vocab; ++k) {
            log_row[k] = log_row[k] + normalization;
        }
    }
    return log_probabilities;
}

void write_message_pairs(const std::vector<LogWeight>& message,
                         double* out_high, double* out_low) {
    if (out_high == nullptr || out_low == nullptr) {
        return;
    }
    for (size_t s = 0; s < message.size(); ++s) {
        out_high[s] = message[s].high;
        out_low[s] = message[s].low;
    }
}

std::vector<LogWeight> read_message_pairs(
    const double* in_high, const double* in_low, size_t states
) {
    std::vector<LogWeight> message(states, unreachable);
    if (in_high != nullptr && in_low != nullptr) {
        for (size_t s = 0; s < states; ++s) {
            message[s] = LogWeight{in_high[s], in_low[s]};
        }
    }
    return message;
}

}  // namespace

ctc_status ctc_segment(
    const double* logits, size_t frames, size_t vocab,
    const size_t* labels, size_t label_count,
    size_t lo, size_t hi, size_t total_frames,
    int flags,
    const double* left_high, const double* left_low,
    const double* right_high, const double* right_low,
    double* gradient, double* posterior,
    double* out_forward_high, double* out_forward_low,
    double* out_backward_high, double* out_backward_low
) {
    if ((flags & ~(CTC_SEG_FORWARD | CTC_SEG_BACKWARD | CTC_SEG_GRADIENTS)) != 0 ||
        flags == 0 || vocab == 0 || frames == 0 || lo >= hi ||
        hi > total_frames || frames != hi - lo || total_frames == 0) {
        return CTC_INVALID_INPUT;
    }
    const bool want_forward = (flags & CTC_SEG_FORWARD) != 0 || (flags & CTC_SEG_GRADIENTS) != 0;
    const bool want_backward = (flags & CTC_SEG_BACKWARD) != 0 || (flags & CTC_SEG_GRADIENTS) != 0;
    const bool want_gradients = (flags & CTC_SEG_GRADIENTS) != 0;

    const size_t cells = frames * vocab;
    if (logits == nullptr) {
        return CTC_INVALID_INPUT;
    }
    for (size_t i = 0; i < cells; ++i) {
        if (!std::isfinite(logits[i])) {
            return CTC_INVALID_INPUT;
        }
    }
    for (size_t i = 0; i < label_count; ++i) {
        if (labels[i] == 0 || labels[i] >= vocab) {
            return CTC_INVALID_INPUT;
        }
    }
    if (want_gradients && (gradient == nullptr || posterior == nullptr)) {
        return CTC_INVALID_INPUT;
    }
    if ((flags & CTC_SEG_FORWARD) != 0 &&
        (out_forward_high == nullptr || out_forward_low == nullptr)) {
        return CTC_INVALID_INPUT;
    }
    if ((flags & CTC_SEG_BACKWARD) != 0 &&
        (out_backward_high == nullptr || out_backward_low == nullptr)) {
        return CTC_INVALID_INPUT;
    }
    if (lo > 0 && (left_high == nullptr || left_low == nullptr) && want_forward) {
        return CTC_INVALID_INPUT;
    }
    if (hi < total_frames && (right_high == nullptr || right_low == nullptr) && want_backward) {
        return CTC_INVALID_INPUT;
    }

    const size_t states = 2 * label_count + 1;
    try {
        std::vector<size_t> symbols(states, 0);
        for (size_t i = 0; i < label_count; ++i) {
            symbols[2 * i + 1] = labels[i];
        }

        // Match the full kernel's scale exactly so boundary continuations
        // perform the same compensated arithmetic as one whole run.
        const int scale = static_cast<int>(std::bit_width(total_frames)) + 2;
        std::vector<LogWeight> log_probabilities =
            segment_log_probabilities(logits, frames, vocab, scale);

        std::vector<LogWeight> alpha;
        if (want_forward) {
            alpha.assign(frames * states, unreachable);
            if (lo == 0) {
                // Frame-zero initialization is identical to ctc_align.
                alpha[0] = log_probabilities[0];
                if (states > 1) {
                    alpha[1] = log_probabilities[symbols[1]];
                }
            } else {
                std::vector<LogWeight> previous =
                    read_message_pairs(left_high, left_low, states);
                for (size_t i = 0; i < frames; ++i) {
                    const LogWeight* log_row = log_probabilities.data() + i * vocab;
                    LogWeight* row = alpha.data() + i * states;
                    for (size_t s = 0; s < states; ++s) {
                        LogWeight incoming = previous[s];
                        if (s > 0) {
                            incoming = log_add(incoming, previous[s - 1], scale);
                        }
                        if (can_skip(symbols, s)) {
                            incoming = log_add(incoming, previous[s - 2], scale);
                        }
                        row[s] = incoming + log_row[symbols[s]];
                    }
                    previous = std::vector<LogWeight>(row, row + states);
                }
            }
            if (lo == 0) {
                // The loop above only handled the seeded case; run the
                // recurrence for local frames 1..frames-1 from the init row.
                for (size_t t = 1; t < frames; ++t) {
                    const LogWeight* previous = alpha.data() + (t - 1) * states;
                    const LogWeight* log_row = log_probabilities.data() + t * vocab;
                    LogWeight* row = alpha.data() + t * states;
                    for (size_t s = 0; s < states; ++s) {
                        LogWeight incoming = previous[s];
                        if (s > 0) {
                            incoming = log_add(incoming, previous[s - 1], scale);
                        }
                        if (can_skip(symbols, s)) {
                            incoming = log_add(incoming, previous[s - 2], scale);
                        }
                        row[s] = incoming + log_row[symbols[s]];
                    }
                }
            }
            const LogWeight* end_row = alpha.data() + (frames - 1) * states;
            std::vector<LogWeight> forward_message(end_row, end_row + states);
            write_message_pairs(forward_message, out_forward_high, out_forward_low);
        }

        if (want_backward) {
            std::vector<LogWeight> beta(states, unreachable);
            if (hi == total_frames) {
                beta[states - 1] = {0.0};
                if (states > 1) {
                    beta[states - 2] = {0.0};
                }
            } else {
                beta = read_message_pairs(right_high, right_low, states);
            }
            std::vector<LogWeight> previous_beta(states);

            for (size_t descending = frames; descending-- > 0;) {
                const size_t t = descending;  // local frame index
                const LogWeight* alpha_row = want_gradients ? alpha.data() + t * states : nullptr;
                const LogWeight* log_row = log_probabilities.data() + t * vocab;
                double* posterior_row = want_gradients ? posterior + t * vocab : nullptr;

                if (want_gradients) {
                    std::fill_n(posterior_row, vocab, 0.0);
                    LogWeight peak = unreachable;
                    for (size_t s = 0; s < states; ++s) {
                        peak = std::max(peak, alpha_row[s] + beta[s]);
                    }
                    const LogWeight offset{-peak.high, -peak.low};
                    double mass = 0.0;
                    for (size_t s = 0; s < states; ++s) {
                        const double weight =
                            std::exp(natural_log(alpha_row[s] + beta[s] + offset, scale));
                        posterior_row[symbols[s]] += weight;
                        mass += weight;
                    }
                    for (size_t k = 0; k < vocab; ++k) {
                        posterior_row[k] /= mass;
                        gradient[t * vocab + k] =
                            std::exp(natural_log(log_row[k], scale)) - posterior_row[k];
                    }
                }

                // Always advance the backward message one frame left; the
                // final swap leaves Q[lo-1] in beta.
                for (size_t s = 0; s < states; ++s) {
                    LogWeight outgoing = beta[s] + log_row[symbols[s]];
                    if (s + 1 < states) {
                        outgoing = log_add(outgoing, beta[s + 1] + log_row[symbols[s + 1]], scale);
                    }
                    if (s + 2 < states && can_skip(symbols, s + 2)) {
                        outgoing = log_add(outgoing, beta[s + 2] + log_row[symbols[s + 2]], scale);
                    }
                    previous_beta[s] = outgoing;
                }
                beta.swap(previous_beta);
            }
            write_message_pairs(beta, out_backward_high, out_backward_low);
        }
    } catch (const std::bad_alloc&) {
        return CTC_ALLOCATION_FAILED;
    } catch (const std::length_error&) {
        return CTC_ALLOCATION_FAILED;
    }

    return CTC_OK;
}
