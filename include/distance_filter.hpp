#pragma once

#include <algorithm>
#include <deque>
#include <optional>
#include <vector>

namespace outpost {

// Causal 1D distance filter:
// Stage 1: Causal sliding median over the most recent `median_window` samples (rejects single-point spikes).
// Stage 2: First-order causal exponential moving average (EMA):
//          y_0 = m_0, y_n = alpha * m_n + (1 - alpha) * y_{n-1}.
class DistanceFilter {
public:
    DistanceFilter(int median_window = 3, double alpha = 0.20)
        : median_window_(std::max(1, median_window)), alpha_(alpha) {}

    void reset() {
        history_.clear();
        ema_state_.reset();
    }

    double update(double observed_m) {
        history_.push_back(observed_m);
        while (static_cast<int>(history_.size()) > median_window_) {
            history_.pop_front();
        }

        std::vector<double> sorted(history_.begin(), history_.end());
        std::sort(sorted.begin(), sorted.end());
        const size_t n = sorted.size();
        const double median_val = (n % 2 == 1)
            ? sorted[n / 2]
            : 0.5 * (sorted[n / 2 - 1] + sorted[n / 2]);

        if (!ema_state_.has_value()) {
            ema_state_ = median_val;
        } else {
            ema_state_ = alpha_ * median_val + (1.0 - alpha_) * (*ema_state_);
        }
        return *ema_state_;
    }

    int median_window() const { return median_window_; }
    double alpha() const { return alpha_; }

private:
    int median_window_;
    double alpha_;
    std::deque<double> history_;
    std::optional<double> ema_state_;
};

} // namespace outpost
