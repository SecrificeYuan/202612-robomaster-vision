#pragma once

#include "constants.hpp"
#include "detector_pnp.hpp"
#include "distance_filter.hpp"
#include <opencv2/core.hpp>
#include <array>
#include <optional>
#include <string>
#include <vector>

namespace outpost {

struct FrameState {
    int frame_id = 0;
    double time_s = 0.0;
    StateStatus status = StateStatus::NoObservation;
    int segment_id = -1;
    std::string primary_plate_id;
    cv::Vec3d rotation_center_m{0.0, 0.0, 0.0};
    cv::Vec3d axis{0.0, 0.0, 0.0};
    double theta_rad = 0.0;
    double omega_rad_s = 0.0;
};

struct MappingFitSummary {
    int phase_sign = 1; // +1 or -1
    double rmse_m = 0.0;
    size_t num_observations = 0;
    bool converged = false;
};

class RotationEstimator {
public:
    RotationEstimator(int filter_median_window = 3, double filter_alpha = 0.17);

    // Strictly causal per-frame processing: uses only observations up to frame_id.
    FrameState process_frame(int frame_id, double time_s, bool is_masked,
                             std::vector<ArmorCandidate>& candidates);

    bool mapping_locked() const { return mapping_locked_; }
    int locked_phase_sign() const { return locked_phase_sign_; }
    const std::array<MappingFitSummary, 2>& init_mapping_summaries() const {
        return init_mapping_summaries_;
    }

private:
    struct ObsRecord {
        double time_s = 0.0;
        cv::Vec3d p_m{0.0, 0.0, 0.0};
        PlateId plate_id = PlateId::Unknown;
        double theta_unwrapped_rad = 0.0;
    };

    bool initialized_ = false;
    bool mapping_locked_ = false;
    int locked_phase_sign_ = 1;
    int segment_id_ = -1;

    // Current model parameters
    cv::Vec3d center_{0.0, 0.0, 0.0};
    cv::Vec3d axis_{0.0, -1.0, 0.0};
    cv::Vec3d e0_{1.0, 0.0, 0.0};
    cv::Vec3d e90_{0.0, 0.0, 1.0};
    double t0_s_ = 0.0;
    double theta0_rad_ = 0.0;
    double omega_rad_s_ = 0.0;
    double last_valid_time_s_ = 0.0;
    double last_valid_theta_rad_ = 0.0;

    // Buffers
    std::vector<ObsRecord> init_buffer_;
    std::vector<ObsRecord> segment_history_;

    // Per-plate independent causal distance filters (no timeout reset)
    std::array<DistanceFilter, 3> plate_filters_;

    std::array<MappingFitSummary, 2> init_mapping_summaries_{};
};

} // namespace outpost
