#pragma once

#include "constants.hpp"
#include <opencv2/core.hpp>
#include <array>
#include <string>
#include <vector>

namespace outpost {

struct ArmorCandidate {
    int candidate_id = 0;
    std::array<cv::Point2d, 4> corners_px{}; // 0:TL, 1:TR, 2:BR, 3:BL
    double center_u_px = 0.0;
    double center_v_px = 0.0;

    bool pnp_valid = false;
    bool quality_passed = false;
    cv::Vec3d rvec{0.0, 0.0, 0.0};
    cv::Vec3d tvec{0.0, 0.0, 0.0};
    double reprojection_error_px = 0.0;
    double distance_raw_m = 0.0;

    PlateId plate_id = PlateId::Unknown;
    bool used_for_state = false;
    bool used_for_distance_filter = false;
    bool has_distance_filtered = false;
    double distance_filtered_m = 0.0;
    std::string reason;
};

class DetectorPnP {
public:
    DetectorPnP();

    // Detect armor candidates in a BGR frame, sort stably by (center_u_px, center_v_px),
    // assign candidate_id = 0..n-1, and solve PnP (SOLVEPNP_IPPE) + reprojection error.
    std::vector<ArmorCandidate> detect_and_solve(const cv::Mat& bgr_frame) const;

private:
    cv::Mat camera_matrix_;
    cv::Mat dist_coeffs_;
    std::vector<cv::Point3d> object_points_;
};

} // namespace outpost
