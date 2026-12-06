#include "detector_pnp.hpp"

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <vector>

namespace outpost {

namespace {

struct LightBar {
    cv::Point2d center;
    cv::Point2d top;
    cv::Point2d bottom;
    double dx = 0.0; // unit vector pointing upward (dy <= 0)
    double dy = -1.0;
    double length = 0.0;
    double width = 0.0;
};

struct PairScore {
    double score = 0.0;
    size_t i = 0;
    size_t j = 0;
    size_t left_idx = 0;
    size_t right_idx = 0;
};

} // namespace

DetectorPnP::DetectorPnP() {
    camera_matrix_ = cv::Mat::zeros(3, 3, CV_64F);
    camera_matrix_.at<double>(0, 0) = kCameraFx;
    camera_matrix_.at<double>(0, 2) = kCameraCx;
    camera_matrix_.at<double>(1, 1) = kCameraFy;
    camera_matrix_.at<double>(1, 2) = kCameraCy;
    camera_matrix_.at<double>(2, 2) = 1.0;

    dist_coeffs_ = cv::Mat::zeros(1, 5, CV_64F);
    for (int i = 0; i < 5; ++i) {
        dist_coeffs_.at<double>(0, i) = kDistCoeffs[i];
    }

    const double hw = kArmorWidthM * 0.5;
    const double hh = kArmorHeightM * 0.5;
    object_points_ = {
        cv::Point3d(-hw, -hh, 0.0), // corner0: top-left
        cv::Point3d( hw, -hh, 0.0), // corner1: top-right
        cv::Point3d( hw,  hh, 0.0), // corner2: bottom-right
        cv::Point3d(-hw,  hh, 0.0)  // corner3: bottom-left
    };
}

std::vector<ArmorCandidate> DetectorPnP::detect_and_solve(const cv::Mat& bgr_frame) const {
    std::vector<ArmorCandidate> candidates;
    if (bgr_frame.empty() || bgr_frame.channels() != 3) {
        return candidates;
    }

    // Segment bright regions on R channel (avoids clipping overexposed white cores)
    // and verify orange-red dominance via contour mean(R - B) > 40.
    std::vector<cv::Mat> channels;
    cv::split(bgr_frame, channels);
    cv::Mat mask;
    cv::threshold(channels[2], mask, 115, 255, cv::THRESH_BINARY);

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);

    std::vector<LightBar> bars;
    bars.reserve(contours.size());

    for (const auto& contour : contours) {
        if (contour.size() < 5 || cv::contourArea(contour) < 20.0) {
            continue;
        }

        const cv::Rect bbox = cv::boundingRect(contour);
        double rb_sum = 0.0;
        int rb_cnt = 0;
        for (int row = bbox.y; row < bbox.y + bbox.height; ++row) {
            const uint8_t* p_b = channels[0].ptr<uint8_t>(row);
            const uint8_t* p_r = channels[2].ptr<uint8_t>(row);
            for (int col = bbox.x; col < bbox.x + bbox.width; ++col) {
                if (p_r[col] > 115) {
                    rb_sum += static_cast<double>(p_r[col]) - static_cast<double>(p_b[col]);
                    ++rb_cnt;
                }
            }
        }
        if (rb_cnt == 0 || (rb_sum / static_cast<double>(rb_cnt)) < 40.0) {
            continue;
        }

        const cv::RotatedRect rect = cv::minAreaRect(contour);
        const double rw = rect.size.width;
        const double rh = rect.size.height;
        double length = 0.0;
        double width = 0.0;
        double angle_rad = 0.0;

        if (rw < rh) {
            length = rh;
            width = rw;
            angle_rad = static_cast<double>(rect.angle) * kPi / 180.0;
        } else {
            length = rw;
            width = rh;
            angle_rad = (static_cast<double>(rect.angle) + 90.0) * kPi / 180.0;
        }

        double dx = std::sin(angle_rad);
        double dy = -std::cos(angle_rad);
        if (dy > 0.0) {
            dx = -dx;
            dy = -dy;
        }

        const double tilt_deg = std::abs(std::atan2(dx, -dy)) * 180.0 / kPi;
        if (length < 15.0 || length / std::max(width, 1.0) < 1.5 || tilt_deg > 35.0) {
            continue;
        }

        LightBar bar;
        bar.center = cv::Point2d(rect.center.x, rect.center.y);
        bar.dx = dx;
        bar.dy = dy;
        bar.length = length;
        bar.width = width;
        bar.top = cv::Point2d(bar.center.x + dx * length * 0.5,
                              bar.center.y + dy * length * 0.5);
        bar.bottom = cv::Point2d(bar.center.x - dx * length * 0.5,
                                 bar.center.y - dy * length * 0.5);
        bars.push_back(bar);
    }

    // Score valid pairs and enforce 1-to-1 light-bar assignment (a bar belongs to at most one plate)
    constexpr double kNominalAspect = kArmorWidthM / kArmorHeightM; // 2.4107
    std::vector<PairScore> pair_scores;
    for (size_t i = 0; i < bars.size(); ++i) {
        for (size_t j = i + 1; j < bars.size(); ++j) {
            size_t left_idx = i;
            size_t right_idx = j;
            if (bars[left_idx].center.x > bars[right_idx].center.x) {
                std::swap(left_idx, right_idx);
            }
            const LightBar& left = bars[left_idx];
            const LightBar& right = bars[right_idx];

            const double dx_c = right.center.x - left.center.x;
            const double dy_c = right.center.y - left.center.y;
            const double dist = std::hypot(dx_c, dy_c);
            const double mean_len = 0.5 * (left.length + right.length);
            if (mean_len <= 0.0) {
                continue;
            }
            const double ratio = dist / mean_len;
            const double center_angle_deg = std::abs(std::atan2(dy_c, dx_c)) * 180.0 / kPi;
            const double dot_bars = std::min(1.0, std::abs(left.dx * right.dx + left.dy * right.dy));
            const double bar_angle_diff_deg = std::acos(dot_bars) * 180.0 / kPi;

            if (ratio < 1.2 || ratio > 3.2 || center_angle_deg >= 30.0 || bar_angle_diff_deg >= 20.0) {
                continue;
            }

            const double score = std::abs(ratio - kNominalAspect)
                + 0.05 * center_angle_deg + 0.05 * bar_angle_diff_deg;
            pair_scores.push_back({score, i, j, left_idx, right_idx});
        }
    }

    std::sort(pair_scores.begin(), pair_scores.end(),
        [](const PairScore& a, const PairScore& b) { return a.score < b.score; });

    std::vector<bool> bar_used(bars.size(), false);
    for (const auto& ps : pair_scores) {
        if (bar_used[ps.i] || bar_used[ps.j]) {
            continue;
        }
        bar_used[ps.i] = true;
        bar_used[ps.j] = true;

        const LightBar& left = bars[ps.left_idx];
        const LightBar& right = bars[ps.right_idx];

        ArmorCandidate cand;
        cand.corners_px = {left.top, right.top, right.bottom, left.bottom};
        cand.center_u_px = 0.25 * (cand.corners_px[0].x + cand.corners_px[1].x +
                                   cand.corners_px[2].x + cand.corners_px[3].x);
        cand.center_v_px = 0.25 * (cand.corners_px[0].y + cand.corners_px[1].y +
                                   cand.corners_px[2].y + cand.corners_px[3].y);
        candidates.push_back(cand);
    }

    // Sort stably by (center_u_px, center_v_px) and assign 0-based candidate_id
    std::stable_sort(candidates.begin(), candidates.end(),
        [](const ArmorCandidate& a, const ArmorCandidate& b) {
            if (a.center_u_px != b.center_u_px) {
                return a.center_u_px < b.center_u_px;
            }
            return a.center_v_px < b.center_v_px;
        });

    for (size_t idx = 0; idx < candidates.size(); ++idx) {
        ArmorCandidate& cand = candidates[idx];
        cand.candidate_id = static_cast<int>(idx);

        std::vector<cv::Point2d> img_pts(cand.corners_px.begin(), cand.corners_px.end());
        cv::Mat rvec_mat, tvec_mat;
        const bool ok = cv::solvePnP(
            object_points_, img_pts, camera_matrix_, dist_coeffs_,
            rvec_mat, tvec_mat, false, cv::SOLVEPNP_IPPE);

        if (!ok || rvec_mat.total() != 3 || tvec_mat.total() != 3) {
            cand.pnp_valid = false;
            cand.quality_passed = false;
            cand.reason = "pnp_solve_failed";
            continue;
        }

        cv::Vec3d rvec(rvec_mat.at<double>(0), rvec_mat.at<double>(1), rvec_mat.at<double>(2));
        cv::Vec3d tvec(tvec_mat.at<double>(0), tvec_mat.at<double>(1), tvec_mat.at<double>(2));

        std::vector<cv::Point2d> projected;
        cv::projectPoints(object_points_, rvec_mat, tvec_mat, camera_matrix_, dist_coeffs_, projected);

        double err_sum = 0.0;
        for (size_t k = 0; k < 4; ++k) {
            err_sum += std::hypot(projected[k].x - cand.corners_px[k].x,
                                  projected[k].y - cand.corners_px[k].y);
        }
        const double reproj_err = err_sum * 0.25;

        const bool all_finite =
            std::isfinite(rvec[0]) && std::isfinite(rvec[1]) && std::isfinite(rvec[2]) &&
            std::isfinite(tvec[0]) && std::isfinite(tvec[1]) && std::isfinite(tvec[2]) &&
            std::isfinite(reproj_err);

        if (!all_finite || tvec[2] <= 0.0) {
            cand.pnp_valid = false;
            cand.quality_passed = false;
            cand.reason = !all_finite ? "pnp_non_finite" : "pnp_non_positive_tz";
            continue;
        }

        cand.pnp_valid = true;
        cand.quality_passed = true;
        cand.rvec = rvec;
        cand.tvec = tvec;
        cand.reprojection_error_px = reproj_err;
        cand.distance_raw_m = std::sqrt(tvec[0] * tvec[0] + tvec[1] * tvec[1] + tvec[2] * tvec[2]);
    }

    return candidates;
}

} // namespace outpost
