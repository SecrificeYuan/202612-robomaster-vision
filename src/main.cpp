#include "constants.hpp"
#include "detector_pnp.hpp"
#include "distance_filter.hpp"
#include "rotation_estimator.hpp"

#include <opencv2/videoio.hpp>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

std::string fmt(double val, int precision = 8) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(precision) << val;
    return oss.str();
}

int run_filter_test(const fs::path& output_csv) {
    fs::create_directories(output_csv.parent_path());
    std::ofstream ofs(output_csv, std::ios::out | std::ios::trunc);
    if (!ofs.is_open()) {
        std::cerr << "Failed to open filter_test output: " << output_csv << "\n";
        return 1;
    }

    ofs << "n,time_s,reference_m,observed_m,filtered_m\n";

    // Filter configuration for 100 Hz quantitative test (same causal median + EMA algorithm as video)
    constexpr int kTestMedianWindow = 3;
    constexpr double kTestEmaAlpha = 0.20;
    outpost::DistanceFilter filter(kTestMedianWindow, kTestEmaAlpha);

    for (int n = 0; n <= 600; ++n) {
        const double time_s = static_cast<double>(n) / 100.0;
        const double reference_m = (n < 200) ? 2.50 : 3.00;
        double observed_m = reference_m
            + 0.02 * std::sin(6.0 * outpost::kPi * time_s)
            + 0.01 * std::sin(34.0 * outpost::kPi * time_s);
        if (n == 150) {
            observed_m += 0.40;
        }
        const double filtered_m = filter.update(observed_m);

        ofs << n << ","
            << fmt(time_s, 4) << ","
            << fmt(reference_m, 4) << ","
            << fmt(observed_m, 8) << ","
            << fmt(filtered_m, 8) << "\n";
    }
    ofs.flush();
    std::cout << "[filter_test] Wrote 601 samples to " << output_csv.string()
              << " (median_window=" << kTestMedianWindow
              << ", alpha=" << kTestEmaAlpha << ")\n";
    return 0;
}

int run_video_mode(const std::string& video_path, const fs::path& out_dir, bool masked_mode) {
    fs::create_directories(out_dir);
    cv::VideoCapture cap(video_path);
    if (!cap.isOpened()) {
        std::cerr << "Failed to open video: " << video_path << "\n";
        return 1;
    }

    const double raw_fps = cap.get(cv::CAP_PROP_FPS);
    const bool fps_valid = std::isfinite(raw_fps) && raw_fps > 1.0 && raw_fps < 1000.0;
    const double fps = fps_valid ? raw_fps : outpost::kReferenceFps;
    const double reported_count = cap.get(cv::CAP_PROP_FRAME_COUNT);

    std::cout << "[" << (masked_mode ? "masked" : "normal") << "] Video: " << video_path
              << ", raw_fps=" << fmt(raw_fps, 6)
              << ", used_fps=" << fmt(fps, 6)
              << (fps_valid ? " (stream)" : " (fallback reference)")
              << ", container_frame_count=" << static_cast<long long>(std::llround(reported_count))
              << " (reference=" << outpost::kReferenceFrameCount << ")\n";

    std::ofstream obs_ofs(out_dir / "observations.csv", std::ios::out | std::ios::trunc);
    std::ofstream state_ofs(out_dir / "states.csv", std::ios::out | std::ios::trunc);
    if (!obs_ofs.is_open() || !state_ofs.is_open()) {
        std::cerr << "Failed to open output CSV files in " << out_dir << "\n";
        return 1;
    }

    obs_ofs << "frame_id,time_s,candidate_id,"
            << "corner0_u_px,corner0_v_px,corner1_u_px,corner1_v_px,"
            << "corner2_u_px,corner2_v_px,corner3_u_px,corner3_v_px,"
            << "center_u_px,center_v_px,plate_id,pnp_valid,"
            << "tvec_x_m,tvec_y_m,tvec_z_m,reprojection_error_px,"
            << "used_for_state,used_for_distance_filter,distance_raw_m,distance_filtered_m,reason\n";

    state_ofs << "frame_id,time_s,state_status,segment_id,primary_plate_id,"
              << "rotation_center_x_m,rotation_center_y_m,rotation_center_z_m,"
              << "axis_x,axis_y,axis_z,theta_rad,omega_rad_s\n";

    outpost::DetectorPnP detector;
    // Video (~120 FPS) filter parameters: same algorithm, alpha scaled to ~120 Hz time constant
    constexpr int kVideoMedianWindow = 3;
    constexpr double kVideoEmaAlpha = 0.17;
    outpost::RotationEstimator estimator(kVideoMedianWindow, kVideoEmaAlpha);

    cv::Mat frame;
    int frame_id = 0;
    int valid_frames = 0;
    int masked_frames = 0;
    bool printed_mapping_summary = false;

    while (cap.read(frame)) {
        if (frame.empty()) {
            break;
        }
        const double time_s = static_cast<double>(frame_id) / fps;
        const bool is_masked = masked_mode &&
            (frame_id >= outpost::kMaskedFrameStart && frame_id < outpost::kMaskedFrameEnd);

        std::vector<outpost::ArmorCandidate> candidates;
        if (!is_masked) {
            candidates = detector.detect_and_solve(frame);
        } else {
            ++masked_frames;
        }

        const outpost::FrameState state = estimator.process_frame(frame_id, time_s, is_masked, candidates);

        if (!printed_mapping_summary && estimator.mapping_locked()) {
            printed_mapping_summary = true;
            const auto& summaries = estimator.init_mapping_summaries();
            std::cout << "[" << (masked_mode ? "masked" : "normal") << "] Phase mapping locked at frame "
                      << frame_id << " (t=" << fmt(time_s, 4) << "s), sign=" << estimator.locked_phase_sign() << "\n";
            for (const auto& s : summaries) {
                std::cout << "  mapping (sign=" << (s.phase_sign > 0 ? "+1" : "-1")
                          << "): RMSE=" << fmt(s.rmse_m, 6) << " m, N=" << s.num_observations << "\n";
            }
        }

        // Write observations immediately (strict online streaming, masked frames write 0 rows)
        if (!is_masked) {
            for (const auto& c : candidates) {
                obs_ofs << frame_id << ","
                        << fmt(time_s, 8) << ","
                        << c.candidate_id << ","
                        << fmt(c.corners_px[0].x, 4) << "," << fmt(c.corners_px[0].y, 4) << ","
                        << fmt(c.corners_px[1].x, 4) << "," << fmt(c.corners_px[1].y, 4) << ","
                        << fmt(c.corners_px[2].x, 4) << "," << fmt(c.corners_px[2].y, 4) << ","
                        << fmt(c.corners_px[3].x, 4) << "," << fmt(c.corners_px[3].y, 4) << ","
                        << fmt(c.center_u_px, 4) << "," << fmt(c.center_v_px, 4) << ","
                        << outpost::to_string(c.plate_id) << ","
                        << (c.pnp_valid ? 1 : 0) << ",";
                if (c.pnp_valid) {
                    obs_ofs << fmt(c.tvec[0], 6) << "," << fmt(c.tvec[1], 6) << "," << fmt(c.tvec[2], 6) << ","
                            << fmt(c.reprojection_error_px, 6) << ",";
                } else {
                    obs_ofs << ",,,,";
                }
                obs_ofs << (c.used_for_state ? 1 : 0) << ","
                        << (c.used_for_distance_filter ? 1 : 0) << ",";
                if (c.pnp_valid) {
                    obs_ofs << fmt(c.distance_raw_m, 6) << ",";
                } else {
                    obs_ofs << ",";
                }
                if (c.has_distance_filtered) {
                    obs_ofs << fmt(c.distance_filtered_m, 6) << ",";
                } else {
                    obs_ofs << ",";
                }
                obs_ofs << c.reason << "\n";
            }
        }

        // Write state row immediately
        state_ofs << frame_id << ","
                  << fmt(time_s, 8) << ","
                  << outpost::to_string(state.status) << ",";
        if (state.status == outpost::StateStatus::Valid) {
            ++valid_frames;
            state_ofs << state.segment_id << ","
                      << state.primary_plate_id << ","
                      << fmt(state.rotation_center_m[0], 6) << ","
                      << fmt(state.rotation_center_m[1], 6) << ","
                      << fmt(state.rotation_center_m[2], 6) << ","
                      << fmt(state.axis[0], 8) << ","
                      << fmt(state.axis[1], 8) << ","
                      << fmt(state.axis[2], 8) << ","
                      << fmt(state.theta_rad, 8) << ","
                      << fmt(state.omega_rad_s, 8) << "\n";
        } else {
            state_ofs << ",,,,,,,,,\n";
        }

        ++frame_id;
    }

    obs_ofs.flush();
    state_ofs.flush();

    std::cout << "[" << (masked_mode ? "masked" : "normal") << "] Decoded frames=" << frame_id
              << ", valid_frames=" << valid_frames
              << " (" << fmt(frame_id > 0 ? 100.0 * valid_frames / frame_id : 0.0, 2) << "%)"
              << ", masked_frames=" << masked_frames << "\n";
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    std::string mode = "all";
    std::string video_path = "local/outpost.avi";
    std::string output_root = "outputs";

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--mode" && i + 1 < argc) {
            mode = argv[++i];
        } else if (arg == "--video" && i + 1 < argc) {
            video_path = argv[++i];
        } else if (arg == "--output" && i + 1 < argc) {
            output_root = argv[++i];
        } else {
            std::cerr << "Unknown or incomplete argument: " << arg << "\n";
            return 1;
        }
    }

    const fs::path root(output_root);
    int rc = 0;
    if (mode == "filter_test" || mode == "all") {
        rc |= run_filter_test(root / "filter_test.csv");
    }
    if (mode == "normal" || mode == "all") {
        rc |= run_video_mode(video_path, root / "normal", false);
    }
    if (mode == "masked" || mode == "all") {
        rc |= run_video_mode(video_path, root / "masked", true);
    }
    if (mode != "filter_test" && mode != "normal" && mode != "masked" && mode != "all") {
        std::cerr << "Invalid --mode: " << mode << " (expected normal | masked | filter_test | all)\n";
        return 1;
    }
    return rc;
}
