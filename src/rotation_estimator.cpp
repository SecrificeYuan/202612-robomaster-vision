#include "rotation_estimator.hpp"

#include <opencv2/core.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

namespace outpost {

namespace {

cv::Vec3d normalize_vec(const cv::Vec3d& v) {
    const double n = cv::norm(v);
    if (n <= 1e-15) {
        return cv::Vec3d(0.0, -1.0, 0.0);
    }
    return v / n;
}

// Canonicalize rotation axis sign per local/readme.md:
// Check a_y, a_x, a_z in order; negate a if the first component with |comp| > 1e-6 is positive.
cv::Vec3d canonicalize_axis(cv::Vec3d a) {
    a = normalize_vec(a);
    const std::array<double, 3> order = {a[1], a[0], a[2]};
    for (double comp : order) {
        if (std::abs(comp) > kAxisSignThreshold) {
            if (comp > 0.0) {
                a = -a;
            }
            break;
        }
    }
    return a;
}

struct Basis {
    cv::Vec3d a;
    cv::Vec3d e0;
    cv::Vec3d e90;
};

Basis build_basis(const cv::Vec3d& axis_in) {
    Basis b;
    b.a = canonicalize_axis(axis_in);

    const cv::Vec3d cam_x(1.0, 0.0, 0.0);
    cv::Vec3d proj = cam_x - cam_x.dot(b.a) * b.a;
    if (cv::norm(proj) < kProjNormThreshold) {
        const cv::Vec3d cam_z(0.0, 0.0, 1.0);
        proj = cam_z - cam_z.dot(b.a) * b.a;
    }
    b.e0 = normalize_vec(proj);
    b.e90 = normalize_vec(b.a.cross(b.e0));
    return b;
}

struct FitObs {
    double time_s = 0.0;
    cv::Vec3d p_m{0.0, 0.0, 0.0};
    PlateId plate_id = PlateId::Unknown;
};

struct ModelParams {
    cv::Vec3d center{0.0, 0.0, 0.0};
    Basis basis;
    double t0_s = 0.0;
    double theta0_rad = 0.0;
    double omega_rad_s = 0.0;
};

double compute_rmse(const std::vector<FitObs>& obs, const ModelParams& m, int phase_sign) {
    if (obs.empty()) {
        return std::numeric_limits<double>::infinity();
    }
    double sq_sum = 0.0;
    for (const auto& o : obs) {
        const double h_i = plate_axial_offset(o.plate_id);
        const double delta_i = plate_phase_delta(o.plate_id, phase_sign);
        const double ang = m.theta0_rad + m.omega_rad_s * (o.time_s - m.t0_s) + delta_i;
        const cv::Vec3d pred = m.center + h_i * m.basis.a +
            kOutpostRadiusM * (m.basis.e0 * std::cos(ang) + m.basis.e90 * std::sin(ang));
        const cv::Vec3d diff = o.p_m - pred;
        sq_sum += diff.dot(diff);
    }
    return std::sqrt(sq_sum / static_cast<double>(obs.size()));
}

// Unweighted Levenberg-Marquardt minimizing sum ||p_k - P_{i_k}(t_k)||^2 (i.e. RMSE).
// Parameterization: [Cx, Cy, Cz, da_e0, da_e90, theta0, omega] (7 DoF).
double fit_model_lm(const std::vector<FitObs>& obs, int phase_sign, ModelParams& m, int max_iters) {
    if (obs.size() < 5) {
        return std::numeric_limits<double>::infinity();
    }

    m.basis = build_basis(m.basis.a);
    double lambda = 1e-3;
    double cur_rmse = compute_rmse(obs, m, phase_sign);
    double cur_cost = 0.5 * cur_rmse * cur_rmse * static_cast<double>(obs.size());

    constexpr double kAxisEps = 1e-6;

    for (int iter = 0; iter < max_iters; ++iter) {
        // Central-difference basis derivatives for the two tangent DoFs of axis a
        const Basis bp0 = build_basis(m.basis.a + kAxisEps * m.basis.e0);
        const Basis bm0 = build_basis(m.basis.a - kAxisEps * m.basis.e0);
        const cv::Vec3d da_d0 = (bp0.a - bm0.a) / (2.0 * kAxisEps);
        const cv::Vec3d de0_d0 = (bp0.e0 - bm0.e0) / (2.0 * kAxisEps);
        const cv::Vec3d de90_d0 = (bp0.e90 - bm0.e90) / (2.0 * kAxisEps);

        const Basis bp1 = build_basis(m.basis.a + kAxisEps * m.basis.e90);
        const Basis bm1 = build_basis(m.basis.a - kAxisEps * m.basis.e90);
        const cv::Vec3d da_d1 = (bp1.a - bm1.a) / (2.0 * kAxisEps);
        const cv::Vec3d de0_d1 = (bp1.e0 - bm1.e0) / (2.0 * kAxisEps);
        const cv::Vec3d de90_d1 = (bp1.e90 - bm1.e90) / (2.0 * kAxisEps);

        cv::Matx<double, 7, 7> H = cv::Matx<double, 7, 7>::zeros();
        cv::Vec<double, 7> g = cv::Vec<double, 7>::zeros();

        for (const auto& o : obs) {
            const double dt = o.time_s - m.t0_s;
            const double h_i = plate_axial_offset(o.plate_id);
            const double delta_i = plate_phase_delta(o.plate_id, phase_sign);
            const double ang = m.theta0_rad + m.omega_rad_s * dt + delta_i;
            const double c = std::cos(ang);
            const double s = std::sin(ang);

            const cv::Vec3d pred = m.center + h_i * m.basis.a +
                kOutpostRadiusM * (m.basis.e0 * c + m.basis.e90 * s);
            const cv::Vec3d r = o.p_m - pred;

            // 3x7 Jacobian J = dr / dp
            const cv::Vec3d j_theta = kOutpostRadiusM * (m.basis.e0 * s - m.basis.e90 * c);
            const cv::Vec3d j_omega = dt * j_theta;
            const cv::Vec3d j_a0 = -(h_i * da_d0 + kOutpostRadiusM * (de0_d0 * c + de90_d0 * s));
            const cv::Vec3d j_a1 = -(h_i * da_d1 + kOutpostRadiusM * (de0_d1 * c + de90_d1 * s));

            // Columns 0..6 for each 3D row
            double J[3][7];
            for (int row = 0; row < 3; ++row) {
                J[row][0] = (row == 0) ? -1.0 : 0.0;
                J[row][1] = (row == 1) ? -1.0 : 0.0;
                J[row][2] = (row == 2) ? -1.0 : 0.0;
                J[row][3] = j_a0[row];
                J[row][4] = j_a1[row];
                J[row][5] = j_theta[row];
                J[row][6] = j_omega[row];
            }

            for (int row = 0; row < 3; ++row) {
                const double rv = r[row];
                for (int p = 0; p < 7; ++p) {
                    const double jp = J[row][p];
                    g[p] += jp * rv;
                    for (int q = p; q < 7; ++q) {
                        H(p, q) += jp * J[row][q];
                    }
                }
            }
        }

        for (int p = 0; p < 7; ++p) {
            for (int q = 0; q < p; ++q) {
                H(p, q) = H(q, p);
            }
        }

        bool accepted = false;
        for (int lm_try = 0; lm_try < 8; ++lm_try) {
            cv::Matx<double, 7, 7> A = H;
            for (int p = 0; p < 7; ++p) {
                A(p, p) += lambda * std::max(H(p, p), 1e-6);
            }

            cv::Vec<double, 7> step;
            cv::Mat A_mat(A), rhs_mat(-g), step_mat;
            if (!cv::solve(A_mat, rhs_mat, step_mat, cv::DECOMP_SVD)) {
                lambda *= 10.0;
                continue;
            }
            for (int p = 0; p < 7; ++p) {
                step[p] = step_mat.at<double>(p, 0);
            }

            ModelParams trial = m;
            trial.center += cv::Vec3d(step[0], step[1], step[2]);
            trial.basis = build_basis(m.basis.a + step[3] * m.basis.e0 + step[4] * m.basis.e90);
            trial.theta0_rad += step[5];
            trial.omega_rad_s += step[6];

            const double trial_rmse = compute_rmse(obs, trial, phase_sign);
            const double trial_cost = 0.5 * trial_rmse * trial_rmse * static_cast<double>(obs.size());

            if (trial_cost < cur_cost) {
                const double rel_imp = (cur_cost - trial_cost) / std::max(cur_cost, 1e-12);
                m = trial;
                cur_rmse = trial_rmse;
                cur_cost = trial_cost;
                lambda = std::max(lambda * 0.3, 1e-9);
                accepted = true;
                if (rel_imp < 1e-10) {
                    return cur_rmse;
                }
                break;
            } else {
                lambda *= 5.0;
                if (lambda > 1e8) {
                    return cur_rmse;
                }
            }
        }

        if (!accepted) {
            break;
        }
    }
    return cur_rmse;
}

double wrap_to_pi(double ang) {
    double r = std::remainder(ang, 2.0 * kPi);
    if (r >= kPi) {
        r -= 2.0 * kPi;
    }
    if (r < -kPi) {
        r += 2.0 * kPi;
    }
    return r;
}

// Compute phase span of a single layer (unwrapped chronologically, max - min).
double layer_phase_span(const std::vector<double>& phis) {
    if (phis.size() < 2) {
        return 0.0;
    }
    double cur = phis[0];
    double min_p = cur;
    double max_p = cur;
    for (size_t i = 1; i < phis.size(); ++i) {
        cur = cur + std::remainder(phis[i] - cur, 2.0 * kPi);
        min_p = std::min(min_p, cur);
        max_p = std::max(max_p, cur);
    }
    return max_p - min_p;
}

// Estimate preliminary (center, axis) from buffered 3D observations.
// Returns false if axial separation is not yet sufficient to distinguish all 3 layers.
bool estimate_preliminary_geometry(const std::vector<cv::Vec3d>& pts,
                                   const std::vector<double>& times,
                                   cv::Vec3d& out_center,
                                   Basis& out_basis) {
    if (pts.size() < 15) {
        return false;
    }

    // Short-step displacements dp lie in the rotation plane (perpendicular to axis a)
    cv::Matx33d cov = cv::Matx33d::zeros();
    int dp_count = 0;
    for (size_t i = 1; i < pts.size(); ++i) {
        const double dt = times[i] - times[i - 1];
        if (dt <= 0.0 || dt >= 0.05) {
            continue;
        }
        const cv::Vec3d d = pts[i] - pts[i - 1];
        const double dn = cv::norm(d);
        if (dn > 0.002 && dn < 0.08) {
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    cov(r, c) += d[r] * d[c];
                }
            }
            ++dp_count;
        }
    }
    if (dp_count < 12) {
        return false;
    }

    cv::Mat cov_mat(cov);
    cv::Mat evals, evecs;
    cv::eigen(cov_mat, evals, evecs);
    // cv::eigen returns eigenvalues descending; smallest eigenvector is row 2
    cv::Vec3d a_est(evecs.at<double>(2, 0), evecs.at<double>(2, 1), evecs.at<double>(2, 2));
    out_basis = build_basis(a_est);

    // Project all points onto axis a and check axial span across 3 layers (-0.102, 0, +0.102 -> 0.204m)
    double z_min = std::numeric_limits<double>::infinity();
    double z_max = -std::numeric_limits<double>::infinity();
    std::vector<double> z_vals(pts.size());
    for (size_t i = 0; i < pts.size(); ++i) {
        const double z = pts[i].dot(out_basis.a);
        z_vals[i] = z;
        z_min = std::min(z_min, z);
        z_max = std::max(z_max, z);
    }
    if (z_max - z_min < 0.16) {
        return false;
    }

    // 1D search for middle-layer axial offset c_a minimizing distance to {c_a - 0.102, c_a, c_a + 0.102}
    double best_ca = 0.5 * (z_min + z_max);
    double best_cost = std::numeric_limits<double>::infinity();
    const double search_lo = z_min + 0.05;
    const double search_hi = z_max - 0.05;
    constexpr int kGrid = 200;
    for (int g = 0; g <= kGrid; ++g) {
        const double ca = search_lo + (search_hi - search_lo) * (static_cast<double>(g) / kGrid);
        double cost = 0.0;
        for (double z : z_vals) {
            const double d0 = std::abs(z - (ca + kAxialOffsetMinusM));
            const double d1 = std::abs(z - (ca + kAxialOffsetMiddleM));
            const double d2 = std::abs(z - (ca + kAxialOffsetPlusM));
            const double dm = std::min({d0, d1, d2});
            cost += dm * dm;
        }
        if (cost < best_cost) {
            best_cost = cost;
            best_ca = ca;
        }
    }

    // Fit 2D circle of known radius R = 0.275 m in (e0, e90) plane
    cv::Vec3d mean_p(0.0, 0.0, 0.0);
    std::vector<cv::Point2d> uv(pts.size());
    for (size_t i = 0; i < pts.size(); ++i) {
        mean_p += pts[i];
        uv[i] = cv::Point2d(pts[i].dot(out_basis.e0), pts[i].dot(out_basis.e90));
    }
    mean_p /= static_cast<double>(pts.size());

    // Initial center sits behind mean_p along camera ray
    const cv::Vec3d ray = normalize_vec(mean_p);
    double cu = mean_p.dot(out_basis.e0) + kOutpostRadiusM * ray.dot(out_basis.e0);
    double cv_coord = mean_p.dot(out_basis.e90) + kOutpostRadiusM * ray.dot(out_basis.e90);

    for (int it = 0; it < 20; ++it) {
        double h00 = 0.0, h01 = 0.0, h11 = 0.0, g0 = 0.0, g1 = 0.0;
        for (const auto& q : uv) {
            const double dx = q.x - cu;
            const double dy = q.y - cv_coord;
            const double dist = std::hypot(dx, dy);
            if (dist < 1e-6) {
                continue;
            }
            const double r = dist - kOutpostRadiusM;
            const double j0 = -dx / dist;
            const double j1 = -dy / dist;
            h00 += j0 * j0;
            h01 += j0 * j1;
            h11 += j1 * j1;
            g0 += j0 * r;
            g1 += j1 * r;
        }
        const double det = h00 * h11 - h01 * h01;
        if (std::abs(det) < 1e-12) {
            break;
        }
        const double d_cu = -(h11 * g0 - h01 * g1) / det;
        const double d_cv = -(-h01 * g0 + h00 * g1) / det;
        cu += d_cu;
        cv_coord += d_cv;
        if (std::hypot(d_cu, d_cv) < 1e-7) {
            break;
        }
    }

    out_center = best_ca * out_basis.a + cu * out_basis.e0 + cv_coord * out_basis.e90;
    return true;
}

PlateId classify_plate_axial(const cv::Vec3d& p, const cv::Vec3d& center, const cv::Vec3d& axis) {
    const double h = (p - center).dot(axis);
    const double d_minus = std::abs(h - kAxialOffsetMinusM);
    const double d_middle = std::abs(h - kAxialOffsetMiddleM);
    const double d_plus = std::abs(h - kAxialOffsetPlusM);
    if (d_minus <= d_middle && d_minus <= d_plus) {
        return PlateId::Minus;
    }
    if (d_middle <= d_plus) {
        return PlateId::Middle;
    }
    return PlateId::Plus;
}

// Fit initial (theta0, omega) via global circular coherence search over omega in [-10, 10] rad/s,
// immune to 2*pi phase-unwrapping slips across handover gaps.
void estimate_initial_theta_omega(const std::vector<FitObs>& obs,
                                  const cv::Vec3d& center,
                                  const Basis& basis,
                                  int phase_sign,
                                  double t0_s,
                                  double& out_theta0,
                                  double& out_omega) {
    std::vector<double> dts;
    std::vector<double> raw_thetas;
    dts.reserve(obs.size());
    raw_thetas.reserve(obs.size());

    for (const auto& o : obs) {
        const cv::Vec3d d = o.p_m - center;
        const double phi = std::atan2(d.dot(basis.e90), d.dot(basis.e0));
        dts.push_back(o.time_s - t0_s);
        raw_thetas.push_back(phi - plate_phase_delta(o.plate_id, phase_sign));
    }

    double best_score = -1.0;
    out_omega = 0.0;
    out_theta0 = 0.0;

    for (int iw = -100; iw <= 100; ++iw) {
        const double w = static_cast<double>(iw) * 0.1;
        double sum_s = 0.0;
        double sum_c = 0.0;
        for (size_t i = 0; i < dts.size(); ++i) {
            const double ang = raw_thetas[i] - w * dts[i];
            sum_s += std::sin(ang);
            sum_c += std::cos(ang);
        }
        const double score = std::hypot(sum_s, sum_c);
        if (score > best_score) {
            best_score = score;
            out_omega = w;
            out_theta0 = std::atan2(sum_s, sum_c);
        }
    }
}

} // namespace

RotationEstimator::RotationEstimator(int filter_median_window, double filter_alpha)
    : plate_filters_{
          DistanceFilter(filter_median_window, filter_alpha),
          DistanceFilter(filter_median_window, filter_alpha),
          DistanceFilter(filter_median_window, filter_alpha)} {}

FrameState RotationEstimator::process_frame(int frame_id, double time_s, bool is_masked,
                                            std::vector<ArmorCandidate>& candidates) {
    FrameState st;
    st.frame_id = frame_id;
    st.time_s = time_s;

    if (is_masked) {
        st.status = StateStatus::Masked;
        return st;
    }

    // Collect indices of quality-passed candidates
    std::vector<size_t> passed_idx;
    for (size_t i = 0; i < candidates.size(); ++i) {
        if (candidates[i].quality_passed) {
            passed_idx.push_back(i);
        }
    }

    if (passed_idx.empty()) {
        st.status = StateStatus::NoObservation;
        return st;
    }

    // Helper lambda to select best candidate per plate (min reprojection_error_px, tie-break smaller candidate_id)
    // and update distance filters + primary_plate_id.
    auto select_per_plate_and_filter = [&](std::array<int, 3>& best_cand_for_plate) -> std::string {
        best_cand_for_plate = {-1, -1, -1};
        for (size_t idx : passed_idx) {
            ArmorCandidate& c = candidates[idx];
            if (c.plate_id == PlateId::Unknown) {
                continue;
            }
            const int pid = static_cast<int>(c.plate_id);
            if (best_cand_for_plate[pid] < 0) {
                best_cand_for_plate[pid] = static_cast<int>(idx);
            } else {
                const auto& prev = candidates[static_cast<size_t>(best_cand_for_plate[pid])];
                if (c.reprojection_error_px < prev.reprojection_error_px) {
                    best_cand_for_plate[pid] = static_cast<int>(idx);
                }
            }
        }

        int primary_idx = -1;
        for (size_t idx : passed_idx) {
            ArmorCandidate& c = candidates[idx];
            if (c.plate_id == PlateId::Unknown) {
                c.used_for_state = false;
                c.used_for_distance_filter = false;
                c.has_distance_filtered = false;
                if (c.reason.empty()) {
                    c.reason = "plate_unknown";
                }
                continue;
            }
            const int pid = static_cast<int>(c.plate_id);
            if (best_cand_for_plate[pid] == static_cast<int>(idx)) {
                c.used_for_state = true;
                c.used_for_distance_filter = true;
                c.distance_filtered_m = plate_filters_[pid].update(c.distance_raw_m);
                c.has_distance_filtered = true;

                if (primary_idx < 0 ||
                    c.reprojection_error_px < candidates[static_cast<size_t>(primary_idx)].reprojection_error_px) {
                    primary_idx = static_cast<int>(idx);
                }
            } else {
                c.used_for_state = false;
                c.used_for_distance_filter = false;
                c.has_distance_filtered = false;
                if (c.reason.empty()) {
                    c.reason = "duplicate_plate_higher_reproj";
                }
            }
        }
        return (primary_idx >= 0) ? to_string(candidates[static_cast<size_t>(primary_idx)].plate_id) : std::string{};
    };

    if (!initialized_) {
        // Buffer current frame's quality-passed candidates (store frame_id in theta_unwrapped_rad? No, keep separate struct or add field)
        // Store all quality-passed candidates chronologically in init_buffer_
        for (size_t idx : passed_idx) {
            ObsRecord rec;
            rec.time_s = time_s;
            rec.p_m = candidates[idx].tvec;
            rec.plate_id = PlateId::Unknown;
            rec.theta_unwrapped_rad = candidates[idx].reprojection_error_px; // temporarily carry reproj_err for buffer dedup
            init_buffer_.push_back(rec);
        }

        std::vector<cv::Vec3d> buf_pts;
        std::vector<double> buf_times;
        buf_pts.reserve(init_buffer_.size());
        buf_times.reserve(init_buffer_.size());
        for (const auto& r : init_buffer_) {
            buf_pts.push_back(r.p_m);
            buf_times.push_back(r.time_s);
        }

        cv::Vec3d prelim_center;
        Basis prelim_basis;
        if (!estimate_preliminary_geometry(buf_pts, buf_times, prelim_center, prelim_basis)) {
            for (size_t idx : passed_idx) {
                candidates[idx].plate_id = PlateId::Unknown;
                candidates[idx].used_for_state = false;
                candidates[idx].used_for_distance_filter = false;
                candidates[idx].reason = "awaiting_three_layers";
            }
            st.status = StateStatus::AssociationUncertain;
            return st;
        }

        // Assign preliminary plate_id to current frame's passed candidates
        for (size_t idx : passed_idx) {
            candidates[idx].plate_id = classify_plate_axial(candidates[idx].tvec, prelim_center, prelim_basis.a);
        }
        std::array<int, 3> best_cand_for_plate{};
        const std::string primary_plate = select_per_plate_and_filter(best_cand_for_plate);

        // Build deduplicated initialization observation set across all buffered frames
        std::vector<FitObs> fit_obs;
        std::array<int, 3> layer_counts = {0, 0, 0};
        std::array<std::vector<double>, 3> layer_phis;

        // Deduplicate per (time_s, plate_id) keeping lowest reproj error
        for (size_t i = 0; i < init_buffer_.size();) {
            const double t_cur = init_buffer_[i].time_s;
            size_t j = i;
            std::array<int, 3> best_buf = {-1, -1, -1};
            while (j < init_buffer_.size() && init_buffer_[j].time_s == t_cur) {
                const PlateId pid_enum = classify_plate_axial(init_buffer_[j].p_m, prelim_center, prelim_basis.a);
                const int pid = static_cast<int>(pid_enum);
                if (best_buf[pid] < 0 ||
                    init_buffer_[j].theta_unwrapped_rad < init_buffer_[static_cast<size_t>(best_buf[pid])].theta_unwrapped_rad) {
                    best_buf[pid] = static_cast<int>(j);
                }
                ++j;
            }
            for (int pid = 0; pid < 3; ++pid) {
                if (best_buf[pid] >= 0) {
                    const auto& rec = init_buffer_[static_cast<size_t>(best_buf[pid])];
                    const PlateId pid_enum = static_cast<PlateId>(pid);
                    fit_obs.push_back({rec.time_s, rec.p_m, pid_enum});
                    ++layer_counts[pid];
                    const cv::Vec3d d = rec.p_m - prelim_center;
                    layer_phis[pid].push_back(std::atan2(d.dot(prelim_basis.e90), d.dot(prelim_basis.e0)));
                }
            }
            i = j;
        }

        const double time_span = fit_obs.empty() ? 0.0 : (fit_obs.back().time_s - fit_obs.front().time_s);
        const int min_count = std::min({layer_counts[0], layer_counts[1], layer_counts[2]});
        const double min_span = std::min({
            layer_phase_span(layer_phis[0]),
            layer_phase_span(layer_phis[1]),
            layer_phase_span(layer_phis[2])
        });

        if (min_count < kInitMinObsPerPlate || min_span < kInitMinPhaseSpanRad || time_span < kInitMinTimeSpanSec) {
            st.status = StateStatus::Initializing;
            return st;
        }

        // Fit both phase mappings (+1 and -1) on the identical observation set
        const double t0_init = fit_obs.front().time_s;
        std::array<ModelParams, 2> models;
        for (int m_idx = 0; m_idx < 2; ++m_idx) {
            const int sign = (m_idx == 0) ? 1 : -1;
            models[m_idx].center = prelim_center;
            models[m_idx].basis = prelim_basis;
            models[m_idx].t0_s = t0_init;
            estimate_initial_theta_omega(
                fit_obs, prelim_center, prelim_basis, sign, t0_init,
                models[m_idx].theta0_rad, models[m_idx].omega_rad_s);

            const double rmse = fit_model_lm(fit_obs, sign, models[m_idx], 50);
            init_mapping_summaries_[m_idx] = MappingFitSummary{
                sign, rmse, fit_obs.size(), std::isfinite(rmse)
            };
        }

        const double rmse_pos = init_mapping_summaries_[0].rmse_m;
        const double rmse_neg = init_mapping_summaries_[1].rmse_m;
        const int winner = (rmse_pos <= rmse_neg) ? 0 : 1;
        const double rmse_min = std::min(rmse_pos, rmse_neg);
        const double rmse_max = std::max(rmse_pos, rmse_neg);

        if (!(rmse_min < rmse_max && rmse_min <= kMappingRmseRatioMax * rmse_max)) {
            st.status = StateStatus::AssociationUncertain;
            return st;
        }

        // Lock mapping and enter Valid state
        initialized_ = true;
        mapping_locked_ = true;
        locked_phase_sign_ = (winner == 0) ? 1 : -1;
        segment_id_ = (segment_id_ < 0) ? 0 : (segment_id_ + 1);

        const ModelParams& best_m = models[winner];
        center_ = best_m.center;
        axis_ = best_m.basis.a;
        e0_ = best_m.basis.e0;
        e90_ = best_m.basis.e90;
        t0_s_ = best_m.t0_s;
        omega_rad_s_ = best_m.omega_rad_s;

        // Normalize so first valid frame's theta is in [-pi, pi)
        const double theta_at_cur = best_m.theta0_rad + omega_rad_s_ * (time_s - t0_s_);
        const double theta_wrapped = wrap_to_pi(theta_at_cur);
        const double shift = theta_wrapped - theta_at_cur;
        theta0_rad_ = best_m.theta0_rad + shift;

        // Re-associate current frame candidates with final fitted model
        segment_history_.clear();
        for (const auto& fo : fit_obs) {
            ObsRecord rec;
            rec.time_s = fo.time_s;
            rec.p_m = fo.p_m;
            rec.plate_id = classify_plate_axial(fo.p_m, center_, axis_);
            const double th_pred = theta0_rad_ + omega_rad_s_ * (fo.time_s - t0_s_);
            const cv::Vec3d d = fo.p_m - center_;
            const double phi = std::atan2(d.dot(e90_), d.dot(e0_));
            const double th_raw = phi - plate_phase_delta(rec.plate_id, locked_phase_sign_);
            rec.theta_unwrapped_rad = th_pred + std::remainder(th_raw - th_pred, 2.0 * kPi);
            segment_history_.push_back(rec);
        }

        // Recompute primary_plate_id for current frame using locked geometry (keeping already-updated filter values)
        int final_primary_idx = -1;
        for (size_t idx : passed_idx) {
            if (candidates[idx].used_for_state) {
                if (final_primary_idx < 0 ||
                    candidates[idx].reprojection_error_px < candidates[static_cast<size_t>(final_primary_idx)].reprojection_error_px) {
                    final_primary_idx = static_cast<int>(idx);
                }
            }
        }

        st.status = StateStatus::Valid;
        st.segment_id = segment_id_;
        st.primary_plate_id = (final_primary_idx >= 0)
            ? to_string(candidates[static_cast<size_t>(final_primary_idx)].plate_id)
            : primary_plate;
        st.rotation_center_m = center_;
        st.axis = axis_;
        st.theta_rad = theta0_rad_ + omega_rad_s_ * (time_s - t0_s_);
        st.omega_rad_s = omega_rad_s_;
        last_valid_time_s_ = time_s;
        last_valid_theta_rad_ = st.theta_rad;
        return st;
    }

    // Online valid tracking mode: associate each passed candidate to nearest axial level
    for (size_t idx : passed_idx) {
        candidates[idx].plate_id = classify_plate_axial(candidates[idx].tvec, center_, axis_);
    }

    std::array<int, 3> best_cand_for_plate{};
    const std::string primary_plate = select_per_plate_and_filter(best_cand_for_plate);

    // Append selected state observations with unwrapped phase
    bool added_state_obs = false;
    for (int pid = 0; pid < 3; ++pid) {
        if (best_cand_for_plate[pid] < 0) {
            continue;
        }
        const auto& c = candidates[static_cast<size_t>(best_cand_for_plate[pid])];
        const double th_pred = theta0_rad_ + omega_rad_s_ * (time_s - t0_s_);
        const cv::Vec3d d = c.tvec - center_;
        const double phi = std::atan2(d.dot(e90_), d.dot(e0_));
        const double th_raw = phi - plate_phase_delta(c.plate_id, locked_phase_sign_);
        const double th_unwrapped = th_pred + std::remainder(th_raw - th_pred, 2.0 * kPi);

        ObsRecord rec;
        rec.time_s = time_s;
        rec.p_m = c.tvec;
        rec.plate_id = c.plate_id;
        rec.theta_unwrapped_rad = th_unwrapped;
        segment_history_.push_back(rec);
        added_state_obs = true;
    }

    if (!added_state_obs) {
        st.status = StateStatus::AssociationUncertain;
        return st;
    }

    // Warm-started unweighted NLLS over current segment history
    std::vector<FitObs> fit_obs;
    fit_obs.reserve(segment_history_.size());
    for (const auto& rec : segment_history_) {
        fit_obs.push_back({rec.time_s, rec.p_m, rec.plate_id});
    }

    ModelParams m;
    m.center = center_;
    m.basis = build_basis(axis_);
    m.t0_s = t0_s_;
    m.theta0_rad = theta0_rad_;
    m.omega_rad_s = omega_rad_s_;

    fit_model_lm(fit_obs, locked_phase_sign_, m, 10);

    center_ = m.center;
    axis_ = m.basis.a;
    e0_ = m.basis.e0;
    e90_ = m.basis.e90;
    theta0_rad_ = m.theta0_rad;
    omega_rad_s_ = m.omega_rad_s;

    st.status = StateStatus::Valid;
    st.segment_id = segment_id_;
    st.primary_plate_id = primary_plate;
    st.rotation_center_m = center_;
    st.axis = axis_;
    st.theta_rad = theta0_rad_ + omega_rad_s_ * (time_s - t0_s_);
    st.omega_rad_s = omega_rad_s_;
    last_valid_time_s_ = time_s;
    last_valid_theta_rad_ = st.theta_rad;
    return st;
}

} // namespace outpost
