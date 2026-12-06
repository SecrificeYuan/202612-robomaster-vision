#!/usr/bin/env python3
"""
Automated validation, metric computation, and plotting script for
Outpost 3D Rotation State Estimation and 1D Causal Distance Filtering.
Strictly aligns with local/readme.md and local/plan.md.
"""

import csv
import json
import math
from pathlib import Path
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Configure fonts cleanly for Windows / cross-platform
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

K_MAT = np.array([
    [1781.053454, 0.0, 510.5751561],
    [0.0, 1781.686873, 472.9735763],
    [0.0, 0.0, 1.0],
], dtype=np.float64)

D_VEC = np.array([
    -0.04420740074, -0.1081537096, -0.0006506219039, 0.0002357380215, 0.466737247
], dtype=np.float64)

R_OUTPOST = 0.275
H_MAP = {"minus": -0.102, "middle": 0.0, "plus": 0.102}
VALID_PLATES = {"minus", "middle", "plus", "unknown"}
VALID_STATUSES = {"valid", "initializing", "no_observation", "association_uncertain", "masked"}

OBS_COLS = [
    "frame_id", "time_s", "candidate_id",
    "corner0_u_px", "corner0_v_px", "corner1_u_px", "corner1_v_px",
    "corner2_u_px", "corner2_v_px", "corner3_u_px", "corner3_v_px",
    "center_u_px", "center_v_px", "plate_id", "pnp_valid",
    "tvec_x_m", "tvec_y_m", "tvec_z_m", "reprojection_error_px",
    "used_for_state", "used_for_distance_filter", "distance_raw_m", "distance_filtered_m", "reason",
]

STATE_COLS = [
    "frame_id", "time_s", "state_status", "segment_id", "primary_plate_id",
    "rotation_center_x_m", "rotation_center_y_m", "rotation_center_z_m",
    "axis_x", "axis_y", "axis_z", "theta_rad", "omega_rad_s",
]

FILTER_COLS = ["n", "time_s", "reference_m", "observed_m", "filtered_m"]


def read_csv(path: Path):
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        return reader.fieldnames, list(reader)


def build_basis(a: np.ndarray):
    a = a / np.linalg.norm(a)
    proj = np.array([1.0, 0.0, 0.0]) - a[0] * a
    if np.linalg.norm(proj) < 1e-6:
        proj = np.array([0.0, 0.0, 1.0]) - a[2] * a
    e0 = proj / np.linalg.norm(proj)
    e90 = np.cross(a, e0)
    e90 = e90 / np.linalg.norm(e90)
    return a, e0, e90


def wrap_to_pi(ang: float) -> float:
    return float((ang + math.pi) % (2.0 * math.pi) - math.pi)


def validate_video_outputs(mode_name: str, out_dir: Path, is_masked: bool):
    obs_cols, obs_rows = read_csv(out_dir / "observations.csv")
    state_cols, state_rows = read_csv(out_dir / "states.csv")

    assert obs_cols == OBS_COLS, f"[{mode_name}] observations.csv columns mismatch: {obs_cols}"
    assert state_cols == STATE_COLS, f"[{mode_name}] states.csv columns mismatch: {state_cols}"
    assert len(state_rows) > 0, f"[{mode_name}] states.csv is empty"

    # Check frame_id continuity and non-valid blank rules
    for idx, sr in enumerate(state_rows):
        fid = int(sr["frame_id"])
        assert fid == idx, f"[{mode_name}] frame_id mismatch at row {idx}: {fid}"
        st = sr["state_status"]
        assert st in VALID_STATUSES, f"[{mode_name}] invalid state_status={st} at frame {fid}"
        if is_masked and 1200 <= fid < 1260:
            assert st == "masked", f"[{mode_name}] frame {fid} must be masked, got {st}"
        if st != "valid":
            for col in STATE_COLS[3:]:
                assert sr[col] == "", f"[{mode_name}] non-valid frame {fid} col {col} must be empty, got {sr[col]!r}"
        else:
            for col in STATE_COLS[3:]:
                assert sr[col] != "", f"[{mode_name}] valid frame {fid} col {col} must be non-empty"
            assert sr["primary_plate_id"] in {"minus", "middle", "plus"}

    if is_masked:
        masked_cnt = sum(1 for sr in state_rows if 1200 <= int(sr["frame_id"]) < 1260 and sr["state_status"] == "masked")
        assert masked_cnt == 60, f"[{mode_name}] expected 60 masked frames, got {masked_cnt}"

    # Check observations constraints
    by_frame = {}
    for r in obs_rows:
        fid = int(r["frame_id"])
        if is_masked:
            assert not (1200 <= fid < 1260), f"[{mode_name}] masked frame {fid} written to observations.csv"
        assert r["plate_id"] in VALID_PLATES, f"[{mode_name}] invalid plate_id={r['plate_id']}"
        pnp_valid = int(r["pnp_valid"])
        used_state = int(r["used_for_state"])
        used_filter = int(r["used_for_distance_filter"])
        assert pnp_valid in (0, 1) and used_state in (0, 1) and used_filter in (0, 1)

        if pnp_valid == 0:
            for c in ["tvec_x_m", "tvec_y_m", "tvec_z_m", "reprojection_error_px", "distance_raw_m", "distance_filtered_m"]:
                assert r[c] == "", f"[{mode_name}] pnp_valid=0 frame {fid} col {c} should be empty"
        if used_filter == 0 or r["plate_id"] == "unknown":
            assert r["distance_filtered_m"] == "", f"[{mode_name}] unused/unknown filter frame {fid} must have empty distance_filtered_m"
        else:
            assert r["distance_filtered_m"] != "", f"[{mode_name}] used_for_distance_filter=1 frame {fid} missing distance_filtered_m"

        by_frame.setdefault(fid, []).append(r)

    for fid, rows in by_frame.items():
        cids = [int(r["candidate_id"]) for r in rows]
        assert cids == list(range(len(rows))), f"[{mode_name}] candidate_id not 0..n-1 at frame {fid}: {cids}"
        for p in ("minus", "middle", "plus"):
            s_cnt = sum(1 for r in rows if r["plate_id"] == p and r["used_for_state"] == "1")
            f_cnt = sum(1 for r in rows if r["plate_id"] == p and r["used_for_distance_filter"] == "1")
            assert s_cnt <= 1, f"[{mode_name}] >1 used_for_state for plate {p} at frame {fid}"
            assert f_cnt <= 1, f"[{mode_name}] >1 used_for_distance_filter for plate {p} at frame {fid}"

    return obs_rows, state_rows


def validate_and_plot_filter_test(csv_path: Path, plot_dir: Path):
    cols, rows = read_csv(csv_path)
    assert cols == FILTER_COLS, f"filter_test.csv columns mismatch: {cols}"
    assert len(rows) == 601, f"filter_test.csv expected 601 rows, got {len(rows)}"

    n = np.array([int(r["n"]) for r in rows])
    assert np.array_equal(n, np.arange(601)), "filter_test.csv n must be 0..600"
    t = np.array([float(r["time_s"]) for r in rows])
    ref = np.array([float(r["reference_m"]) for r in rows])
    obs = np.array([float(r["observed_m"]) for r in rows])
    flt = np.array([float(r["filtered_m"]) for r in rows])

    raw_mae_1 = float(np.mean(np.abs(obs[:100] - ref[:100])))
    flt_mae_1 = float(np.mean(np.abs(flt[:100] - ref[:100])))
    raw_mae_2 = float(np.mean(np.abs(obs[300:400] - ref[300:400])))
    flt_mae_2 = float(np.mean(np.abs(flt[300:400] - ref[300:400])))
    raw_err_150 = float(abs(obs[150] - ref[150]))
    flt_err_150 = float(abs(flt[150] - ref[150]))

    step_delay_s = None
    step_n = None
    for k in range(200, 599):
        if np.all(np.abs(flt[k:k + 3] - 3.00) <= 0.05):
            step_n = int(k)
            step_delay_s = float((k - 200) / 100.0)
            break

    assert flt_mae_1 < raw_mae_1, f"MAE1 failed: {flt_mae_1} >= {raw_mae_1}"
    assert flt_mae_2 < raw_mae_2, f"MAE2 failed: {flt_mae_2} >= {raw_mae_2}"
    assert flt_err_150 < raw_err_150, f"Outlier error failed: {flt_err_150} >= {raw_err_150}"
    assert step_delay_s is not None and step_delay_s <= 0.25, f"Step delay failed: {step_delay_s}"

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), gridspec_kw={"width_ratios": [2.2, 1.0, 1.0]})
    ax0, ax1, ax2 = axes
    ax0.plot(t, obs, color="#94a3b8", lw=1.0, alpha=0.8, label="Observed (raw)")
    ax0.plot(t, flt, color="#2563eb", lw=1.8, label="Filtered (Median M=3 + EMA α=0.20)")
    ax0.plot(t, ref, color="#16a34a", ls="--", lw=1.3, label="Reference")
    ax0.set_title("1D Causal Distance Filter Quantitative Test (0-6 s)")
    ax0.set_xlabel("Time (s)")
    ax0.set_ylabel("Distance (m)")
    ax0.grid(True, alpha=0.3)
    ax0.legend(loc="lower right", fontsize=8)

    # Spike zoom n=140..165
    m1 = (n >= 140) & (n <= 165)
    ax1.plot(t[m1], obs[m1], "o-", ms=3, color="#94a3b8", lw=1.0, label="Raw")
    ax1.plot(t[m1], flt[m1], "o-", ms=3, color="#2563eb", lw=1.6, label="Filtered")
    ax1.plot(t[m1], ref[m1], "--", color="#16a34a", lw=1.2, label="Ref")
    ax1.axvline(1.50, color="#ef4444", ls=":", lw=1.0, label=f"n=150 ({flt_err_150:.4f}m)")
    ax1.set_title("Outlier Rejection (n=150)")
    ax1.set_xlabel("Time (s)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8)

    # Step zoom n=190..235
    m2 = (n >= 190) & (n <= 235)
    ax2.plot(t[m2], obs[m2], "o-", ms=3, color="#94a3b8", lw=1.0, label="Raw")
    ax2.plot(t[m2], flt[m2], "o-", ms=3, color="#2563eb", lw=1.6, label="Filtered")
    ax2.plot(t[m2], ref[m2], "--", color="#16a34a", lw=1.2, label="Ref")
    ax2.axhspan(2.95, 3.05, color="#16a34a", alpha=0.12, label="±0.05m band")
    ax2.axvline(t[step_n], color="#f59e0b", ls=":", lw=1.3, label=f"Settled n={step_n} ({step_delay_s:.2f}s)")
    ax2.set_title("Step Response (n=200)")
    ax2.set_xlabel("Time (s)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    out_fig = plot_dir / "filter_test_comparison.png"
    fig.savefig(out_fig, dpi=180)
    plt.close(fig)

    return {
        "mae_0_99_raw": raw_mae_1,
        "mae_0_99_filtered": flt_mae_1,
        "mae_300_399_raw": raw_mae_2,
        "mae_300_399_filtered": flt_mae_2,
        "outlier_150_raw": raw_err_150,
        "outlier_150_filtered": flt_err_150,
        "step_settled_n": step_n,
        "step_delay_s": step_delay_s,
        "plot": str(out_fig).replace("\\", "/"),
    }


def infer_locked_phase_sign(obs_rows, state_rows):
    # Evaluate median 3D residual under sign=+1 vs sign=-1 to verify mapping automatically
    by_fid_obs = {}
    for r in obs_rows:
        if r["used_for_state"] == "1":
            by_fid_obs.setdefault(int(r["frame_id"]), []).append(r)

    errs_by_sign = {}
    for sign in (1, -1):
        res_list = []
        d_map = {
            "minus": sign * 2.0 * math.pi / 3.0,
            "middle": 0.0,
            "plus": -sign * 2.0 * math.pi / 3.0,
        }
        for sr in state_rows:
            if sr["state_status"] != "valid":
                continue
            fid = int(sr["frame_id"])
            C = np.array([
                float(sr["rotation_center_x_m"]),
                float(sr["rotation_center_y_m"]),
                float(sr["rotation_center_z_m"]),
            ])
            a_raw = np.array([float(sr["axis_x"]), float(sr["axis_y"]), float(sr["axis_z"])])
            a, e0, e90 = build_basis(a_raw)
            th = float(sr["theta_rad"])
            for r in by_fid_obs.get(fid, []):
                pid = r["plate_id"]
                p = np.array([float(r["tvec_x_m"]), float(r["tvec_y_m"]), float(r["tvec_z_m"])])
                ang = th + d_map[pid]
                P = C + H_MAP[pid] * a + R_OUTPOST * (e0 * math.cos(ang) + e90 * math.sin(ang))
                res_list.append(float(np.linalg.norm(p - P)))
        errs_by_sign[sign] = res_list

    med_pos = float(np.median(errs_by_sign[1]))
    med_neg = float(np.median(errs_by_sign[-1]))
    best_sign = 1 if med_pos <= med_neg else -1
    return best_sign, errs_by_sign[best_sign]


def analyze_video_and_plot(obs_rows, state_rows, masked_obs_rows, masked_state_rows, plot_dir: Path, video_path: Path):
    total_decoded = len(state_rows)
    valid_rows = [r for r in state_rows if r["state_status"] == "valid"]
    valid_count = len(valid_rows)

    phase_sign, res_list = infer_locked_phase_sign(obs_rows, state_rows)
    d_map = {
        "minus": phase_sign * 2.0 * math.pi / 3.0,
        "middle": 0.0,
        "plus": -phase_sign * 2.0 * math.pi / 3.0,
    }
    res_median = float(np.median(res_list))
    res_obs_count = len(res_list)

    # Index observations by frame_id
    obs_by_fid = {}
    for r in obs_rows:
        obs_by_fid.setdefault(int(r["frame_id"]), []).append(r)

    # Find handover samples: adjacent valid states with dt <= 0.10 s, same segment_id, different primary_plate_id
    handover_candidates = []
    for i in range(1, len(valid_rows)):
        a_r, b_r = valid_rows[i - 1], valid_rows[i]
        dt = float(b_r["time_s"]) - float(a_r["time_s"])
        if a_r["segment_id"] == b_r["segment_id"] and a_r["primary_plate_id"] != b_r["primary_plate_id"] and dt <= 0.10:
            handover_candidates.append((int(a_r["frame_id"]), int(b_r["frame_id"]), dt))

    assert len(handover_candidates) > 0, "No handover pair with dt <= 0.10 s found!"
    # Pick a representative steady-state handover mid-video (e.g., around frame ~2198 if present, else middle one)
    chosen_f1, chosen_f2, chosen_dt = handover_candidates[len(handover_candidates) // 2]
    for f1, f2, dt in handover_candidates:
        if 2000 <= f1 <= 2600:
            chosen_f1, chosen_f2, chosen_dt = f1, f2, dt
            break

    # Collect frames in [chosen_f1, chosen_f2] and surrounding window [chosen_f1 - 75, chosen_f2 + 75]
    win_lo = max(0, chosen_f1 - 75)
    win_hi = min(total_decoded - 1, chosen_f2 + 75)

    plate_colors = {"minus": "#dc2626", "middle": "#2563eb", "plus": "#16a34a"}
    plate_times = {"minus": [], "middle": [], "plus": []}
    plate_phis = {"minus": [], "middle": [], "plus": []}

    state_t, state_theta, state_omega, state_primary = [], [], [], []
    for fid in range(win_lo, win_hi + 1):
        sr = state_rows[fid]
        if sr["state_status"] != "valid":
            continue
        t_val = float(sr["time_s"])
        state_t.append(t_val)
        state_theta.append(float(sr["theta_rad"]))
        state_omega.append(float(sr["omega_rad_s"]))
        state_primary.append(sr["primary_plate_id"])

        C = np.array([
            float(sr["rotation_center_x_m"]),
            float(sr["rotation_center_y_m"]),
            float(sr["rotation_center_z_m"]),
        ])
        a_raw = np.array([float(sr["axis_x"]), float(sr["axis_y"]), float(sr["axis_z"])])
        a, e0, e90 = build_basis(a_raw)

        for r in obs_by_fid.get(fid, []):
            if r["used_for_state"] != "1" or r["plate_id"] not in plate_colors:
                continue
            p = np.array([float(r["tvec_x_m"]), float(r["tvec_y_m"]), float(r["tvec_z_m"])])
            d = p - C
            phi = wrap_to_pi(math.atan2(float(np.dot(d, e90)), float(np.dot(d, e0))))
            plate_times[r["plate_id"]].append(t_val)
            plate_phis[r["plate_id"]].append(phi)

    # Plot shared-time-axis handover curves (3 subplots: radial angles, overall theta, overall omega)
    t_handover = 0.5 * (float(state_rows[chosen_f1]["time_s"]) + float(state_rows[chosen_f2]["time_s"]))
    fig, axes = plt.subplots(3, 1, figsize=(11, 8.2), sharex=True)
    for pid in ("minus", "middle", "plus"):
        if plate_times[pid]:
            axes[0].scatter(plate_times[pid], plate_phis[pid], s=14, color=plate_colors[pid], label=f"plate={pid}")
    axes[0].axvline(t_handover, color="#111827", ls="--", lw=1.2, label=f"Handover f={chosen_f1}->{chosen_f2}")
    axes[0].set_ylabel("Radial angle φ (rad)")
    axes[0].set_ylim(-math.pi - 0.25, math.pi + 0.25)
    axes[0].set_title(f"Plate Handover Analysis (frames {chosen_f1} [{state_rows[chosen_f1]['primary_plate_id']}] -> {chosen_f2} [{state_rows[chosen_f2]['primary_plate_id']}], Δt={chosen_dt:.4f}s)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="upper right", fontsize=9, ncol=2)

    axes[1].plot(state_t, state_theta, ".-", ms=3, color="#1d4ed8", lw=1.2, label="Overall θ(t) [rad]")
    axes[1].axvline(t_handover, color="#111827", ls="--", lw=1.2)
    axes[1].set_ylabel("Overall θ (rad)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper right", fontsize=9)

    axes[2].plot(state_t, state_omega, ".-", ms=3, color="#b45309", lw=1.2, label="Overall ω(t) [rad/s]")
    axes[2].axvline(t_handover, color="#111827", ls="--", lw=1.2)
    axes[2].set_ylabel("ω (rad/s)")
    axes[2].set_xlabel("Video Time (s)")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(loc="upper right", fontsize=9)

    fig.tight_layout()
    handover_fig = plot_dir / "handover_curves.png"
    fig.savefig(handover_fig, dpi=180)
    plt.close(fig)

    # Handover table records (chosen_f1..chosen_f2 + 2 frames before/after for context)
    handover_detail = []
    for fid in range(chosen_f1, chosen_f2 + 1):
        sr = state_rows[fid]
        plates_used = [r["plate_id"] for r in obs_by_fid.get(fid, []) if r["used_for_state"] == "1"]
        handover_detail.append({
            "frame_id": fid,
            "time_s": float(sr["time_s"]),
            "state_status": sr["state_status"],
            "segment_id": sr["segment_id"],
            "primary_plate_id": sr["primary_plate_id"],
            "used_plates": plates_used,
            "theta_rad": float(sr["theta_rad"]) if sr["theta_rad"] else None,
            "omega_rad_s": float(sr["omega_rad_s"]) if sr["omega_rad_s"] else None,
        })

    # Choose a frame in the handover segment to project corners & model center P_i onto original image
    # Prefer a frame near handover that has an observation with low reprojection error (e.g. chosen_f2 or chosen_f1)
    proj_fid = chosen_f2
    for fid in range(chosen_f1 - 5, chosen_f2 + 10):
        if state_rows[fid]["state_status"] == "valid" and len(obs_by_fid.get(fid, [])) >= 2:
            proj_fid = fid
            break

    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, proj_fid)
    ret, frame_img = cap.read()
    cap.release()
    assert ret and frame_img is not None, f"Failed to read frame {proj_fid} from {video_path}"

    sr_p = state_rows[proj_fid]
    C_p = np.array([
        float(sr_p["rotation_center_x_m"]),
        float(sr_p["rotation_center_y_m"]),
        float(sr_p["rotation_center_z_m"]),
    ])
    a_p, e0_p, e90_p = build_basis(np.array([float(sr_p["axis_x"]), float(sr_p["axis_y"]), float(sr_p["axis_z"])]))
    th_p = float(sr_p["theta_rad"])

    vis = frame_img.copy()
    proj_records = []
    for r in obs_by_fid.get(proj_fid, []):
        if r["used_for_state"] != "1" or r["plate_id"] not in H_MAP:
            continue
        pid = r["plate_id"]
        corners = [
            (float(r[f"corner{k}_u_px"]), float(r[f"corner{k}_v_px"]))
            for k in range(4)
        ]
        # Draw detected corners & quad
        pts_int = np.array(corners, dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(vis, [pts_int], True, (0, 255, 255), 2)
        corner_offsets = [(-26, -8), (6, -8), (6, 14), (-26, 14)]
        for k, (cu, cv_) in enumerate(corners):
            cv2.circle(vis, (int(round(cu)), int(round(cv_))), 4, (0, 255, 0), -1)
            ox, oy = corner_offsets[k]
            cv2.putText(vis, f"C{k}", (int(round(cu)) + ox, int(round(cv_)) + oy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)

        # Model center P_i in camera frame -> project with zero rvec/tvec
        ang = th_p + d_map[pid]
        P_i = C_p + H_MAP[pid] * a_p + R_OUTPOST * (e0_p * math.cos(ang) + e90_p * math.sin(ang))
        img_pt, _ = cv2.projectPoints(P_i.reshape(1, 1, 3), np.zeros(3), np.zeros(3), K_MAT, D_VEC)
        pu, pv = float(img_pt[0, 0, 0]), float(img_pt[0, 0, 1])
        cv2.drawMarker(vis, (int(round(pu)), int(round(pv))), (0, 0, 255), cv2.MARKER_CROSS, 16, 2)
        cv2.putText(vis, f"P_{pid}", (int(round(pu)) - 20, int(round(pv)) + 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2, cv2.LINE_AA)
        proj_records.append({"plate_id": pid, "proj_u": pu, "proj_v": pv,
                             "det_center_u": float(r["center_u_px"]), "det_center_v": float(r["center_v_px"])})

    # Also project rotation center C for visual clarity
    c_img_pt, _ = cv2.projectPoints(C_p.reshape(1, 1, 3), np.zeros(3), np.zeros(3), K_MAT, D_VEC)
    cu_c, cv_c = float(c_img_pt[0, 0, 0]), float(c_img_pt[0, 0, 1])
    cv2.drawMarker(vis, (int(round(cu_c)), int(round(cv_c))), (255, 180, 0), cv2.MARKER_DIAMOND, 14, 2)
    cv2.putText(vis, "Center C", (int(round(cu_c)) + 8, int(round(cv_c)) - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 180, 0), 2, cv2.LINE_AA)

    # Save cropped ROI around outpost (with legend banner) so details are crystal clear
    vis_rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    ax.imshow(vis_rgb)
    ax.set_xlim(430, 860)
    ax.set_ylim(860, 560)
    ax.set_title(f"Frame {proj_fid} (t={float(sr_p['time_s']):.4f}s): Detected Corners (green) & Projected Model Center P_i (red +)")
    ax.set_xlabel("u (px)")
    ax.set_ylabel("v (px)")
    fig.tight_layout()
    proj_fig = plot_dir / "handover_projection_frame.png"
    fig.savefig(proj_fig, dpi=180)
    plt.close(fig)

    # Masked vs Normal comparison (frames 1080..1379 + recovery metrics >= 1260)
    pre_mask_valid = [r for r in masked_state_rows if int(r["frame_id"]) < 1200 and r["state_status"] == "valid"]
    pre_mask_seg = pre_mask_valid[-1]["segment_id"] if pre_mask_valid else None
    pre_mask_last_fid = int(pre_mask_valid[-1]["frame_id"]) if pre_mask_valid else None

    first_valid_normal_1260 = next((r for r in state_rows if int(r["frame_id"]) >= 1260 and r["state_status"] == "valid"), None)
    first_valid_masked_1260 = next((r for r in masked_state_rows if int(r["frame_id"]) >= 1260 and r["state_status"] == "valid"), None)

    t_1260 = float(masked_state_rows[1260]["time_s"])
    if first_valid_masked_1260 is not None:
        recovery_fid = int(first_valid_masked_1260["frame_id"])
        recovery_dt = float(first_valid_masked_1260["time_s"]) - t_1260
        recovery_same_seg = (first_valid_masked_1260["segment_id"] == pre_mask_seg)
    else:
        recovery_fid = "未恢复"
        recovery_dt = "未恢复"
        recovery_same_seg = False

    # Export 1080..1379 frame-by-frame comparison CSV
    comp_csv = plot_dir.parent / "masked_comparison_1080_1379.csv"
    with comp_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "frame_id", "time_s",
            "normal_status", "normal_segment_id", "normal_primary_plate", "normal_theta_rad", "normal_omega_rad_s",
            "masked_status", "masked_segment_id", "masked_primary_plate", "masked_theta_rad", "masked_omega_rad_s",
        ])
        for fid in range(1080, 1380):
            nr, mr = state_rows[fid], masked_state_rows[fid]
            w.writerow([
                fid, nr["time_s"],
                nr["state_status"], nr["segment_id"], nr["primary_plate_id"], nr["theta_rad"], nr["omega_rad_s"],
                mr["state_status"], mr["segment_id"], mr["primary_plate_id"], mr["theta_rad"], mr["omega_rad_s"],
            ])

    # Plot masked recovery comparison (frames 1080..1379)
    fids_w = np.arange(1080, 1380)
    ts_w = np.array([float(state_rows[fid]["time_s"]) for fid in fids_w])
    th_n = np.array([float(state_rows[fid]["theta_rad"]) if state_rows[fid]["state_status"] == "valid" else np.nan for fid in fids_w])
    th_m = np.array([float(masked_state_rows[fid]["theta_rad"]) if masked_state_rows[fid]["state_status"] == "valid" else np.nan for fid in fids_w])
    om_n = np.array([float(state_rows[fid]["omega_rad_s"]) if state_rows[fid]["state_status"] == "valid" else np.nan for fid in fids_w])
    om_m = np.array([float(masked_state_rows[fid]["omega_rad_s"]) if masked_state_rows[fid]["state_status"] == "valid" else np.nan for fid in fids_w])

    fig, axes = plt.subplots(2, 1, figsize=(11, 6.2), sharex=True)
    axes[0].axvspan(float(state_rows[1200]["time_s"]), float(state_rows[1259]["time_s"]), color="#fecaca", alpha=0.45, label="Masked [1200, 1260)")
    axes[0].plot(ts_w, th_n, "-", color="#2563eb", lw=2.0, label="Normal θ(t)")
    axes[0].plot(ts_w, th_m, "--", color="#dc2626", lw=1.6, label="Masked θ(t)")
    axes[0].set_ylabel("θ (rad)")
    axes[0].set_title("Normal vs Masked Comparison (Frames 1080-1379)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="upper right", fontsize=9)

    axes[1].axvspan(float(state_rows[1200]["time_s"]), float(state_rows[1259]["time_s"]), color="#fecaca", alpha=0.45, label="Masked [1200, 1260)")
    axes[1].plot(ts_w, om_n, "-", color="#2563eb", lw=2.0, label="Normal ω(t)")
    axes[1].plot(ts_w, om_m, "--", color="#dc2626", lw=1.6, label="Masked ω(t)")
    axes[1].set_ylabel("ω (rad/s)")
    axes[1].set_xlabel("Video Time (s)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="lower right", fontsize=9)

    fig.tight_layout()
    masked_fig = plot_dir / "masked_recovery.png"
    fig.savefig(masked_fig, dpi=180)
    plt.close(fig)

    # Distance filtering curves per physical plate
    plate_dist = {p: {"fids": [], "t": [], "raw": [], "flt": []} for p in ("minus", "middle", "plus")}
    for r in obs_rows:
        if r["used_for_distance_filter"] == "1" and r["plate_id"] in plate_dist:
            p = r["plate_id"]
            plate_dist[p]["fids"].append(int(r["frame_id"]))
            plate_dist[p]["t"].append(float(r["time_s"]))
            plate_dist[p]["raw"].append(float(r["distance_raw_m"]))
            plate_dist[p]["flt"].append(float(r["distance_filtered_m"]))

    # Find largest single-step intra-plate jump (or adjacent frame jump within same plate) for analysis
    max_jump = None
    for p, d in plate_dist.items():
        fids = d["fids"]
        raws = d["raw"]
        flts = d["flt"]
        for i in range(1, len(fids)):
            if fids[i] - fids[i - 1] <= 3:
                jump = abs(raws[i] - raws[i - 1])
                if max_jump is None or jump > max_jump["jump_m"]:
                    max_jump = {
                        "plate_id": p,
                        "frame_prev": fids[i - 1],
                        "frame_curr": fids[i],
                        "raw_prev_m": raws[i - 1],
                        "raw_curr_m": raws[i],
                        "flt_prev_m": flts[i - 1],
                        "flt_curr_m": flts[i],
                        "jump_m": jump,
                    }

    # Plot distance curves for all 3 plates (subfigures or middle plate zoom + full)
    fig, axes = plt.subplots(3, 1, figsize=(12, 8.5), sharex=True, sharey=True)
    for ax, p in zip(axes, ("minus", "middle", "plus")):
        d = plate_dist[p]
        ax.plot(d["t"], d["raw"], ".", ms=2.5, color="#94a3b8", alpha=0.75, label=f"{p} raw")
        ax.plot(d["t"], d["flt"], ".", ms=2.8, color=plate_colors[p], label=f"{p} filtered (M=3, α=0.17)")
        if max_jump and max_jump["plate_id"] == p:
            t_j = float(state_rows[max_jump["frame_curr"]]["time_s"])
            ax.axvline(t_j, color="#111827", ls=":", lw=1.2,
                       label=f"Jump f={max_jump['frame_prev']}->{max_jump['frame_curr']} (Δ={max_jump['jump_m']:.3f}m)")
        ax.set_ylabel("Distance (m)")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8.5)
    axes[0].set_title("Per-Plate Causal Distance Filtering on outpost.avi (Raw vs Filtered)")
    axes[2].set_xlabel("Video Time (s)")
    fig.tight_layout()
    dist_fig = plot_dir / "plate_distance_filtering.png"
    fig.savefig(dist_fig, dpi=180)
    plt.close(fig)

    return {
        "total_decoded_frames": total_decoded,
        "valid_frames": valid_count,
        "valid_ratio": valid_count / total_decoded,
        "locked_phase_sign": phase_sign,
        "model_residual_median_m": res_median,
        "model_residual_obs_count": res_obs_count,
        "handover_pair": {"frame_a": chosen_f1, "frame_b": chosen_f2, "dt_s": chosen_dt, "detail": handover_detail},
        "projection_frame": {"frame_id": proj_fid, "projections": proj_records, "plot": str(proj_fig).replace("\\", "/")},
        "masked_recovery": {
            "pre_mask_last_valid_frame": pre_mask_last_fid,
            "pre_mask_segment_id": pre_mask_seg,
            "normal_first_valid_ge_1260": int(first_valid_normal_1260["frame_id"]) if first_valid_normal_1260 else None,
            "masked_first_valid_ge_1260": recovery_fid,
            "recovery_delay_s": recovery_dt,
            "same_segment_id": recovery_same_seg,
            "comparison_csv": str(comp_csv).replace("\\", "/"),
            "plot": str(masked_fig).replace("\\", "/"),
        },
        "distance_jump_sample": max_jump,
        "handover_plot": str(handover_fig).replace("\\", "/"),
        "distance_plot": str(dist_fig).replace("\\", "/"),
    }


def main():
    root = Path(".")
    plot_dir = root / "outputs" / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    filter_metrics = validate_and_plot_filter_test(root / "outputs" / "filter_test.csv", plot_dir)
    obs_norm, state_norm = validate_video_outputs("normal", root / "outputs" / "normal", is_masked=False)
    obs_mask, state_mask = validate_video_outputs("masked", root / "outputs" / "masked", is_masked=True)

    video_metrics = analyze_video_and_plot(
        obs_norm, state_norm, obs_mask, state_mask, plot_dir, root / "local" / "outpost.avi"
    )

    summary = {
        "schema_validation": "ALL PASSED",
        "filter_test": filter_metrics,
        "video": video_metrics,
    }
    summary_path = root / "outputs" / "verification_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
