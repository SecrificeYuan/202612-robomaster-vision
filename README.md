# 前哨站整体旋转状态估计与因果距离滤波

## 1. 工程结构与依赖

```text
.
├── CMakeLists.txt                       # C++17 + OpenCV 构建脚本（目标：outpost_tracker）
├── include/
│   ├── constants.hpp                    # 相机内参/畸变、几何常量、状态与板号枚举
│   ├── detector_pnp.hpp                 # 单帧装甲板检测与 IPPE PnP 解算接口
│   ├── rotation_estimator.hpp           # 在线三维旋转状态估计与跨板关联接口
│   └── distance_filter.hpp              # 1D 因果中值 + 一阶 EMA 滤波器
├── src/
│   ├── main.cpp                         # CLI 入口（normal / masked / filter_test / all）与流式 CSV 写出
│   ├── detector_pnp.cpp                 # 灯条提取、1 对 1 几何配对、solvePnP(IPPE)
│   └── rotation_estimator.cpp           # 短步轴向初估、双映射判决、无权重 LM 在线更新
├── scripts/
│   └── verify_and_plot.py               # CSV 规范校验、定量统计、对照表导出与全套出图
└── outputs/
    ├── filter_test.csv                  # 601 点滤波器定量测试输出
    ├── normal/                          # 正常运行输出（observations.csv, states.csv）
    ├── masked/                          # 屏蔽运行输出（1200 <= frame_id < 1260）
    ├── masked_comparison_1080_1379.csv  # normal 与 masked 第 1080–1379 帧逐帧状态对照
    ├── verification_summary.json        # 自动化校验与全部统计指标汇总
    └── plots/                           # 全部验证图表与投影示例帧
```

### 运行环境与依赖
- **C++ 构建**：CMake >= 3.16（实测 `3.31.6-msvc6`）、支持 C++17 的编译器（实测 MSVC `19.44.35229.0`）、OpenCV 4.x（实测 `4.10.0`：`core`, `imgproc`, `imgcodecs`, `videoio`, `calib3d`）。
- **Python 校验与出图**：Python 3.13、`numpy`、`opencv-python`、`matplotlib`。

---

## 2. 构建与运行命令

### 2.1 编译 C++ 工程
```powershell
cmake -B build -DOpenCV_DIR="C:/Users/Owner/.local/opencv-4.10.0/opencv/build"
cmake --build build --config Release
```
（注：`CMakeLists.txt` 会自动探测上述默认 OpenCV 路径并将运行时 DLL 拷贝至 `build/Release/`。）

### 2.2 运行三种模式
```powershell
# 一键运行 filter_test、normal、masked 全部三种模式
.\build\Release\outpost_tracker.exe --mode all

# 也可单独运行：
.\build\Release\outpost_tracker.exe --mode filter_test
.\build\Release\outpost_tracker.exe --mode normal --video local/outpost.avi
.\build\Release\outpost_tracker.exe --mode masked --video local/outpost.avi
```

### 2.3 运行 Python 校验与图表生成
```powershell
python scripts/verify_and_plot.py
```

---

## 3. 核心算法与参数说明

### 3.1 视频读取与有效帧率
- 读取 `local/outpost.avi`（`1280 × 1024`），视频流返回有效帧率 `fps = 119.997728`（与参考帧率 `119.997728` 一致，未触发回退分支），总解码帧数为 `4210` 帧（与参考帧数 `4210` 一致）。
- 严格在线逐帧处理：第 `k` 帧仅使用 `0..k` 帧的观测，处理完毕即流式写出至 CSV，不回填历史结果。

### 3.2 单帧检测、PnP 与质量筛选规则
- **灯条提取**：取 `R` 通道阈值分割 `R > 115`（避免亮白过曝核心被 `R - B` 裁剪导致长度跳变），筛选轮廓点数 `>= 5`、轮廓面积 `>= 20`、轮廓内 `R > 115` 像素平均色差 `mean(R - B) > 40`，由 `cv::minAreaRect` 提取主轴方向，保留长度 `>= 15 px`、长宽比 `>= 1.5`、相对竖直方向倾角 `<= 35°` 的灯条。
- **一对一几何配对**：对两两灯条按物理长宽比 `w / h = 0.135 / 0.056 ≈ 2.41` 进行几何配对（允许透视缩短 `dist / mean_len ∈ [1.2, 3.2]`、连线倾角 `< 30°`、两灯条夹角 `< 20°`），按 `|ratio - 2.41| + 0.05 * center_angle_deg + 0.05 * bar_angle_diff_deg` 从小到大贪心分配，确保每根灯条最多参与一块装甲板（消除跨板错配）。
- **候选排序与 PnP**：角点按 `(左上, 右上, 右下, 左下)` 对应 3D 模型点，使用 `std::stable_sort` 按 `(center_u_px, center_v_px)` 升序编号 `candidate_id = 0, 1, ...`；调用 `cv::solvePnP(..., cv::SOLVEPNP_IPPE)` 与 `cv::projectPoints` 计算四角点平均欧氏重投影误差。
- **质量筛选规则及阈值**：严格执行 `local/readme.md` 基础有效性检查——仅要求 `solvePnP` 成功、`rvec`/`tvec`/重投影误差均为有限数（`std::isfinite`）且 `tvec_z_m > 0`。**未引入**左右灯条长度比、斜距范围或重投影上限等额外门控；`normal` 与 `masked` 模式规则完全一致。

### 3.3 板号关联、相位映射与状态估计
- **板号关联依据**：利用当前估计的旋转中心 `C` 与单位旋转轴 `a`，计算候选三维位置沿轴向投影 `h = (p - C) · a`，按距 `{-0.102, 0.0, +0.102} m` 最近分别归类为 `minus`、`middle`、`plus`；在三层尚未可分时记为 `unknown`。同帧同板存在多个通过检查的候选时，取 `reprojection_error_px` 最小者（并列取较小 `candidate_id`）置 `used_for_state=1` 与 `used_for_distance_filter=1`。
- **轴向正负与基向量约定**：`a` 按 `a_y, a_x, a_z` 顺序查找首个绝对值 `> 1e-6` 的分量，若为正则整体取反；将 `(1, 0, 0)`（若投影模长 `< 1e-6` 则用 `(0, 0, 1)`）投影到垂直于 `a` 的平面并归一化得 `e0`，`e90 = a × e0`。
- **初始化方法与双相位映射结果**：
  1. 收集相邻短步位移向量 `dp = p_k - p_{k-1}`（`0 < dt < 0.05 s`, `0.002 < ||dp|| < 0.08 m`），由于旋转位移均位于垂直于 `a` 的平面内，取 `dp` 协方差矩阵最小特征向量作为轴向初值 `a_prelim`，进而通过 1D 三层聚类定中心轴向坐标 `c_a`、2D 已知半径 `R = 0.275 m` 圆拟合定平面中心初值 `(c_u, c_v)`。
  2. 当三层各有 `>= 10` 个去重观测、每层已展开相位跨度 `>= 90°`（`π/2`）、时间跨度 `>= 0.5 s` 时，对**完全相同的初始化观测集**分别以两种相位偏移符号进行全局圆相干角速度初搜（`ω ∈ [-10, 10] rad/s`，规避跨间隙 `2π` 滑移）+ **无权重 Levenberg-Marquardt** 7 自由度非线性最小二乘直接最小化位置 `RMSE`：
     - **映射 A（`phase_sign = +1`**：`minus: +2π/3`, `middle: 0`, `plus: -2π/3`）：`RMSE = 0.092534 m`，观测数 `N = 156`
     - **映射 B（`phase_sign = -1`**：`minus: -2π/3`, `middle: 0`, `plus: +2π/3`）：`RMSE = 0.102871 m`，观测数 `N = 156`
     - 在第 `183` 帧（`t = 1.5250 s`）满足 `0.092534 < 0.102871` 且 `0.092534 <= 0.9 * 0.102871`（比值 `0.8995 <= 0.90`），锁定 `phase_sign = +1`，置 `segment_id = 0`，首个 `valid` 帧角度归入 `[-π, π)`。
- **在线更新窗口与角速度计算**：以当前估计段起始时刻 `t0` 至当前帧的全段因果有效观测为拟合窗口，以上一帧 `(C, a, theta0, omega)` 为热启动初值，对新观测按 `theta_pred = theta0 + omega * (t - t0)` 加减 `2π` 连续展开并加入历史集合，执行无权重 LM 拟合更新 `(C, a, theta0, omega)`，输出 `theta_rad = theta0 + omega * (t - t0)` 与 `omega_rad_s = omega`。

### 3.4 因果距离滤波器与参数配置
- **算法结构**：两级严格因果 1D 滤波器（先对最近 `M` 个样本做因果滑动中值以剔除单点毛刺，再做一阶因果指数平滑 `y_0 = m_0, y_n = alpha * m_n + (1 - alpha) * y_{n-1}`）。视频中为 `minus`、`middle`、`plus` 分别维护独立实例，不做超时重置，缺测时输出空值并在恢复观测后沿用原状态。
- **参数配置**：
  - 定量测试（`100 Hz`）：`median_window = 3`，`alpha = 0.20`
  - 视频模式（`~120 FPS`）：`median_window = 3`，`alpha = 0.17`（按采样率换算保持一致时间常数 `α_120 ≈ 1 - (1 - 0.20)^(100/120)`）

---

## 4. 验证结果与图表解读

### 4.1 距离滤波定量测试（`outputs/filter_test.csv`）

| 指标 | 原始序列 | 滤波序列 (`M=3, α=0.20`) | 达标要求 |
| --- | ---: | ---: | --- |
| 稳定段 `n = 0..99` MAE (m) | `0.013498` | `0.009801` | 低于原始 (`< 0.013498`)，通过 |
| 稳定段 `n = 300..399` MAE (m) | `0.013498` | `0.009723` | 低于原始 (`< 0.013498`)，通过 |
| 异常点 `n = 150` 绝对误差 (m) | `0.400000` | `0.013367` | 低于原始 (`< 0.400000`)，通过 |
| 阶跃响应延迟 (`n >= 200` 连续 3 点 `<= 0.05 m`) | — | `0.10 s` (`n = 210`) | `<= 0.25 s`，通过 |

![定量滤波对比图](outputs/plots/filter_test_comparison.png)

**算法参数对三项指标的影响**：
- **滑动中值窗口 `M`**：`M = 3` 仅引入 1 个采样的中值延迟即可完整滤除单点脉冲毛刺（`n = 150` 绝对误差从 `0.400 m` 降至 `0.0134 m`）；若继续增大 `M`（如 `M = 5`），虽然抗连续毛刺能力更强，但阶跃跳变时的中值平台延迟会增加至 `(M-1)/2 = 2` 个采样点，略微增大阶跃响应延迟。
- **EMA 平滑系数 `alpha`**：`alpha` 越小，低通截止频率越低，对 `3 Hz / 17 Hz` 正弦扰动衰减越强，稳定段 MAE 越低（例如从 `0.25` 降至 `0.15` 可使 MAE 从 `0.0107 m` 降至 `0.0084 m`）；但同时阶跃响应指数收敛时间常数 `τ ≈ Δt / alpha` 增大，导致阶跃延迟变长（`α=0.20` 时延迟为 `0.10 s`，在稳态精度与快速响应间取得良好平衡）。

### 4.2 视频状态估计：覆盖率、模型残差与换板样例

- **全视频覆盖统计（normal）**：解码总帧数 `4210`，有效状态帧数 `3354`，有效帧比例 `79.67%`（未初始化阶段 `association_uncertain = 69`、`initializing = 86`，无有效观测帧 `no_observation = 701`；在有检测观测的 `3509` 帧中有效率达 `95.58%`）。
- **三维模型拟合残差**：参与统计的 `valid` 帧数 `3354`，`used_for_state = 1` 观测总数 `3354`，PnP 位置与模型预测中心 `P_i` 欧氏距离中位数为 **`0.058334 m`**（误差主要源于单目小装甲板 `0.056 m` 高度在 `~3 m` 距离下 1 px 像素量化的约 `0.06–0.08 m` 深度不确定性；其横向与竖向中位误差仅约 `0.01 m`）。
- **收敛终值参考（第 4209 帧）**：`C = (0.206805, 0.395769, 3.101312) m`，`a = (-0.006941, -0.999881, -0.013811)`，`ω = -2.533087 rad/s`。

#### 换板交接样例（`frame 2198 -> 2199`，`Δt = 0.0083 s <= 0.10 s`，同 `segment_id = 0`）

| `frame_id` | `time_s` | `state_status` | `segment_id` | `primary_plate_id` | 参与状态估计板号 | `theta_rad` (rad) | `omega_rad_s` (rad/s) |
| ---: | ---: | --- | ---: | --- | --- | ---: | ---: |
| `2198` | `18.317013` | `valid` | `0` | `minus` | `minus` | `-44.624016` | `-2.535348` |
| `2199` | `18.325347` | `valid` | `0` | `middle` | `middle` | `-44.643660` | `-2.535258` |

![换板共享时间轴双曲线图](outputs/plots/handover_curves.png)
![换板示例帧角点与模型中心投影图](outputs/plots/handover_projection_frame.png)

**换板连续性与投影解读**：
- 从 `handover_curves.png` 可见，第 `2198 -> 2199` 帧（`Δt = 0.0083 s`）发生主板号切换时，整体旋转角 `theta_rad` 从 `-44.6240 rad` 连续过渡至 `-44.6437 rad`（增量 `-0.0196 rad`，与 `ω·Δt = -0.0211 rad` 一致），**没有出现约 `2π/3` 的额外跳变**；`omega_rad_s` 保持在 `-2.535 rad/s` 左右，角速度负号与 `theta_rad` 随时间单调递减完全一致。
- 同时需要客观指出：按 `readme.md` 第 58 行定义的轴向投影 `(p - C) · a` 判定板号时，`frame 2198` 因刚进入视野的大斜角重投影误差使单目 IPPE 深度偏深（`z ≈ 3.45 m`）拉大 `tvec_y` 投影，导致该 1 帧被归为 `minus` 而第 `2199` 帧恢复为 `middle`；而该时间窗内真正的物理装甲板切换发生在 `plus`（约 `t = 18.18 s`）退出至 `middle`（`t = 18.32 s`）进入之间（其间约 15–18 帧物理上因装甲板外壳遮挡仅可见单侧灯条，且整体 `theta_rad` 同样通过恒角速度模型平滑接续，无 `2π/3` 跳变）。
- 在 `handover_projection_frame.png`（第 `2199` 帧）中，检测到的四个图像角点（绿点与黄色线框）与模型预测中心 `P_middle` 的图像投影点（红色 `+`）严格落在 `middle` 装甲板几何中心，蓝色菱形标出了旋转中心 `C` 的投影位置。

### 4.3 屏蔽对比与恢复表现（`normal` vs `masked`）

- **屏蔽完整性检查**：在 `masked` 运行下，`1200 <= frame_id < 1260` 全部 `60` 帧均严格标记为 `state_status = masked` 且数值列留空，`masked/observations.csv` 无这些帧的任何记录，程序正常执行完毕。
- **恢复表现**：
  - 屏蔽前最后有效帧：`frame 1192`（`segment_id = 0`）；
  - 未屏蔽基准运行在 `frame_id >= 1260` 后的首个有效帧：`frame 1260`（说明原视频在该时刻具备可用观测）；
  - 屏蔽运行在 `frame_id >= 1260` 后的首个有效帧：**`frame 1260`**（距 `1260` 帧耗时 **`0.0000 s`**，即时恢复），恢复时的 `segment_id = 0`，**与屏蔽前相同**（沿用原估计段，仅因少了 `[1200, 1260)` 区间观测，`omega_rad_s` 为 `-2.542788 rad/s`，与基准 `-2.539535 rad/s` 相差仅 `0.0033 rad/s`）。
- 第 `1080..1379` 帧逐帧状态对照表已导出至 [outputs/masked_comparison_1080_1379.csv](outputs/masked_comparison_1080_1379.csv)。

![正常与屏蔽对比恢复图](outputs/plots/masked_recovery.png)

### 4.4 视频距离滤波曲线与跳变分析

![各板视频距离滤波对比图](outputs/plots/plate_distance_filtering.png)

**典型距离跳变分析（`middle` 板，第 `2279 -> 2280` 帧）**：
- 在 `middle` 板连续可见退出阶段，第 `2278` 帧 `distance_raw_m = 3.0440 m`（`reprojection_error_px = 1.478 px`）、第 `2279` 帧 `2.8984 m`（`1.290 px`），到第 `2280` 帧突增至 `3.2604 m`（`2.542 px`），单帧跳变达 `+0.3620 m`。
- **原因判断**：属于**解算异常（大斜角边缘灯条截断导致的单目 PnP 深度跳变）**，既非换板（两帧均为 `middle` 板，`center_u_px` 仅从 `513.2` 移至 `511.2 px`），亦非真实旋转位移（`8.3 ms` 内物理径向移动仅约 `0.006 m`）。
- **滤波效果**：经因果中值（`M = 3`）+ 一阶 EMA（`α = 0.17`）后，第 `2279 -> 2280` 帧的滤波输出分别为 `2.9607 m -> 2.9748 m`（仅平滑变化 `+0.0142 m`），有效抑制了单目斜视角深度异常跳变。

---

## 5. AI 工具与公开代码使用说明

- **AI 工具使用**：本项目全部源代码（C++17 核心实现、CMake 构建配置、Python 验证绘图脚本）及本说明文档均在 AI 编程助手协作下完成设计、实现、实机编译与全项验证。
- **第三方库与公开代码**：仅使用标准 OpenCV 4.10.0（`cv::solvePnP`、`cv::SOLVEPNP_IPPE`、`cv::projectPoints`、`cv::minAreaRect`、`cv::findContours`、`cv::eigen`、`cv::solve` 等标准 API）及 Python 科学计算库（`numpy`, `matplotlib`, `opencv-python`），未复制任何外部竞赛完整工程代码或开源模板。
