# 频域图像增强——混合图像

《数字图像处理》实验三。项目以大象／豹子、狗／猫和合成阶跃为输入，研究同一混合图像在近观时保留的高频纹理与远观时显现的低频轮廓。七组受控实验依次比较滤波器、Butterworth 阶数、频带间隙、色彩融合、FFT 与 DWT、边界填充和空间配准。

## 核心实测结果

以下数值取自仓库中已保存的实验表格，按显示精度舍入。热态耗时为预热 3 次后计时 20 次的均值 ± 总体标准差。完整数据与定义见[实测汇总](outputs/tables/report_tables.md)。

### Exp 1 · 主滤波器对比

`elephant_leopard`，低通／高通截止频率为 10／18 c/i，采用镜像填充和 `color_gray`。近观使用 100% 尺度与高频源 B 对比，远观使用 6.25% 尺度与低频源 A 对比。

| 滤波器 | 亮度 SSIM（近／远） | Sobel 相关（近／远） | Sobel 交叉尺度 | 平坦区高通标准差 | 越界像素率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gaussian | 0.6205 / 0.9988 | 0.7940 / 0.9981 | 55.30% | 0.010376 | 0.0690% |
| Ideal | 0.5865 / 0.9999 | 0.8284 / 0.9996 | 40.09% | 0.015004 | 0.5402% |
| Butterworth n=2 | 0.6369 / 0.9995 | 0.8407 / 0.9993 | 44.46% | 0.011843 | 0.1691% |

### Exp 5 · FFT 与 DWT

课程图像的 DWT 分解深度为 3，合成基准为 4。反冲率在合成图第 256 行的有符号高通剖面上测量。

| 方法 | 大象／豹子耗时（ms） | 狗／猫耗时（ms） | 合成基准耗时（ms） | 合成阶跃反冲率 |
| --- | ---: | ---: | ---: | ---: |
| FFT Gaussian | 74.67 ± 1.93 | 67.00 ± 3.04 | 389.44 ± 7.90 | 5.63e-06% |
| DWT bior4.4 gap | 7.67 ± 1.03 | 3.65 ± 0.36 | 41.42 ± 1.36 | 10.60% |
| DWT bior4.4 all | 7.18 ± 0.77 | 3.75 ± 0.43 | 40.73 ± 1.59 | 14.33% |
| DWT db4 gap | 5.01 ± 0.28 | 3.21 ± 0.25 | 38.02 ± 0.89 | 12.05% |

### Exp 6 · 8 px 边界带

在 `elephant_leopard` 四周的 8 px 环形带上计算亮度指标。MAE 以同一滤波器的镜像填充结果为参照。

| 滤波器 | 填充 | 低通亮度均值 | 低通亮度下降量 | 高通平均绝对值 | 相对镜像的 MAE |
| --- | --- | ---: | ---: | ---: | ---: |
| Gaussian | `none` | 0.57724 | 0.00170 | 0.01943 | 0.03391 |
| Gaussian | `zero` | 0.47928 | 0.09965 | 0.04847 | 0.05752 |
| Gaussian | `reflect` | 0.57724 | 0.00169 | 0.01055 | 0.00000 |
| Ideal | `none` | 0.57780 | 0.00114 | 0.02602 | 0.04522 |
| Ideal | `zero` | 0.47443 | 0.10450 | 0.06604 | 0.08049 |
| Ideal | `reflect` | 0.57783 | 0.00110 | 0.01508 | 0.00000 |

### Exp 7 · 两点相似变换配准

`dog_cat` 的指标在四边各去掉 32 px 后的 148×124 内部窗口计算，以原始对齐的猫图和混合图为各自的亮度参照。

| 状态 | 猫图 MAE | 猫图 SSIM | 混合图 MAE | 混合图 SSIM |
| --- | ---: | ---: | ---: | ---: |
| 原始对齐 | 0.000000 | 1.000000 | 0.000000 | 1.000000 |
| 受控错位 | 0.094439 | 0.274931 | 0.029040 | 0.633244 |
| 配准恢复 | 0.007301 | 0.973692 | 0.006941 | 0.969556 |

## 工程发现与权衡

- **边界延拓。** 零填充在原图边缘引入亮度阶跃，导致低通边缘变暗、高通产生伪响应。在高斯主对比中，零填充的边界高通平均绝对值约为镜像填充的 4.59 倍。
- **Butterworth 阶数。** 提高阶数使过渡带更陡，也使本次合成阶跃的反冲增强。反冲率从 n=2 的 3.36% 上升到 n=10 的 8.58%，Ideal 为 9.66%。
- **FFT 与 DWT。** FFT 支持按各向同性径向频率连续调整截止参数。DWT 按离散倍频子带选取细节，局部可能出现方向性和块状纹理。本次三组数据的 DWT 耗时加速比约为 9.4–20.8 倍，按同一数据集内的 FFT 高斯平均耗时除以 DWT 平均耗时计算。比较采用本仓库实现，FFT 计时含频谱中间结果。
- **空间对齐。** 受控错位造成眼部双影。两点相似变换恢复后，猫图与混合图的内部区域误差均下降。

## CSV 与高清图表

[指标汇总](outputs/tables/metrics_summary.csv) · [多尺度曲线](outputs/tables/multiscale_curves.csv) · [边界消融](outputs/tables/padding_ablation.csv) · [参数敏感性](outputs/tables/param_sensitivity.csv) · [配准验收](outputs/tables/alignment_validation.csv)

1. [高斯频域流程](outputs/figures/fig1_pipeline_overview.png)
2. [滤波器与固定 ROI](outputs/figures/fig2_filter_comparison_roi.png)
3. [视觉金字塔与尺度曲线](outputs/figures/fig3_visual_pyramids_and_curves.png)
4. [Butterworth 阶数与振铃剖面](outputs/figures/fig4_butterworth_and_ringing_profile.png)
5. [截止频率与权重敏感性](outputs/figures/fig5_cutoff_gap_and_sensitivity.png)
6. [色彩模式与空间对齐](outputs/figures/fig6_color_modes_and_alignment.png)
7. [边界填充消融](outputs/figures/fig7_padding_ablation.png)
8. [FFT 与 DWT 对比](outputs/figures/fig8_fft_vs_dwt.png)

## Windows 复现

在仓库根目录运行。首次用标准 CPython 3.12 创建环境，已有 `.venv` 时直接安装依赖。精简发行版可用已安装的 `virtualenv` 执行 `python -m virtualenv .venv`。中文出图优先使用 Microsoft YaHei 或 SimHei。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

仓库包含已提取的运行数据。若需要从课件重新提取，把 `DIP-Exp03-04 频域图像增强-混合图像-上机.pptx` 放在根目录后执行切图命令。

```powershell
.\.venv\Scripts\python.exe src/extract_data.py
```

全量运行更新正式的图表、表格和中间结果。合成演示写入 `outputs/demo/`，实验子集写入独立的 `outputs/subsets/`。

```powershell
.\.venv\Scripts\python.exe main.py --config config.yaml
.\.venv\Scripts\python.exe main.py --demo
.\.venv\Scripts\python.exe main.py --exp 1 6
```

使用自定义照片时，创建 `data/raw/` 并放入 `reference.jpg` 和 `moving.jpg`。启动工具后，在两幅图中按相同顺序各点击两个对应点，对齐图将写入 `data/aligned/`。

```powershell
.\.venv\Scripts\python.exe tools/align_images.py reference.jpg moving.jpg
```

## 目录结构

```text
.
├── main.py                    # 实验入口、测量与导出
├── config.yaml                # 数据集、参数和运行设置
├── requirements.txt
├── data/
│   ├── course_pairs/          # elephant_leopard 与 dog_cat
│   └── synthetic_bench/       # 合成低频源与阶跃高频源
├── src/
│   ├── extract_data.py        # 从课件取图与生成合成基准
│   ├── image_io.py
│   ├── preprocess.py
│   ├── filters.py
│   ├── fft_hybrid.py
│   ├── dwt_hybrid.py
│   ├── metrics.py
│   └── visualize.py
├── tools/align_images.py      # 自定义图像交互配准
└── outputs/
    ├── figures/               # 8 张 300 DPI PNG
    ├── intermediate/          # Exp 1–7 的融合图与频率分量图
    └── tables/                # 5 份 CSV 与完整 Markdown 实测表
```
