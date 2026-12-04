"""Report figures for the frequency-domain hybrid image experiments."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.patheffects as effects
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from skimage.transform import rescale

from .filters import radial_transfer_profile
from .image_io import rgb_to_gray_bt601


plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.7,
    "axes.edgecolor": "#46576a",
    "axes.labelcolor": "#263544",
    "xtick.color": "#344658",
    "ytick.color": "#344658",
    "text.color": "#172838",
    "legend.frameon": False,
    "legend.fontsize": 9,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})

BLUE = "#23729c"
RED = "#ae4d34"
TEAL = "#1e8178"
GRAY = "#5c6774"
FOCUS = "#64e6ff"
GRID = "#d9e2ea"
DATASET_TITLES = {"elephant_leopard": "大象／豹子", "dog_cat": "狗／猫"}
ORDER_STYLES = {
    1: ("#629697", (0, (2, 2))),
    2: ("#207d75", (0, (5, 2))),
    3: ("#68974c", (0, (4, 2, 1, 2))),
    5: ("#93662c", (0, (5, 2, 1, 2))),
    10: ("#655196", "-"),
}


class FigureWriter:
    def __init__(self, directory: Path, dpi: int = 300):
        self.directory = directory
        self.dpi = dpi

    def save(self, fig, filename: str) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        try:
            fig.savefig(self.directory / filename, dpi=self.dpi, bbox_inches="tight", pad_inches=0.12)
        finally:
            plt.close(fig)

    def pipeline(self, data, case, reference: np.ndarray) -> None:
        result = case.result
        low, high = result["low_spectrum"], result["high_spectrum"]
        low_cut, high_cut = case.row["cutoff_low_ci"], case.row["cutoff_high_ci"]
        spectrum_peak = max(float(low["spectrum_in"].max()), float(high["spectrum_in"].max()))
        fig = plt.figure(figsize=(12.5, 8.1), layout="constrained")
        fig.suptitle(f"高斯混合图像的频域流程  /  {DATASET_TITLES.get(data.name, data.name)}", weight="bold")
        grid = fig.add_gridspec(3, 4, height_ratios=(1, 1, 0.92))
        for row, source, branch, spatial, titles in (
            (0, data.low, low, result["low_img"], ("原图 A", "A 对数幅度谱", f"低通掩码 · {low_cut:g} c/i", "低通结果")),
            (1, data.high, high, result["high_vis"], ("原图 B", "B 对数幅度谱", f"高通掩码 · {high_cut:g} c/i", "高通结果 · 固定中灰窗")),
        ):
            photo(fig.add_subplot(grid[row, 0]), source, titles[0])
            short_side = min(source.shape[:2])
            frequency_photo(fig.add_subplot(grid[row, 1]), branch["spectrum_in"], titles[1],
                            short_side, cmap="magma", vmax=spectrum_peak)
            frequency_photo(fig.add_subplot(grid[row, 2]), branch["mask"], titles[2], short_side)
            photo(fig.add_subplot(grid[row, 3]), spatial, titles[3])
        photo(fig.add_subplot(grid[2, 1]), result["hybrid"], "最终混合图")
        photo(fig.add_subplot(grid[2, 2]), reference, "课件第 8 页参考混合图")
        self.save(fig, "fig1_pipeline_overview.png")

    def filter_comparison(self, groups) -> None:
        fig = plt.figure(figsize=(16.0, 8.3), layout="constrained")
        fig.suptitle("三类滤波器对比与同坐标局部放大", weight="bold")
        panels = fig.subfigures(1, len(groups), squeeze=False, wspace=0.055)
        for panel, (data, cases) in zip(panels[0], groups, strict=True):
            panel.suptitle(DATASET_TITLES.get(data.name, data.name), fontsize=12, weight="bold")
            axes = panel.subplots(3, len(cases), squeeze=False)
            roi = roi_box(data.low, data.spec["roi_box"])
            canvas = roi_canvas(data.low, roi)
            for col, case in enumerate(cases):
                hybrid, high = case.result["hybrid"], case.result["high_vis"]
                photo(axes[0, col], hybrid, case.label, canvas=canvas, roi=roi)
                photo(axes[1, col], crop(hybrid, roi), "混合局部 · 3×" if col == 0 else "",
                      canvas=canvas, magnification=3, frame=True)
                photo(axes[2, col], crop(high, roi), "中灰高通局部 · 3×" if col == 0 else "",
                      canvas=canvas, magnification=3, frame=True)
        self.save(fig, "fig2_filter_comparison_roi.png")

    def pyramid(self, data, case) -> None:
        fig = plt.figure(figsize=(11.6, 8.0), layout="constrained")
        fig.suptitle(f"观察尺度与主导结构  /  {DATASET_TITLES.get(data.name, data.name)}", weight="bold")
        grid = fig.add_gridspec(3, 2, height_ratios=(0.95, 1, 0.11))
        metrics = case.metrics
        scale_labels = [f"{scale * 100:g}%" for scale in metrics["scales"]]
        ax = fig.add_subplot(grid[0, :])
        ax.set_title("底对齐视觉金字塔 · 图像按实际像素比例显示", pad=10)
        hybrid = case.result["hybrid"]
        position = 0
        for label, scale in zip(scale_labels, metrics["scales"], strict=True):
            small = hybrid if scale == 1 else rescale(
                hybrid, scale, anti_aliasing=True, preserve_range=True,
                channel_axis=-1 if hybrid.ndim == 3 else None,
            )
            height, width = small.shape[:2]
            slot = max(width, 60)
            left = position + (slot - width) / 2
            ax.imshow(small, extent=(left, left + width, 0, height),
                      cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")
            ax.text(position + slot / 2, -12, label, ha="center", va="top")
            position += slot + 14
        ax.set(xlim=(-3, position - 9), ylim=(-31, hybrid.shape[0] + 4))
        ax.axis("off")

        for col, (low_key, high_key, title, ylabel) in enumerate((
            ("ssim_low", "ssim_high", "多尺度亮度结构相似度", "亮度 SSIM"),
            ("edge_corr_low", "edge_corr_high", "多尺度 Sobel 边缘相关性", "Pearson r"),
        )):
            ax = fig.add_subplot(grid[1, col])
            x = style_scale_axis(ax, metrics["scales"])
            ax.plot(x, metrics[low_key], color=BLUE, marker="o", label="低频源 A")
            ax.plot(x, metrics[high_key], color=RED, marker="s", label="高频源 B")
            if col == 1 and metrics["crossover_scale"] is not None:
                crossing = metrics["crossover_scale"]
                cross_x = -np.log2(crossing)
                ax.axvline(cross_x, color=GRAY, linestyle=":", lw=1.4, label=f"交叉 {crossing:.2%}")
                ax.scatter(cross_x, np.interp(cross_x, x, metrics[low_key]), color=GRAY, zorder=4)
            ax.set(title=title, ylabel=ylabel)
            legend = fig.add_subplot(grid[2, col])
            legend.axis("off")
            handles, labels = ax.get_legend_handles_labels()
            legend.legend(handles, labels, loc="center", ncols=3)
        self.save(fig, "fig3_visual_pyramids_and_curves.png")

    def butterworth(self, primary_cases, synthetic_cases, step_row: int) -> None:
        fig = plt.figure(figsize=(15.2, 9.2), layout="constrained")
        fig.suptitle("巴特沃斯阶数、频率响应与阶跃反冲", weight="bold")
        grid = fig.add_gridspec(4, 14, height_ratios=(1.18, 0.17, 0.86, 1.30))
        legend_artists = []
        for col, mode, title, key in (
            (0, "lowpass", "低通传递函数", "cutoff_low_ci"),
            (1, "highpass", "高通传递函数", "cutoff_high_ci"),
        ):
            ax = fig.add_subplot(grid[0, col * 7:(col + 1) * 7])
            cutoff = primary_cases[0].row[key]
            radial = np.linspace(0, 3 * primary_cases[0].row["cutoff_high_ci"], 1025)
            for case in primary_cases:
                algorithm, order = case.row["algorithm"], case.row.get("butterworth_order", 2)
                color, linestyle = filter_style(case)
                line, = ax.plot(radial, radial_transfer_profile(radial, algorithm, mode, cutoff, order),
                                color=color, ls=linestyle, lw=1.45, label=case.label)
                if col == 0:
                    legend_artists.append(line)
            ax.axvline(cutoff, color="#8795a2", ls=":", lw=0.95)
            if col == 0:
                for y, label in ((0.5, "0.500"), (float(np.exp(-0.5)), "$e^{-1/2}$ ≈ 0.607")):
                    ax.axhline(y, color="#9aa9b5", ls=":", lw=0.8)
                    ax.text(0.98, y + 0.014, label, transform=ax.get_yaxis_transform(), ha="right",
                            va="bottom", fontsize=8.5)
            ax.set(title=title, xlabel="径向频率（c/i）", ylabel="幅度增益", xlim=(0, radial[-1]), ylim=(-0.035, 1.06))
            style_chart(ax)

        legend_ax = fig.add_subplot(grid[1, :])
        legend_ax.axis("off")
        legend_ax.legend(handles=legend_artists, loc="center", ncols=len(legend_artists), handlelength=2.6)
        for col, case in enumerate(primary_cases):
            photo(fig.add_subplot(grid[2, 2 * col:2 * (col + 1)]),
                  case.result["hybrid"], short_method(case))

        ax = fig.add_subplot(grid[3, :9])
        for case in synthetic_cases:
            profile = rgb_to_gray_bt601(case.result["high_raw"])[step_row]
            x = np.arange(max(0, 256 - 80), min(profile.shape[0], 256 + 81))
            color, linestyle = filter_style(case)
            ax.plot(x, profile[x], color=color, ls=linestyle, lw=1.32)
        ax.axhline(0.0, color=GRAY, lw=0.7)
        ax.axvline(255.5, color="#8795a2", ls=":", lw=0.95)
        ax.set(title=f"合成基准 · 第 {step_row} 行的有符号高通剖面", xlabel="列坐标 x（px）",
               ylabel="高通亮度响应", xlim=(x[0], x[-1]))
        style_chart(ax)

        ax = fig.add_subplot(grid[3, 9:])
        places = np.arange(len(primary_cases))
        ax.bar(places, [case.metrics["flat_high_std"] for case in primary_cases],
               color=[filter_style(case)[0] for case in primary_cases], width=0.66)
        ax.set_xticks(places, [short_method(case) for case in primary_cases], fontsize=8)
        ax.set(title="大象／豹子固定平坦区", ylabel="高通亮度标准差")
        style_chart(ax)
        self.save(fig, "fig4_butterworth_and_ringing_profile.png")

    def sensitivity(self, comparisons, grid, cutoffs_low, cutoffs_high, weights) -> None:
        fig = plt.figure(figsize=(13.6, 8.4), layout="constrained")
        fig.suptitle("截止频率间隙与高频权重敏感性", weight="bold")
        outer = fig.add_gridspec(2, 2, width_ratios=(1.17, 1), height_ratios=(1.12, 0.81))
        images = outer[:, 0].subgridspec((len(comparisons) + 1) // 2, 2)
        for index, case in enumerate(comparisons):
            row, col = divmod(index, 2)
            photo(fig.add_subplot(images[row, col]), case.result["hybrid"], case.label)

        ax = fig.add_subplot(outer[0, 1])
        values = np.array([
            [100 * row["crossover_scale"] if row["crossover_scale"] is not None else np.nan for row in line]
            for line in grid
        ])
        finite = values[np.isfinite(values)]
        low, high = (float(finite.min()), float(finite.max())) if finite.size else (0, 100)
        if low == high:
            low, high = 0, 100
        palette = plt.get_cmap("viridis").copy()
        palette.set_bad("#e8edf0")
        heatmap = ax.imshow(values, origin="lower", aspect="auto", cmap=palette, vmin=low, vmax=high)
        for r, c in np.ndindex(values.shape):
            value = values[r, c]
            ax.text(c, r, f"{value:.1f}" if np.isfinite(value) else "—", ha="center", va="center",
                    color="white" if value < low + (high - low) * 0.52 else "#162634")
        ax.set_xticks(range(len(cutoffs_high)), [f"{value:g}" for value in cutoffs_high])
        ax.set_yticks(range(len(cutoffs_low)), [f"{value:g}" for value in cutoffs_low])
        ax.set(title=f"{len(cutoffs_low)}×{len(cutoffs_high)} 截止频率扫描 · Sobel 交叉尺度",
               xlabel="高通截止频率（c/i）", ylabel="低通截止频率（c/i）")
        fig.colorbar(heatmap, ax=ax, fraction=0.05, pad=0.045, label="交叉尺度（%）")

        ax = fig.add_subplot(outer[1, 1])
        beta = [row["beta"] for row in weights]
        ax.plot(beta, [row["edge_corr_high_near"] for row in weights], color=RED,
                marker="s", label=f"B · {weights[0]['scale_near'] * 100:g}%")
        ax.plot(beta, [row["edge_corr_low_far"] for row in weights], color=BLUE,
                marker="o", label=f"A · {weights[0]['scale_far'] * 100:g}%")
        ax.set_xticks(beta, [f"{value:g}" for value in beta])
        ax.set(title="高频权重扫描", xlabel="高频权重 β", ylabel="Sobel 相关性 r")
        style_chart(ax)
        ax.legend(loc="lower right")
        self.save(fig, "fig5_cutoff_gap_and_sensitivity.png")

    def color_and_alignment(self, color_cases, alignment_cases) -> None:
        sections = []
        if color_cases:
            sections.append(("大象／豹子 · 色彩融合模式", [
                (case, case.label if case.label != "gray_color" else "gray_color（反例）")
                for case in color_cases
            ]))
        if alignment_cases:
            sections.append(("狗／猫 · 空间对齐对照", [(case, case.label) for case in alignment_cases]))
        fig = plt.figure(figsize=(12.6, 3.7 * len(sections)), layout="constrained")
        fig.suptitle("色彩分配与空间对齐", weight="bold")
        panels = fig.subfigures(len(sections), 1, squeeze=False, hspace=0.065)
        for panel, (title, row) in zip(panels[:, 0], sections, strict=True):
            panel.suptitle(title, fontsize=11.5, weight="bold")
            axes = panel.subplots(1, len(row), squeeze=False)
            for ax, (case, label) in zip(axes[0], row, strict=True):
                photo(ax, case.result["hybrid"], label)
        self.save(fig, "fig6_color_modes_and_alignment.png")

    def padding(self, cases, measurements, border: int) -> None:
        fig = plt.figure(figsize=(13.0, 10.8), layout="constrained")
        fig.suptitle("大象／豹子的边界填充消融", weight="bold")
        grid = fig.add_gridspec(5, 4, height_ratios=(1, 1, 1, 0.15, 0.95))
        modes = [case.label for case in cases]
        for row, case in enumerate(cases):
            result = case.result
            hybrid = result["hybrid"]
            height, width = hybrid.shape[:2]
            corner = (0, 0, round(width * 0.25), round(height * 0.28))
            canvas = roi_canvas(hybrid, corner)
            photo(fig.add_subplot(grid[row, 0]), result["low_img"], f"{case.label} · 低通")
            photo(fig.add_subplot(grid[row, 1]), result["high_vis"], "中灰高通")
            photo(fig.add_subplot(grid[row, 2]), hybrid, "混合图", canvas=canvas, roi=corner)
            photo(fig.add_subplot(grid[row, 3]), crop(hybrid, corner), "左上角 · 3×",
                  canvas=canvas, magnification=3, frame=True)

        places = np.arange(len(modes))
        lookup = {(row["algorithm"], row["padding_mode"]): row for row in measurements}
        handles = []
        for col, (field, title) in enumerate((
            ("border_low_mean", "低通亮度均值"), ("border_low_drop", "低通亮度下降量"),
            ("border_high_abs_mean", "高通平均绝对值"), ("border_mae_vs_reflect", "相对镜像填充的 MAE"),
        )):
            ax = fig.add_subplot(grid[4, col])
            for shift, algorithm, color in ((-0.18, "gaussian", BLUE), (0.18, "ideal", RED)):
                bars = ax.bar(places + shift, [lookup[algorithm, mode][field] for mode in modes],
                              width=0.34, color=color, label=algorithm.capitalize())
                if col == 0:
                    handles.append(bars)
            ax.set_xticks(places, modes)
            ax.set_title(title)
            if col == 0:
                ax.set_ylabel(f"{border} px 边界带")
            style_chart(ax)
        legend_ax = fig.add_subplot(grid[3, :])
        legend_ax.axis("off")
        legend_ax.legend(handles=handles, loc="center", ncols=2, title="边界统计滤波器")
        self.save(fig, "fig7_padding_ablation.png")

    def fft_vs_dwt(self, data, cases) -> None:
        fig = plt.figure(figsize=(12.2, 8.6), layout="constrained")
        fig.suptitle("FFT 与二维 DWT 的融合、尺度切换和耗时", weight="bold")
        grid = fig.add_gridspec(3, 4, height_ratios=(0.97, 0.87, 1.12))
        roi = roi_box(data.low, data.spec["roi_box"])
        canvas = roi_canvas(data.low, roi)
        for col, case in enumerate(cases):
            photo(fig.add_subplot(grid[0, col]), case.result["hybrid"], case.label, canvas=canvas, roi=roi)
            photo(fig.add_subplot(grid[1, col]), crop(case.result["hybrid"], roi),
                  "固定 ROI · 3×" if col == 0 else "", canvas=canvas, magnification=3, frame=True)

        palette = [BLUE, TEAL, "#9d7040", "#69558f"]
        ax = fig.add_subplot(grid[2, :2])
        x = style_scale_axis(ax, cases[0].metrics["scales"])
        ax.axhline(0, color=GRAY, lw=0.9, ls=":")
        styles = ("-", "--", "-.", ":")
        for case, color, linestyle in zip(cases, palette, styles, strict=True):
            metrics = case.metrics
            difference = np.subtract(metrics["edge_corr_high"], metrics["edge_corr_low"])
            ax.plot(x, difference, color=color, linestyle=linestyle, marker="o", markersize=3, label=case.label)
            if metrics["crossover_scale"] is not None:
                ax.scatter(-np.log2(metrics["crossover_scale"]), 0, color=color, s=14, zorder=4)
        ax.set(title="尺度切换 · Sobel 相关之差", ylabel="r(B) − r(A)")
        ax.legend(loc="upper right", ncols=2)

        ax = fig.add_subplot(grid[2, 2:])
        places = np.arange(len(cases))
        timings = [case.row["runtime_ms"] for case in cases]
        errors = [case.row["runtime_std_ms"] for case in cases]
        ax.bar(places, timings, width=0.62, color=palette, yerr=errors, capsize=3,
               error_kw={"elinewidth": 0.9, "ecolor": "#263544"})
        ax.set_xticks(places, [case.label.replace(" ", "\n", 1) for case in cases], fontsize=9)
        ax.set(title="热态运行 · 均值 ± 标准差", ylabel="运行耗时（ms）")
        ax.set_ylim(bottom=0)
        style_chart(ax)
        self.save(fig, "fig8_fft_vs_dwt.png")

    def demo(self, data, fft, dwt) -> None:
        fig, axes = plt.subplots(1, 4, figsize=(10.8, 3.15), layout="constrained")
        fig.suptitle("合成基准端到端演示", weight="bold")
        for ax, image, label in zip(
            axes, (data.low, data.high, fft.result["hybrid"], dwt.result["hybrid"]),
            ("低频源 A", "高频源 B", fft.label, dwt.label), strict=True,
        ):
            photo(ax, image, label)
        self.save(fig, "fig_demo.png")


def photo(
    ax, image: np.ndarray, title: str, *, cmap="gray", vmax=1.0, canvas=None,
    magnification=1, roi=None, frame=False,
) -> None:
    options = {"cmap": cmap, "vmin": 0.0, "vmax": vmax, "interpolation": "nearest"}
    offset_x = offset_y = 0.0
    if canvas is not None:
        height, width = image.shape[:2]
        width *= magnification
        height *= magnification
        canvas_w, canvas_h = canvas
        offset_x = (canvas_w - width) / 2
        offset_y = (canvas_h - height) / 2
        options["extent"] = (offset_x, offset_x + width, offset_y + height, offset_y)
        ax.set(xlim=(0, canvas_w), ylim=(canvas_h, 0))
    ax.imshow(image, **options)
    if roi is not None:
        x, y, width, height = roi
        outline(ax, offset_x + x, offset_y + y, width, height)
    if frame:
        outline(ax, offset_x, offset_y, width, height)
    ax.set_title(title, pad=5)
    ax.axis("off")


def frequency_photo(ax, image: np.ndarray, title: str, short_side: int, *, cmap="gray", vmax=1.0) -> None:
    rows, cols = image.shape
    fy = short_side * np.fft.fftshift(np.fft.fftfreq(rows))
    fx = short_side * np.fft.fftshift(np.fft.fftfreq(cols))
    dy, dx = short_side / rows, short_side / cols
    x0, x1 = fx[0] - dx / 2, fx[-1] + dx / 2
    y0, y1 = fy[0] - dy / 2, fy[-1] + dy / 2
    ax.imshow(image, extent=(x0, x1, y1, y0), cmap=cmap, vmin=0.0, vmax=vmax,
              interpolation="nearest", aspect="equal")
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False,
                           edgecolor="#c2ccd4", linewidth=0.65, clip_on=False))
    ax.set_title(title, pad=5)
    ax.axis("off")


def outline(ax, x, y, width, height) -> None:
    rect = Rectangle((x, y), width, height, fill=False,
                     edgecolor=FOCUS, linewidth=1.35, clip_on=False, zorder=5)
    rect.set_path_effects([effects.withStroke(linewidth=2.85, foreground="#15242e")])
    ax.add_patch(rect)


def roi_box(image: np.ndarray, ratios) -> tuple[int, int, int, int]:
    height, width = image.shape[:2]
    x, y, w, h = (round(ratio * side) for ratio, side in zip(ratios, (width, height, width, height), strict=True))
    return x, y, min(w, width - x), min(h, height - y)


def crop(image: np.ndarray, roi) -> np.ndarray:
    x, y, width, height = roi
    return image[y:y + height, x:x + width]


def roi_canvas(image: np.ndarray, roi) -> tuple[int, int]:
    height, width = image.shape[:2]
    return max(width, 3 * roi[2]), max(height, 3 * roi[3])


def style_chart(ax) -> None:
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=0.7)
    ax.tick_params(labelsize=9)


def style_scale_axis(ax, scales) -> np.ndarray:
    x = -np.log2(scales)
    ax.set_xticks(x, [f"{value * 100:g}%" for value in scales])
    ax.set(xlabel="图像尺度", xlim=(x.min() - 0.1, x.max() + 0.1))
    style_chart(ax)
    return x


def filter_style(case) -> tuple:
    algorithm = case.row["algorithm"]
    if algorithm == "gaussian":
        return BLUE, "-"
    if algorithm == "ideal":
        return RED, "-"
    return ORDER_STYLES.get(case.row["butterworth_order"], (TEAL, "--"))


def short_method(case) -> str:
    if case.row["algorithm"] == "butterworth":
        return f"n={case.row['butterworth_order']}"
    return {"gaussian": "高斯", "ideal": "理想"}[case.row["algorithm"]]
