"""Run the hybrid image experiments and export their figures and measurements."""

import argparse
import csv
import math
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import yaml
from skimage.metrics import structural_similarity

from src import visualize as viz
from src.dwt_hybrid import generate_hybrid_dwt
from src.fft_hybrid import generate_hybrid_fft
from src.image_io import load_rgb_float, rgb_to_gray_bt601, save_uint8_image
from src.metrics import (
    build_flat_mask,
    evaluate_hybrid,
    measure_gibbs_overshoot_pct,
    measure_padding_border_metrics,
    measure_runtime_ms,
)
from src.preprocess import align_by_two_points, apply_similarity_misalignment, load_image_pair


ALL_EXPERIMENTS = tuple(range(1, 8))
ALIGNMENT_BORDER = 32
PADDING_BORDER = 8
CASE_KEYS = ("experiment", "dataset", "case")
CURVE_KEYS = ("ssim_low", "ssim_high", "edge_corr_low", "edge_corr_high")
SUMMARY_METRICS = (
    "crossover_scale", "low_band_spec_corr", "high_band_spec_corr",
    "flat_high_std", "high_tv", "clip_ratio",
)
TABLES = {
    "metrics_summary.csv": ("融合方法与全局指标", CASE_KEYS + (
        "algorithm", "cutoff_low_ci", "cutoff_high_ci", "butterworth_order", "padding_mode",
        "color_mode", "alpha", "beta", "wavelet", "dwt_level", "subband_mode", "flat_roi_pixels",
    ) + SUMMARY_METRICS + ("gibbs_overshoot_pct", "runtime_ms", "runtime_std_ms")),
    "multiscale_curves.csv": ("多尺度亮度 SSIM 与 Sobel 相关性", CASE_KEYS + ("scale",) + CURVE_KEYS),
    "padding_ablation.csv": ("边界填充消融", CASE_KEYS + (
        "algorithm", "padding_mode", "border_px", "border_low_mean", "border_low_drop",
        "border_high_abs_mean", "border_mae_vs_reflect",
    )),
    "param_sensitivity.csv": ("截止频率与高频权重扫描", CASE_KEYS + (
        "sweep", "cutoff_low_ci", "cutoff_high_ci", "beta", "scale_near", "scale_far",
        "crossover_scale", "ssim_high_near", "ssim_low_far", "edge_corr_high_near",
        "edge_corr_low_far", "flat_high_std", "clip_ratio",
    )),
    "alignment_validation.csv": ("空间配准验收", CASE_KEYS + (
        "state", "interior_border_px", "interior_width_px", "interior_height_px",
        "source_luma_mae", "source_luma_ssim", "hybrid_luma_mae", "hybrid_luma_ssim",
    )),
}


@dataclass
class Dataset:
    name: str
    low: np.ndarray
    high: np.ndarray
    flat: np.ndarray
    spec: dict


@dataclass
class Case:
    label: str
    result: dict
    metrics: dict
    row: dict


class ExperimentRun:
    def __init__(self, config_path: Path, config: dict, output: Path):
        self.root = config_path.parent
        self.config = config
        self.settings = config["experiments"]
        self.defaults = config["default_params"]
        self.output = output
        self.scales = config["visualization"]["pyramid_scales"]
        self.figures = viz.FigureWriter(output / "figures", config["visualization"]["dpi"])
        self.tables = {filename: [] for filename in TABLES}
        self.datasets = {}
        self.timings = {}

    def dataset(self, key: str) -> Dataset:
        if key not in self.datasets:
            spec = self.config["datasets"][key]
            low, high = load_image_pair(
                self.root / spec["img_low"], self.root / spec["img_high"],
                self.config["image"]["target_size"],
            )
            self.datasets[key] = Dataset(spec["name"], low, high, build_flat_mask(high), spec)
        return self.datasets[key]

    def run_case(
        self, experiment: int | str, data: Dataset, name: str, label: str,
        algorithm: str = "gaussian", *, high_source=None, **overrides,
    ) -> Case:
        high = data.high if high_source is None else high_source
        cutoffs = {
            "cutoff_low_ci": overrides.pop("cutoff_low_ci", data.spec["cutoff_low_ci"]),
            "cutoff_high_ci": overrides.pop("cutoff_high_ci", data.spec["cutoff_high_ci"]),
        }
        common = {key: self.defaults[key] for key in ("alpha", "beta", "color_mode")}
        if algorithm == "dwt":
            options = {**common, "level": data.spec["dwt_level"], **overrides}
            fusion = partial(generate_hybrid_dwt, data.low, high, **options)
            method_fields = {
                "wavelet": options["wavelet"], "dwt_level": options["level"],
                "subband_mode": options["subband_mode"],
            }
        else:
            options = {
                **common, **cutoffs, "filter_type": algorithm,
                "order": self.defaults["butterworth_order"],
                "padding_mode": self.config["image"]["padding_mode"], **overrides,
            }
            fusion = partial(generate_hybrid_fft, data.low, high, **options)
            method_fields = {"padding_mode": options["padding_mode"]}
            if algorithm == "butterworth":
                method_fields["butterworth_order"] = options["order"]

        result = fusion()
        metrics = evaluate_hybrid(
            result["hybrid"], result["hybrid_raw"], data.low, data.high,
            result["high_raw"], data.flat, **cutoffs, scales=self.scales,
        )
        timing_key = (data.name, algorithm, tuple(sorted(options.items())))
        if high_source is not None:
            timing_key += (experiment, name)
        if timing_key not in self.timings:
            visual = self.config["visualization"]
            self.timings[timing_key] = measure_runtime_ms(
                fusion, warmup=visual["runtime_warmup"], repeats=visual["runtime_repeats"],
            )
        runtime, std = self.timings[timing_key]

        row = {
            "experiment": experiment, "dataset": data.name, "case": name,
            "algorithm": algorithm, **cutoffs, **method_fields,
            **{key: options[key] for key in common},
            "flat_roi_pixels": int(data.flat.sum()),
            **{key: metrics[key] for key in SUMMARY_METRICS},
            "runtime_ms": runtime, "runtime_std_ms": std,
        }
        if "step_profile_row" in data.spec:
            row["gibbs_overshoot_pct"] = measure_gibbs_overshoot_pct(
                result["high_raw"], step_row=data.spec["step_profile_row"],
            )
        self.tables["metrics_summary.csv"].append(row)
        keys = {key: row[key] for key in CASE_KEYS}
        for i, scale in enumerate(metrics["scales"]):
            self.tables["multiscale_curves.csv"].append({
                **keys, "scale": scale, **{key: metrics[key][i] for key in CURVE_KEYS},
            })
        return Case(label, result, metrics, row)

    def save_images(self, case: Case, *, high_source=None) -> None:
        row = case.row
        directory = self.output / "intermediate" / f"exp{row['experiment']}" / row["dataset"] / row["case"]
        for key in ("hybrid", "low_img", "high_vis"):
            save_uint8_image(directory / f"{key}.png", case.result[key])
        if high_source is not None:
            save_uint8_image(directory / "source_high.png", high_source)

    def filter_comparison(self) -> None:
        real_cases = []
        for key in ("primary", "secondary", "synthetic"):
            data = self.dataset(key)
            cases = []
            for algorithm in self.settings["exp1_algorithms"]:
                order = self.defaults["butterworth_order"] if algorithm == "butterworth" else None
                name, label = fft_names(algorithm, order)
                case = self.run_case(1, data, name, label, algorithm)
                self.save_images(case)
                cases.append(case)
            if key != "synthetic":
                real_cases.append((data, cases))

        primary, primary_cases = real_cases[0]
        baseline = next(case for case in primary_cases if case.row["algorithm"] == "gaussian")
        ref_file = (self.root / primary.spec["img_low"]).with_name("ref_hybrid.png")
        self.figures.pipeline(primary, baseline, load_rgb_float(ref_file))
        self.figures.filter_comparison(real_cases)
        self.figures.pyramid(primary, baseline)

    def butterworth_orders(self) -> None:
        groups = []
        variants = [("gaussian", None), ("ideal", None)]
        variants += [("butterworth", order) for order in self.settings["exp2_butterworth_orders"]]
        for key in ("primary", "synthetic"):
            data = self.dataset(key)
            cases = []
            for algorithm, order in variants:
                name, label = fft_names(algorithm, order)
                params = {"order": order} if order is not None else {}
                case = self.run_case(2, data, name, label, algorithm, **params)
                self.save_images(case)
                cases.append(case)
            groups.append(cases)
        self.figures.butterworth(*groups, step_row=self.dataset("synthetic").spec["step_profile_row"])

    def parameter_sensitivity(self) -> None:
        data = self.dataset("primary")
        comparisons = []
        for pair in self.settings["exp3_cutoff_pairs"]:
            case = self.run_case(
                3, data, pair["name"], pair["name"],
                cutoff_low_ci=pair["low"], cutoff_high_ci=pair["high"],
            )
            self.save_images(case)
            comparisons.append(case)
            self.param_record(case, "pair")

        grid = []
        grid_low = self.settings["exp3_grid_low"]
        grid_high = self.settings["exp3_grid_high"]
        for low in grid_low:
            line = []
            for high in grid_high:
                name = f"grid_{low:g}_{high:g}"
                case = self.run_case(3, data, name, name, cutoff_low_ci=low, cutoff_high_ci=high)
                line.append(self.param_record(case, "grid"))
            grid.append(line)

        weights = []
        for beta in self.settings["exp3_beta_values"]:
            name = f"beta_{beta:g}"
            case = self.run_case(3, data, name, name, beta=beta)
            self.save_images(case)
            weights.append(self.param_record(case, "beta"))
        self.figures.sensitivity(comparisons, grid, grid_low, grid_high, weights)

    def param_record(self, case: Case, sweep: str) -> dict:
        metrics = case.metrics
        row = {
            **{key: case.row[key] for key in (*CASE_KEYS, "cutoff_low_ci", "cutoff_high_ci", "beta",
                                             "crossover_scale", "flat_high_std", "clip_ratio")},
            "sweep": sweep, "scale_near": metrics["scales"][0], "scale_far": metrics["scales"][-1],
            "ssim_high_near": metrics["ssim_high"][0], "ssim_low_far": metrics["ssim_low"][-1],
            "edge_corr_high_near": metrics["edge_corr_high"][0],
            "edge_corr_low_far": metrics["edge_corr_low"][-1],
        }
        self.tables["param_sensitivity.csv"].append(row)
        return row

    def color_comparison(self) -> list[Case]:
        primary_cases = []
        for key in ("primary", "secondary"):
            data = self.dataset(key)
            for mode in self.settings["exp4_color_modes"]:
                case = self.run_case(4, data, mode, mode, color_mode=mode)
                self.save_images(case)
                if key == "primary":
                    primary_cases.append(case)
        return primary_cases

    def fft_vs_dwt(self) -> None:
        for key in ("primary", "secondary", "synthetic"):
            data = self.dataset(key)
            cases = [self.run_case(5, data, "fft_gaussian", "FFT Gaussian")]
            for entry in self.settings["exp5_dwt_configs"]:
                wavelet, mode = entry["wavelet"], entry["subband_mode"]
                cases.append(self.run_case(5, data, f"dwt_{wavelet}_{mode}", f"{wavelet} {mode}", "dwt", **entry))
            for case in cases:
                self.save_images(case)
            if key == "primary":
                self.figures.fft_vs_dwt(data, cases)

    def padding_ablation(self) -> None:
        primary_visuals = []
        for key in ("primary", "synthetic"):
            data = self.dataset(key)
            modes = self.settings["exp6_padding_modes"]
            for algorithm in ("gaussian", "ideal"):
                cases = [
                    self.run_case(6, data, f"{algorithm}_{mode}", mode, algorithm, padding_mode=mode)
                    for mode in modes
                ]
                reference = next(case.result["hybrid"] for case in cases if case.label == "reflect")
                for case in cases:
                    self.save_images(case)
                    result = case.result
                    border_metrics = measure_padding_border_metrics(
                        data.low, result["low_img"], result["high_raw"],
                        result["hybrid"], reference, border=PADDING_BORDER,
                    )
                    self.tables["padding_ablation.csv"].append({
                        **{key: case.row[key] for key in (*CASE_KEYS, "algorithm", "padding_mode")},
                        "border_px": PADDING_BORDER, **border_metrics,
                    })
                if key == "primary" and algorithm == "gaussian":
                    primary_visuals = cases
        primary_name = self.dataset("primary").name
        primary_stats = [row for row in self.tables["padding_ablation.csv"] if row["dataset"] == primary_name]
        self.figures.padding(primary_visuals, primary_stats, PADDING_BORDER)

    def alignment(self) -> list[Case]:
        data = self.dataset("secondary")
        settings = self.settings["exp7_misalignment"]
        points = settings["pts_eye_ref"]
        perturbation = {key: settings[key] for key in ("dx", "dy", "angle_deg", "scale")}
        moving, shifted = apply_similarity_misalignment(data.high, points, **perturbation)
        height, width = data.high.shape[:2]
        recovered = align_by_two_points(moving, shifted, points, (width, height))
        cases = []
        source_ref = interior_luma(data.high)
        for state, label, source in (
            ("original", "原始对齐", data.high),
            ("misaligned", "受控错位", moving),
            ("recovered", "两点配准恢复", recovered),
        ):
            case = self.run_case(7, data, state, label, high_source=None if state == "original" else source)
            self.save_images(case, high_source=source)
            if not cases:
                hybrid_ref = interior_luma(case.result["hybrid"])
            source_mae, source_ssim = alignment_scores(source_ref, interior_luma(source))
            hybrid_mae, hybrid_ssim = alignment_scores(hybrid_ref, interior_luma(case.result["hybrid"]))
            self.tables["alignment_validation.csv"].append({
                **{key: case.row[key] for key in CASE_KEYS}, "state": state,
                "interior_border_px": ALIGNMENT_BORDER, "interior_width_px": source_ref.shape[1],
                "interior_height_px": source_ref.shape[0], "source_luma_mae": source_mae,
                "source_luma_ssim": source_ssim, "hybrid_luma_mae": hybrid_mae,
                "hybrid_luma_ssim": hybrid_ssim,
            })
            cases.append(case)
        return cases

    def run(self, experiments: tuple[int, ...]) -> None:
        actions = {
            1: self.filter_comparison, 2: self.butterworth_orders, 3: self.parameter_sensitivity,
            4: self.color_comparison, 5: self.fft_vs_dwt, 6: self.padding_ablation, 7: self.alignment,
        }
        completed = {}
        for experiment in experiments:
            print(f"Exp {experiment} running", flush=True)
            completed[experiment] = actions[experiment]()
            print(f"Exp {experiment} complete", flush=True)
        if 4 in completed or 7 in completed:
            self.figures.color_and_alignment(completed.get(4), completed.get(7))
        self.export_tables()

    def demo(self) -> None:
        data = self.dataset("synthetic")
        fft = self.run_case("demo", data, "fft_gaussian", "FFT Gaussian")
        dwt = self.run_case("demo", data, "dwt_bior4.4_gap", "DWT bior4.4 gap",
                            "dwt", wavelet="bior4.4", subband_mode="gap")
        for case in (fft, dwt):
            self.save_images(case)
        self.figures.demo(data, fft, dwt)
        self.export_tables()
        print("Synthetic-only demo complete", flush=True)

    def export_tables(self) -> None:
        directory = self.output / "tables"
        directory.mkdir(parents=True, exist_ok=True)
        lines = ["# 混合图像实验实测表", "", *self.report_protocol(), "## CSV 与实测表", ""]
        logged = {}
        for filename, (heading, fields) in TABLES.items():
            rows = [{key: table_cell(row.get(key)) for key in fields} for row in self.tables[filename]]
            logged[filename] = rows
            with (directory / filename).open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
            lines.extend([f"### {heading}", "", f"对应 CSV `{filename}`。", ""])
            if filename in ("metrics_summary.csv", "multiscale_curves.csv"):
                groups = {}
                for row in rows:
                    groups.setdefault(row["experiment"], []).append(row)
                for experiment, group in groups.items():
                    lines.extend([f"#### Exp {experiment}", "", *markdown_table(fields, group)])
            elif rows:
                lines.extend(markdown_table(fields, rows))
            if not rows:
                lines.extend(["本次运行无记录。", ""])

        lines.extend(["## 数据观察", "", *self.report_observations(logged), ""])
        (directory / "report_tables.md").write_text("\n".join(lines), encoding="utf-8")

    def report_protocol(self) -> list[str]:
        visual = self.config["visualization"]
        lines = [
            "## 测量与显示约定", "",
            "- 固定平坦区 ROI 只用未扰动原图 B 的 BT.601 亮度构建。排除四周 4 px 后，在内部取 Sobel 梯度幅值不高于第 25 百分位数的像素；各方法复用同一掩模。",
            "- 图中局部放大框使用配置中的 `[x, y, w, h]` 宽高比例。四个坐标量按对应宽高换算成像素并取整。填充消融的统计 ROI 是四边外框 8 px 环形带。",
            "- 中灰高通图使用 `clip(high_raw + 0.5, 0, 1)`，显示窗固定在 `[0, 1]`。振铃剖面和反冲率使用叠加前的有符号高通数据。",
            "- 交叉尺度是从大到小第一个 Sobel 相关性相等点，按 `log2(scale)` 插值。表中尺度用比例，`clip_ratio` 和 `gibbs_overshoot_pct` 用百分数。RGB 像素的任一通道越界即计入裁剪率。",
            "- 阶跃反冲使用配置中的水平扫描行，阶跃位于 `x = 256`。取暗侧正峰与亮侧负峰绝对值中的较大值，除以 `(224 - 48) / 255` 后转为百分数。截止频率以原图短边为参考，单位 c/i。",
            f"- 热态耗时单位为 ms，预热 {visual['runtime_warmup']} 次后计时 {visual['runtime_repeats']} 次。表中标准差为总体标准差；同一输入与参数的计算复用同一组计时。",
            "- DWT 的 `gap` 只清零紧邻近似子带的最粗细节层。DWT 的频带保真评估使用该数据集 FFT 基准的截止频率。",
            f"- 配准比较取原图 B 和混合图四边各去掉 {ALIGNMENT_BORDER} px 后的内部窗口，亮度指标均以原始对齐状态为参照。表中空白表示不适用、未定义或无观测交叉。",
            "",
        ]
        for data in self.datasets.values():
            lines.append(f"- `{data.name}` 放大框比例 `{data.spec['roi_box']}`，固定平坦区含 {int(data.flat.sum())} 个像素。")
        lines.append("")
        return lines

    def report_observations(self, logged: dict) -> list[str]:
        summary = logged["metrics_summary.csv"]
        primary = self.config["datasets"].get("primary", {}).get("name")
        synthetic = self.config["datasets"]["synthetic"]["name"]
        observations = {}
        for exp, dataset, metric, label, unit in (
            ("1", primary, "flat_high_std", "固定平坦区高通标准差", ""),
            ("2", synthetic, "gibbs_overshoot_pct", "阶跃反冲率", "%"),
            ("4", primary, "clip_ratio", "越界像素比例", "%"),
            ("5", primary, "runtime_ms", "热态平均耗时", " ms"),
        ):
            entries = [row for row in summary if row["experiment"] == exp and row["dataset"] == dataset]
            if entries:
                values = "，".join(f"`{row['case']}` {row[metric]}{unit}" for row in entries)
                observations[int(exp)] = f"- Exp {exp} 的 `{dataset}` {label}分别为 {values}。"

        grid = [row for row in logged["param_sensitivity.csv"] if row["sweep"] == "grid"]
        if grid:
            crosses = sum(bool(row["crossover_scale"]) for row in grid)
            observations[3] = f"- Exp 3 的截止频率网格共 {len(grid)} 组，其中 {crosses} 组观测到 Sobel 交叉。"
        padding = [
            row for row in logged["padding_ablation.csv"]
            if row["dataset"] == primary and row["algorithm"] == "gaussian"
        ]
        if padding:
            values = "，".join(f"`{row['padding_mode']}` {row['border_high_abs_mean']}" for row in padding)
            observations[6] = f"- Exp 6 的 `{primary}` 高斯边界高通平均绝对值分别为 {values}。"
        alignment = {row["state"]: row for row in logged["alignment_validation.csv"]}
        if "recovered" in alignment:
            before, after = alignment["misaligned"], alignment["recovered"]
            observations[7] = (
                f"- Exp 7 从错位到恢复，内部原图 B 的亮度 MAE 从 {before['source_luma_mae']} "
                f"变为 {after['source_luma_mae']}，SSIM 从 {before['source_luma_ssim']} 变为 {after['source_luma_ssim']}。"
            )
        return [observations[key] for key in sorted(observations)] or [
            "- 本次为合成基准端到端演示，实测值见上表。"
        ]


def fft_names(algorithm: str, order: int | None) -> tuple[str, str]:
    if algorithm == "butterworth":
        return f"butterworth_n{order}", f"Butterworth n={order}"
    return algorithm, algorithm.capitalize()


def interior_luma(image: np.ndarray) -> np.ndarray:
    return rgb_to_gray_bt601(image)[ALIGNMENT_BORDER:-ALIGNMENT_BORDER, ALIGNMENT_BORDER:-ALIGNMENT_BORDER]


def alignment_scores(reference: np.ndarray, image: np.ndarray) -> tuple[float, float]:
    side = min(reference.shape)
    window = min(7, side if side % 2 else side - 1)
    return (
        float(np.mean(np.abs(reference - image), dtype=np.float64)),
        float(structural_similarity(reference, image, data_range=1.0, win_size=window)),
    )


def table_cell(value) -> str:
    if value is None:
        return ""
    if isinstance(value, (float, np.floating)):
        return f"{value:.10g}" if math.isfinite(value) else ""
    return str(value)


def markdown_table(fields: tuple[str, ...], rows: list[dict[str, str]]) -> list[str]:
    def line(cells) -> str:
        escaped = (cell.replace("|", "\\|") for cell in cells)
        return "| " + " | ".join(escaped) + " |"

    return [
        line(fields), line("---" for _ in fields),
        *(line(row[key] for key in fields) for row in rows), "",
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run frequency-domain hybrid image experiments.")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--demo", action="store_true", help="Use only the synthetic pair and write outputs/demo.")
    modes.add_argument("--exp", nargs="+", type=int, choices=ALL_EXPERIMENTS,
                       help="Run an experiment subset in an isolated outputs/subsets directory.")
    args = parser.parse_args()
    config_path = args.config.resolve()
    with config_path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    output = config_path.parent / config["paths"]["output_dir"]
    selection = tuple(sorted(set(args.exp))) if args.exp else ALL_EXPERIMENTS
    if args.demo:
        output /= "demo"
    elif selection != ALL_EXPERIMENTS:
        output /= Path("subsets") / ("exp_" + "_".join(map(str, selection)))
    run = ExperimentRun(config_path, config, output)
    if args.demo:
        run.demo()
    else:
        run.run(selection)
    print(f"Results: {output}", flush=True)


if __name__ == "__main__":
    main()
