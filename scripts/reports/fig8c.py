import json
from pathlib import Path
import sys
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import LogFormatterSciNotation, LogLocator, NullFormatter

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.reports._samples import RESULTS_ROOT, TARGET_ROOT


DEFAULT_DATA_PATH: Path = RESULTS_ROOT / "infer_wallclock.json"
DEFAULT_TARGET_ROOT: Path = TARGET_ROOT


class EfficiencyFrontierFigureBuilder:

    GPU_COLORS: dict[str, str] = {
        "V100": "#4C78A8",
        "A40": "#59A14F",
        "A6000": "#F28E2B",
        "RTX Pro 6000": "#F28E2B",
        "A100": "#c44e52",
        "H200": "#B07AA1",
        "B200": "#B07AA1",
    }
    TITLE_FONT_SIZE: int = 20
    LABEL_FONT_SIZE: int = 20
    TICK_FONT_SIZE: int = 14
    LEGEND_FONT_SIZE: int = 15

    def __init__(self) -> None:
        self.data_path = DEFAULT_DATA_PATH
        if not self.data_path.exists():
            raise FileNotFoundError(f"Missing efficiency JSON data: {self.data_path}")
        self.payload = self._load_payload()
        self.output_path = DEFAULT_TARGET_ROOT.joinpath("fig8c.png")

    def _load_payload(self) -> dict[str, Any]:
        with self.data_path.open(mode="r", encoding="utf-8") as file:
            payload = json.load(file)
        if not isinstance(payload, dict):
            raise TypeError("Efficiency JSON must contain an object at the top level")
        if not isinstance(payload.get("runs"), list) or not payload["runs"]:
            raise ValueError("Efficiency JSON must contain a non-empty 'runs' list")
        return payload

    @staticmethod
    def _run_value(run: dict[str, Any], key: str) -> Any:
        if key not in run:
            raise KeyError(f"Run is missing required key: {key}")
        return run[key]

    def _validated_runs(self) -> list[dict[str, Any]]:
        runs: list[dict[str, Any]] = []
        for raw_run in self.payload["runs"]:
            if not isinstance(raw_run, dict):
                raise TypeError("Each run must be a JSON object")
            runs.append(
                {
                    "gpu_type": str(self._run_value(raw_run, "gpu_type")),
                    "num_gpus": int(self._run_value(raw_run, "num_gpus")),
                    "ensemble_size": int(self._run_value(raw_run, "ensemble_size")),
                    "wallclock_time_sec": float(self._run_value(raw_run, "wallclock_time_sec")),
                }
            )
        return runs

    @staticmethod
    def _ordered_unique(values: list[Any]) -> list[Any]:
        seen: set[Any] = set()
        ordered: list[Any] = []
        for value in values:
            if value in seen:
                continue
            seen.add(value)
            ordered.append(value)
        return ordered

    @staticmethod
    def _marker_size(ensemble_size: int) -> float:
        return 32.0 + 2.2 * float(ensemble_size)

    def _plot_runs(self, ax: Any, runs: list[dict[str, Any]], colors: dict[str, str]) -> None:
        offset_step = min(0.12, 0.6 / max(len(colors) - 1, 1))
        offsets = (np.arange(len(colors)) - (len(colors) - 1) / 2.0) * offset_step
        for (gpu_type, color), offset in zip(colors.items(), offsets):
            gpu_runs = [run for run in runs if str(run["gpu_type"]) == gpu_type]
            x = [int(run["num_gpus"]) + offset for run in gpu_runs]
            y = [float(run["wallclock_time_sec"]) for run in gpu_runs]
            sizes = [self._marker_size(int(run["ensemble_size"])) for run in gpu_runs]
            ax.scatter(
                x,
                y,
                s=sizes,
                color=color,
                edgecolor="#111111",
                linewidth=0.7,
                alpha=0.95,
                label=gpu_type,
                zorder=3,
            )

    def _plot_a100_scaling(self, ax: Any, runs: list[dict[str, Any]]) -> None:
        a100_runs = [run for run in runs if run["gpu_type"] == "A100"]
        if not a100_runs:
            ax.text(0.5, 0.5, "No A100 measurements", transform=ax.transAxes, ha="center", va="center")
            return

        color = self.GPU_COLORS["A100"]
        for ensemble_size in sorted({int(run["ensemble_size"]) for run in a100_runs}):
            subset = sorted(
                (run for run in a100_runs if int(run["ensemble_size"]) == ensemble_size),
                key=lambda run: int(run["num_gpus"]),
            )
            gpu_counts = np.array([int(run["num_gpus"]) for run in subset])
            measured_times = np.array([float(run["wallclock_time_sec"]) for run in subset])
            ideal_times = measured_times[0] * gpu_counts[0] / gpu_counts
            ax.plot(gpu_counts, ideal_times, color="#888888", linewidth=1.1, linestyle="--", alpha=0.85)
            ax.plot(gpu_counts, measured_times, color="#222222", linewidth=1.2)
            ax.scatter(
                gpu_counts,
                measured_times,
                s=self._marker_size(ensemble_size),
                color=color,
                edgecolor="#111111",
                linewidth=0.7,
                alpha=0.95,
                zorder=3,
            )

        ax.legend(
            handles=[
                Line2D([0], [0], color="#222222", linewidth=1.7, label="Measured"),
                Line2D([0], [0], color="#222222", linewidth=1.3, linestyle="--", label="Ideal linear"),
            ],
            loc="upper right",
            frameon=False,
            fontsize=12,
        )

    def _style_axis(self, ax: Any, title: str, gpu_counts: list[int]) -> None:
        ax.set_title(title, fontsize=self.TITLE_FONT_SIZE, fontweight="bold", loc="left")
        ax.set_xlabel("Number of GPUs", fontsize=self.LABEL_FONT_SIZE)
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(LogFormatterSciNotation(base=10, labelOnlyBase=False, minor_thresholds=(np.inf, np.inf)))
        ax.yaxis.set_minor_locator(LogLocator(base=10, subs=(3, 4, 6, 7, 8, 9)))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.grid(axis="both", linestyle="-", alpha=0.25, linewidth=0.5)
        ax.tick_params(axis="both", labelsize=self.TICK_FONT_SIZE)
        ax.set_xticks(gpu_counts)

    def plot(self) -> Path:
        runs = self._validated_runs()
        gpu_types = self._ordered_unique([str(run["gpu_type"]) for run in runs])
        colors = {gpu_type: color for gpu_type, color in self.GPU_COLORS.items() if gpu_type in gpu_types}
        colors.update({gpu_type: "#333333" for gpu_type in gpu_types if gpu_type not in colors})
        if "A6000" in colors and "RTX Pro 6000" in colors:
            colors["RTX Pro 6000"] = "#D9A441"
        if "H200" in colors and "B200" in colors:
            colors["B200"] = "#7B519D"
        gpu_counts = sorted({int(run["num_gpus"]) for run in runs})

        fig, axes_array = plt.subplots(nrows=1, ncols=2, figsize=(14.0, 5.5), sharey=True)
        axes = np.asarray(axes_array, dtype=object).reshape(-1).tolist()

        self._plot_runs(ax=axes[0], runs=runs, colors=colors)
        self._plot_a100_scaling(ax=axes[1], runs=runs)
        self._style_axis(axes[0], "(a) All configurations", gpu_counts)
        self._style_axis(axes[1], "(b) Standard A100", gpu_counts)
        axes[0].set_xlim(gpu_counts[0] - 0.45, gpu_counts[-1] + 0.45)
        axes[1].set_xlim(gpu_counts[0] - 0.35, gpu_counts[-1] + 0.35)
        axes[0].set_ylabel("Wall-clock time (s)", fontsize=self.LABEL_FONT_SIZE)

        gpu_handles = [
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor=color,
                markeredgecolor="#111111",
                markersize=8,
                label=gpu_type,
            )
            for gpu_type, color in colors.items()
        ]
        size_handles = [
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor="none",
                markeredgecolor="#111111",
                markersize=np.sqrt(self._marker_size(ensemble_size)),
                label=str(ensemble_size),
            )
            for ensemble_size in sorted({int(run["ensemble_size"]) for run in runs})
        ]
        fig.legend(
            handles=gpu_handles,
            loc="lower center",
            bbox_to_anchor=(0.30, 0.01),
            ncol=len(gpu_handles),
            frameon=False,
            fontsize=self.LEGEND_FONT_SIZE,
            title="GPU type",
            title_fontsize=self.LEGEND_FONT_SIZE,
        )
        fig.legend(
            handles=size_handles,
            loc="lower center",
            bbox_to_anchor=(0.77, 0.01),
            ncol=len(size_handles),
            frameon=False,
            fontsize=self.LEGEND_FONT_SIZE,
            title="Ensemble size",
            title_fontsize=self.LEGEND_FONT_SIZE,
        )
        fig.tight_layout(rect=(0.0, 0.12, 1.0, 1.0))

        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(self.output_path, dpi=800, bbox_inches="tight")
        plt.close(fig)
        return self.output_path

    def run(self) -> Path:
        return self.plot()


def main() -> None:
    builder = EfficiencyFrontierFigureBuilder()
    output_path = builder.run()
    print(f"[fig8c] Saved: {output_path}")


if __name__ == "__main__":
    main()


# python -m scripts.reports.fig8c
