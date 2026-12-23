from argparse import ArgumentParser, Namespace
from pathlib import Path
from pickle import UnpicklingError
import sys
import tempfile
from typing import Any, Literal

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.reports._samples import DATASET, ECMWF_ROOT, SIMCAST_ROOT, TARGET_ROOT, SampleKey, match_sample_keys_by_week
from scripts.reports._daily import DailyForecastEvaluator
from scripts.reports.helpers import forecast_tensor_source

import matplotlib.pyplot as plt
import numpy as np
import torch
from simcast_s2s.common.configs import MetaData, parse_config_args
from matplotlib.patches import Patch
from tqdm import tqdm


FORECAST_MODEL_SPECS: list[tuple[str, Path, Any, Any]] = [
    ("SimCast-S2S", SIMCAST_ROOT, "#4C78A8", "#000000"),
    ("ECMWF-S2S", ECMWF_ROOT, "#c44e52", "#000000"),
]
MODEL_SPECS: list[tuple[str, Any, Any]] = [
    ("Reanalysis", "#ffffff", "#000000"),
    *[(model_name, fcolor, ecolor) for model_name, _, fcolor, ecolor in FORECAST_MODEL_SPECS],
]


CorrelationValues = dict[str, dict[str, list[torch.Tensor]]]


class SpatialAutocorrelationFigureBuilder(DailyForecastEvaluator):

    CACHE_VERSION: int = 1
    FORECAST_MODEL_SPECS: list[tuple[str, Path, Any, Any]] = FORECAST_MODEL_SPECS
    MODEL_SPECS: list[tuple[str, Any, Any]] = MODEL_SPECS
    LEAD_WEEK_GROUPS: tuple[tuple[int, int], ...] = ((3, 4), (5, 6))
    LEAD_WEEKS: tuple[int, ...] = (3, 4, 5, 6)
    DIRECTIONS: list[tuple[str, str]] = [
        ("horizontal", "(a) Zonal"),
        ("vertical", "(b) Meridional"),
        ("diag_main", "(c) Main diagonal"),
        ("diag_anti", "(d) Anti-diagonal"),
    ]

    def __init__(
        self,
        target_dir: Path,
        max_shift: int,
    ) -> None:
        for model_name, root, _, _ in self.FORECAST_MODEL_SPECS:
            if not root.exists():
                raise FileNotFoundError(f"{model_name} root directory does not exist: {root}")
        if max_shift <= 0:
            raise ValueError(f"max_shift must be > 0, got {max_shift}")

        self.dataset: Literal["era5", "cesm2"] = DATASET
        self.metadata = MetaData(dataset_name=self.dataset, split="test")
        self.output_name = str(self.metadata.output_vars[0])
        self.target_dir: Path = target_dir
        self.max_shift: int = max_shift
        self.output_path: Path = self.target_dir.joinpath("fig6.png")
        self.cache_path: Path = self.target_dir / "tmp_fig6" / (
            f"fig6_daily_autocorrelation_{self.dataset}_{self.output_name}_maxshift{self.max_shift:02d}.pt"
        )

    @staticmethod
    def _autocorrelation(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x_flat = x.flatten(start_dim=-2).to(dtype=torch.float32)
        y_flat = y.flatten(start_dim=-2).to(dtype=torch.float32)
        x_centered = x_flat - x_flat.mean(dim=-1, keepdim=True)
        y_centered = y_flat - y_flat.mean(dim=-1, keepdim=True)
        numerator = torch.sum(x_centered * y_centered, dim=-1)
        denominator = torch.sqrt(torch.sum(x_centered ** 2, dim=-1) * torch.sum(y_centered ** 2, dim=-1))
        return numerator / denominator

    @staticmethod
    def _shifted_pair(field: torch.Tensor, direction: str, shift: int) -> tuple[torch.Tensor, torch.Tensor]:
        if direction == "horizontal":
            return field[..., :, :-shift], field[..., :, shift:]
        if direction == "vertical":
            return field[..., :-shift, :], field[..., shift:, :]
        if direction == "diag_main":
            return field[..., :-shift, :-shift], field[..., shift:, shift:]
        if direction == "diag_anti":
            return field[..., :-shift, shift:], field[..., shift:, :-shift]
        raise ValueError(f"Unsupported direction: {direction}")

    def _append_correlations(self, fields: torch.Tensor, values: dict[str, list[list[float]]]) -> None:
        for direction, _ in self.DIRECTIONS:
            for shift in range(1, self.max_shift + 1):
                left, right = self._shifted_pair(fields, direction=direction, shift=shift)
                correlations = self._autocorrelation(left, right)
                values[direction][shift - 1].extend(correlations[torch.isfinite(correlations)].tolist())

    def _cache_metadata(self) -> dict[str, Any]:
        sources: dict[str, tuple[str, int]] = {}
        for model_name, root, _, _ in self.FORECAST_MODEL_SPECS:
            tensor_dir = forecast_tensor_source(root / self.dataset, resolution="daily")
            sources[model_name] = (str(tensor_dir.resolve()), tensor_dir.stat().st_mtime_ns)
        return {
            "version": self.CACHE_VERSION,
            "dataset": self.dataset,
            "output_name": self.output_name,
            "forecast_weeks": sorted(self.LEAD_WEEKS),
            "resolution": "daily",
            "max_shift": self.max_shift,
            "directions": sorted(direction for direction, _ in self.DIRECTIONS),
            "sources": sources,
        }

    def _read_cache(self, metadata: dict[str, Any]) -> dict[int, CorrelationValues]:
        payload = torch.load(self.cache_path, map_location="cpu", weights_only=True)
        if payload["metadata"] != metadata:
            raise ValueError("Forecast sources or autocorrelation settings changed")
        correlations: dict[int, CorrelationValues] = payload["correlations"]
        if set(correlations) != set(self.LEAD_WEEKS):
            raise ValueError("Cached lead weeks differ from the requested weeks")
        models = {name for name, _, _ in self.MODEL_SPECS}
        directions = {direction for direction, _ in self.DIRECTIONS}
        for week_values in correlations.values():
            if set(week_values) != models:
                raise ValueError("Cached model names differ from the requested models")
            for model_values in week_values.values():
                if set(model_values) != directions:
                    raise ValueError("Cached spatial directions differ from the requested directions")
                for lags in model_values.values():
                    if len(lags) != self.max_shift or any(
                        not isinstance(values, torch.Tensor) or values.ndim != 1 or values.dtype != torch.float32
                        for values in lags
                    ):
                        raise ValueError("Invalid cached autocorrelation distributions")
        return correlations

    def collect(self, *, reuse_cache: bool = True) -> dict[int, CorrelationValues]:
        metadata = self._cache_metadata()
        if reuse_cache and self.cache_path.is_file():
            try:
                correlations = self._read_cache(metadata)
            except (AttributeError, EOFError, KeyError, OSError, RuntimeError, TypeError, UnpicklingError, ValueError) as exc:
                print(f"[fig6] Ignoring invalid cache {self.cache_path}: {exc}")
            else:
                print(f"[fig6] Reusing daily autocorrelation cache: {self.cache_path}")
                return correlations

        correlations = self._compute_correlations()
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=self.cache_path.parent, suffix=".pt", delete=False) as tmp:
            temp_path = Path(tmp.name)
        try:
            torch.save({"metadata": metadata, "correlations": correlations}, temp_path)
            temp_path.replace(self.cache_path)
        finally:
            temp_path.unlink(missing_ok=True)
        print(f"[fig6] Saved daily autocorrelation cache: {self.cache_path}")
        return correlations

    def _compute_correlations(self) -> dict[int, CorrelationValues]:
        indices = {
            model_name: self._index_member_files(root=root, output_name=self.output_name)
            for model_name, root, _, _ in self.FORECAST_MODEL_SPECS
        }
        weekly_indices = {
            model_name: self._weekly_samples(index, require_complete=model_name == "SimCast-S2S")
            for model_name, index in indices.items()
        }
        pairs = match_sample_keys_by_week(*(
            {week: {key: sample.initialization for key, sample in samples.items()}
             for week, samples in weekly_indices[model_name].items()}
            for model_name in ("SimCast-S2S", "ECMWF-S2S")
        ))

        correlations: dict[int, CorrelationValues] = {}
        for week in self.LEAD_WEEKS:
            values: dict[str, dict[str, list[list[float]]]] = {
                model_name: {direction: [[] for _ in range(self.max_shift)] for direction, _ in self.DIRECTIONS}
                for model_name, _, _ in self.MODEL_SPECS
            }
            observed_keys: set[SampleKey] = set()
            for simcast_key, ecmwf_key in tqdm(pairs[week], desc=f"[fig6] Week {week}", unit="pair"):
                for model_name, key in (("SimCast-S2S", simcast_key), ("ECMWF-S2S", ecmwf_key)):
                    sample = weekly_indices[model_name][week][key]
                    for day, daily_key in zip(self._lead_days(week), sample.daily_keys):
                        predictions, groundtruth = self._load_indexed_sample(day, daily_key, indices[model_name][day][daily_key])
                        # Each ensemble member and each observed daily map contributes a correlation.
                        self._append_correlations(predictions, values[model_name])
                        if model_name == "SimCast-S2S" and daily_key not in observed_keys:
                            self._append_correlations(groundtruth.unsqueeze(0), values["Reanalysis"])
                            observed_keys.add(daily_key)
            correlations[week] = {
                model_name: {
                    direction: [torch.tensor(lag, dtype=torch.float32) for lag in lags]
                    for direction, lags in model_values.items()
                }
                for model_name, model_values in values.items()
            }
        return correlations

    def plot(self, correlations: dict[int, CorrelationValues]) -> Path:
        fig, axs = plt.subplots(
            len(self.DIRECTIONS), len(self.LEAD_WEEKS), figsize=(8.64, 6.42),
            sharex=True, sharey=True, subplot_kw={"box_aspect": 0.75},
        )
        shifts = np.arange(1, self.max_shift + 1)
        box_spacing = 0.8 / len(self.MODEL_SPECS)
        box_width = 0.85 * box_spacing
        offsets = (np.arange(len(self.MODEL_SPECS)) - (len(self.MODEL_SPECS) - 1) / 2.0) * box_spacing

        for row, (direction, label) in enumerate(self.DIRECTIONS):
            for col, week in enumerate(self.LEAD_WEEKS):
                ax = axs[row, col]
                for offset, (model_name, fcolor, ecolor) in zip(offsets, self.MODEL_SPECS):
                    ax.boxplot(
                        [values.numpy() for values in correlations[week][model_name][direction]],
                        positions=shifts + offset,
                        widths=box_width,
                        patch_artist=True,
                        boxprops=dict(edgecolor=ecolor, facecolor=fcolor, linewidth=0.5),
                        medianprops=dict(color=ecolor, linewidth=0.5),
                        capprops=dict(color=ecolor, linewidth=0.5),
                        whiskerprops=dict(color=ecolor, linewidth=0.5),
                        showfliers=False,
                        manage_ticks=False,
                    )

                if row == 0:
                    ax.set_title(f"Week {week}", fontsize=8, pad=4.0, fontweight="bold")
                if col == 0:
                    ax.set_ylabel(label, fontsize=9, fontweight="bold")
                ax.grid(axis="y", linestyle="-", alpha=0.4, linewidth=0.3)
                ax.set_ylim(-0.2, 1.0)
                ax.set_xlim(0.5, self.max_shift + 0.5)
                ax.set_xticks(shifts)
                ax.set_yticks(np.linspace(-0.2, 1.0, 7))
                ax.tick_params(axis="both", labelsize=7, length=2.5, pad=2)

        fig.supylabel("Spatial Autocorrelation", x=0.05, fontsize=9)
        fig.supxlabel("Spatial lag (pixels)", y=0.06, fontsize=9)

        legend_handles = [
            Patch(facecolor=fcolor, edgecolor=ecolor, label=model_name)
            for model_name, fcolor, ecolor in self.MODEL_SPECS
        ]
        fig.legend(
            handles=legend_handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.01),
            ncol=len(self.MODEL_SPECS),
            frameon=False,
            fontsize=9,
        )
        fig.subplots_adjust(left=0.135, right=0.985, top=0.962, bottom=0.104, wspace=0.12, hspace=0.12)

        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(self.output_path, dpi=800, bbox_inches="tight", pad_inches=0.03)
        plt.close(fig)
        return self.output_path

    def run(self, *, reuse_cache: bool = True) -> Path:
        correlations = self.collect(reuse_cache=reuse_cache)
        return self.plot(correlations=correlations)


def main(max_shift: int, *, reuse_cache: bool = True) -> None:

    builder = SpatialAutocorrelationFigureBuilder(
        target_dir=TARGET_ROOT,
        max_shift=max_shift,
    )
    output_path = builder.run(reuse_cache=reuse_cache)
    print(f"[fig6] Saved: {output_path}")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--max-shift", type=int, default=8, required=False)
    parser.add_argument("--refresh-cache", action="store_true", help="Recompute the daily autocorrelations and replace the cache.")
    args: Namespace = parse_config_args(parser)
    main(max_shift=args.max_shift, reuse_cache=not args.refresh_cache)


# python -m scripts.reports.fig6
