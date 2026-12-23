"""Daily ACC, MAE and RMSE over the common valid precipitation domain."""

from pathlib import Path
import re
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.axes import Axes
from matplotlib.lines import Line2D

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from simcast_s2s.common.configs import MetaData, parse_config_args
from scripts.reports._samples import (
    DATASET, MODEL_SPECS as SHARED_MODEL_SPECS, TARGET_ROOT, SampleKey,
    forecast_initialization, match_sample_keys_by_week, sample_key,
)
from scripts.reports.fig7f import ProbabilitySkillScoreMapFigureBuilder
from scripts.reports.helpers import forecast_tensor_source


class ForecastSkillFigureBuilder:

    METRICS: tuple[tuple[str, str, float | None], ...] = (
        ("acc", "ACC", None),
        ("mae", "MAE", None),
        ("rmse", "RMSE", None),
    )
    MODEL_SPECS: list[tuple[str, Path, str, str]] = [
        (model.label, model.root, DATASET, model.color) for model in SHARED_MODEL_SPECS
    ]
    WEIGHTED_COLORS: dict[str, str] = {"simcast": "#8ec1da", "ecmwf": "#e69a9d"}
    BOOTSTRAP_SAMPLES: int = 1000
    BOOTSTRAP_CONFIDENCE: float = 0.975
    BOOTSTRAP_SEED: int = 7341
    _AGGREGATE_PATTERN = re.compile(
        r"^[^_]+_(?P<output_name>[^_]+)_.+_(?P<verification_dates>\d{16})_"
        r"day(?P<day>\d+)_ens_aggregate\.pt$"
    )

    def __init__(self, target_dir: Path) -> None:
        for model_name, root, _, _ in self.MODEL_SPECS:
            if not root.exists():
                raise FileNotFoundError(f"{model_name} root directory does not exist: {root}")
        self.output_path = target_dir / "fig2.png"
        self.output_name = str(MetaData(dataset_name=DATASET, split="test").output_vars[0])

    def _index_aggregate_samples(self, root: Path, dataset: str) -> dict[int, dict[SampleKey, Path]]:
        tensor_dir = forecast_tensor_source(root / dataset, resolution="daily")
        if not tensor_dir.exists():
            raise FileNotFoundError(f"Missing tensor directory: {tensor_dir}")
        samples: dict[int, dict[SampleKey, Path]] = {}
        for path in tensor_dir.glob("*_ens_aggregate.pt"):
            match = self._AGGREGATE_PATTERN.match(path.name)
            if match is None:
                raise ValueError(f"Cannot parse daily aggregate filename: {path}")
            if match.group("output_name") != self.output_name:
                continue
            day = int(match.group("day"))
            dates = match.group("verification_dates")
            if dates[:8] != dates[8:]:
                raise ValueError(f"Daily forecast must verify on a single date: {path}")
            verification = f"{dates[:4]}/{dates[4:6]}/{dates[6:8]}"
            key: SampleKey = (self.output_name, verification, verification)
            daily = samples.setdefault(day, {})
            if key in daily:
                raise ValueError(f"Duplicate sample {key} for lead day {day} under {root}")
            daily[key] = path
        if not samples:
            raise FileNotFoundError(f"No daily aggregate samples found for {self.output_name} in: {tensor_dir}")
        return samples

    @staticmethod
    def _load_aggregate_sample(path: Path, day: int, key: SampleKey) -> tuple[torch.Tensor, torch.Tensor]:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if (payload.get("forecast_day", day) != day or sample_key(payload) != key
                or payload.get("averaging_days", 1) != 1):
            raise ValueError(f"Payload metadata disagrees with daily filename: {path}")
        prediction = torch.as_tensor(payload["ensemble_mean"], dtype=torch.float32)
        groundtruth = torch.as_tensor(payload["groundtruth"], dtype=torch.float32)
        if prediction.ndim != 2 or groundtruth.shape != prediction.shape:
            raise ValueError(f"Unexpected aggregate map shape: {path}")
        return prediction, groundtruth

    @staticmethod
    def _evaluation_mask(daily_maps: dict[str, tuple[torch.Tensor, torch.Tensor]]) -> torch.Tensor:
        """Apply the CRPSS variance cutoff to the matched cases of this lead day."""
        threshold = ProbabilitySkillScoreMapFigureBuilder.MIN_GROUNDTRUTH_VARIANCE
        common_valid: torch.Tensor | None = None
        for predictions, groundtruths in daily_maps.values():
            variance = groundtruths.var(dim=0, unbiased=False)
            valid = torch.isfinite(variance) & (variance > threshold) & torch.isfinite(predictions).all(dim=0)
            common_valid = valid if common_valid is None else common_valid & valid
        if common_valid is None or not common_valid.any():
            raise ValueError("No common valid grid cells for this lead day")
        return common_valid

    @staticmethod
    def _latitude_weights(height: int, width: int, device: torch.device) -> torch.Tensor:
        latitudes = torch.linspace(-90.0, 90.0, steps=height, dtype=torch.float32, device=device)
        weights = torch.cos(torch.deg2rad(latitudes)).clamp_min(0.0)
        return weights.unsqueeze(dim=1).expand(height, width)

    @staticmethod
    def _centered_acc(forecasts: torch.Tensor, observations: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        # Subtract a retained grid point first to preserve zero variance for constant maps.
        anchor = int(weights.argmax())
        forecasts = forecasts - forecasts[:, anchor:anchor + 1]
        observations = observations - observations[:, anchor:anchor + 1]
        forecast_centered = forecasts - (weights * forecasts).sum(dim=1, keepdim=True)
        observed_centered = observations - (weights * observations).sum(dim=1, keepdim=True)
        covariance = (weights * forecast_centered * observed_centered).sum(dim=1)
        forecast_std = (weights * forecast_centered.square()).sum(dim=1).sqrt()
        observed_std = (weights * observed_centered.square()).sum(dim=1).sqrt()
        denominator = forecast_std * observed_std
        acc = covariance / denominator
        return torch.where(denominator > 0, acc, torch.full_like(acc, torch.nan))

    @classmethod
    def _sample_scores(
        cls, predictions: torch.Tensor, groundtruths: torch.Tensor, valid_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        assert predictions.shape == groundtruths.shape
        if valid_mask.dtype != torch.bool or valid_mask.shape != predictions.shape[-2:] or not valid_mask.any():
            raise ValueError("Expected a nonempty boolean evaluation mask matching the spatial grid")
        forecasts = predictions[:, valid_mask]
        observations = groundtruths[:, valid_mask]
        latitude_weights = cls._latitude_weights(
            height=predictions.shape[-2], width=predictions.shape[-1], device=predictions.device,
        )[valid_mask]
        latitude_weights = latitude_weights / latitude_weights.sum()
        equal_weights = torch.full_like(latitude_weights, 1.0 / latitude_weights.numel())

        error = forecasts - observations
        absolute_error = error.abs()
        squared_error = error.square()
        return {
            "acc": cls._centered_acc(forecasts, observations, equal_weights),
            "weighted_acc": cls._centered_acc(forecasts, observations, latitude_weights),
            "mae": absolute_error.mean(dim=1),
            "weighted_mae": (absolute_error * latitude_weights).sum(dim=1),
            "rmse": squared_error.mean(dim=1).sqrt(),
            "weighted_rmse": (squared_error * latitude_weights).sum(dim=1).sqrt(),
        }

    @classmethod
    def _bootstrap_significant_difference(cls, left: torch.Tensor, right: torch.Tensor) -> bool:
        left = left[torch.isfinite(left)]
        right = right[torch.isfinite(right)]
        if left.numel() == 0 or right.numel() == 0:
            return False
        left_generator = torch.Generator(device=left.device).manual_seed(cls.BOOTSTRAP_SEED)
        right_generator = torch.Generator(device=right.device).manual_seed(cls.BOOTSTRAP_SEED + 1)
        positive_count = 0
        negative_count = 0
        for _ in range(cls.BOOTSTRAP_SAMPLES):
            left_indices = torch.randint(0, left.numel(), (left.numel(),), device=left.device, generator=left_generator)
            right_indices = torch.randint(0, right.numel(), (right.numel(),), device=right.device, generator=right_generator)
            difference = left[left_indices].mean() - right[right_indices].mean()
            positive_count += int(difference > 0)
            negative_count += int(difference < 0)
        return max(positive_count, negative_count) / cls.BOOTSTRAP_SAMPLES >= cls.BOOTSTRAP_CONFIDENCE

    def collect(self) -> tuple[dict[int, dict[str, dict[str, float]]], dict[tuple[int, str, str], bool]]:
        indices = {
            model_name: self._index_aggregate_samples(root, dataset)
            for model_name, root, dataset, _ in self.MODEL_SPECS
        }
        pairs_by_day = match_sample_keys_by_week(*(
            {day: {key: forecast_initialization(path.stem.removesuffix("_ens_aggregate"))
                   for key, path in samples.items()} for day, samples in indices[model_name].items()}
            for model_name in ("SimCast-S2S", "ECMWF-S2S")
        ))

        values: dict[int, dict[str, dict[str, float]]] = {}
        significant: dict[tuple[int, str, str], bool] = {}
        for day, pairs in pairs_by_day.items():
            daily_maps: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
            for model_name, model_keys in (
                ("SimCast-S2S", [left for left, _ in pairs]),
                ("ECMWF-S2S", [right for _, right in pairs]),
            ):
                samples = [self._load_aggregate_sample(indices[model_name][day][key], day, key) for key in model_keys]
                daily_maps[model_name] = (
                    torch.stack([prediction for prediction, _ in samples]),
                    torch.stack([groundtruth for _, groundtruth in samples]),
                )
                del samples

            valid_mask = self._evaluation_mask(daily_maps)
            print(f"[fig2] Day {day}: {int(valid_mask.sum())}/{valid_mask.numel()} common valid cells", flush=True)
            scores_by_model: dict[str, dict[str, torch.Tensor]] = {}
            values[day] = {}
            for model_name, (predictions, groundtruths) in daily_maps.items():
                scores = self._sample_scores(predictions, groundtruths, valid_mask)
                scores_by_model[model_name] = scores
                model_values = {key: float(torch.nanmean(score).item()) for key, score in scores.items()}
                values[day][model_name] = model_values
                summary = ", ".join(f"{key}={value:.6f}" for key, value in model_values.items())
                print(f"[fig2] Day {day} {model_name}: samples={predictions.shape[0]}, {summary}", flush=True)

            for key, left in scores_by_model["SimCast-S2S"].items():
                significant[(day, "SimCast-S2S", key)] = self._bootstrap_significant_difference(
                    left=left, right=scores_by_model["ECMWF-S2S"][key],
                )
        return values, significant

    def _plot_metric(
        self, ax: Axes, values: dict[int, dict[str, dict[str, float]]], significant: dict[tuple[int, str, str], bool],
        metric_key: str, y_min: float | None,
    ) -> None:
        days = sorted(values)
        ax.set_axisbelow(True)
        for model_name, _, _, color in self.MODEL_SPECS:
            weighted_color = self.WEIGHTED_COLORS["ecmwf" if model_name == "ECMWF-S2S" else "simcast"]
            for key, weighting, line_color, linestyle in (
                (metric_key, "unweighted", color, "-"),
                (f"weighted_{metric_key}", "latitude-weighted", weighted_color, "--"),
            ):
                scores = np.array([values[day][model_name][key] for day in days])
                ax.plot(days, scores, color=line_color, linestyle=linestyle, linewidth=1.7,
                        marker="o", markersize=3.0, label=f"{model_name} ({weighting})")
                mask = np.array([significant.get((day, model_name, key), False) for day in days])
                if mask.any():
                    ax.scatter(np.asarray(days)[mask], scores[mask], s=40, facecolors="none",
                               edgecolors="#222222", linewidths=0.9, zorder=4)
        if metric_key == "acc":
            ax.axhline(0.0, linestyle="--", color="0.4", linewidth=1.0)
        if y_min is not None:
            ax.set_ylim(bottom=y_min)
        ax.set_xticks(sorted(set(days[::6]) | {days[-1]}))
        ax.set_xlim(days[0] - 0.4, days[-1] + 0.4)
        ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
        ax.tick_params(axis="both", labelsize=10)

    def plot(self, values: dict[int, dict[str, dict[str, float]]], significant: dict[tuple[int, str, str], bool]) -> Path:
        fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.8), sharex=True)
        for ax, letter, (metric_key, metric_label, y_min) in zip(axes, "abc", self.METRICS):
            self._plot_metric(ax, values, significant, metric_key, y_min)
            ax.set_title(f"({letter}) {metric_label}", loc="left", fontweight="bold", fontsize=12)

        fig.supxlabel("Lead day", y=0.15, fontsize=12)
        handles, labels = axes[0].get_legend_handles_labels()
        handles.append(Line2D([0], [0], linestyle="none", marker="o", markerfacecolor="none",
                              markeredgecolor="#222222", markersize=6, label="Significant difference vs ECMWF-S2S"))
        labels.append(handles[-1].get_label())
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.01),
                   ncol=3, frameon=False, fontsize=9)
        fig.tight_layout(rect=(0, 0.08, 1, 1))
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(self.output_path, dpi=800, bbox_inches="tight", pad_inches=0.03)
        plt.close(fig)
        return self.output_path

    def run(self) -> Path:
        values, significant = self.collect()
        return self.plot(values, significant)


def main() -> None:
    builder = ForecastSkillFigureBuilder(target_dir=TARGET_ROOT)
    output_path = builder.run()
    print(f"[fig2] Saved: {output_path}")


if __name__ == "__main__":
    from argparse import ArgumentParser

    parse_config_args(ArgumentParser())
    main()


# python -m scripts.reports.fig2
