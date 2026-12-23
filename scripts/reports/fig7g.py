from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal, TypeAlias, TypedDict

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.axes import Axes
from matplotlib.patches import Patch
from numpy.typing import NDArray

from simcast_s2s.common.configs import MetaData, parse_config_args
from scripts.reports._samples import DATASET, MODEL_SPECS, TARGET_ROOT, ModelSpec
from scripts.reports._daily import DailyForecastEvaluator, load_historical_daily_climatology


LeadWeeks: TypeAlias = tuple[int, int]
RegionKey: TypeAlias = Literal["global", "tropical", "extratropical"]


@dataclass(frozen=True)
class SeasonalSkillSummary:
    values: NDArray[np.float64]
    model_totals: tuple[NDArray[np.float64], ...]
    reference_totals: tuple[NDArray[np.float64], ...]


class RegionalSkillSummary(TypedDict):
    crpss: dict[str, NDArray[np.float64]]
    significant: NDArray[np.bool_]


FigureSummary: TypeAlias = dict[LeadWeeks, dict[RegionKey, RegionalSkillSummary]]


class SeasonalSkillScoreFigureBuilder(DailyForecastEvaluator):

    TITLE_FONT_SIZE: int = 20
    LABEL_FONT_SIZE: int = 20
    TICK_FONT_SIZE: int = 18
    LEGEND_FONT_SIZE: int = 20
    LEAD_WEEK_GROUPS: tuple[LeadWeeks, ...] = ((3, 4), (5, 6))
    SEASON_LABELS: tuple[str, ...] = ("Winter", "Spring", "Summer", "Fall")
    SEASON_MONTHS: tuple[tuple[int, ...], ...] = ((12, 1, 2), (3, 4, 5), (6, 7, 8), (9, 10, 11))
    REGION_SPECS: tuple[tuple[RegionKey, str], ...] = (
        ("global", "Global"),
        ("tropical", "Tropical"),
        ("extratropical", "Extratropical"),
    )
    TROPICAL_LATITUDE_LIMIT: float = 25.0
    MIN_GROUNDTRUTH_VARIANCE: float = 1e-6
    BOOTSTRAP_SAMPLES: int = 2_000
    BOOTSTRAP_CONFIDENCE: float = 0.95
    BOOTSTRAP_SEED: int = 73_410
    PALE_COLORS: dict[str, str] = {
        "simcast_s2s": "#8ec1da",
        "ecmwf_s2s": "#e69a9d",
    }

    def __init__(
        self,
        models: tuple[ModelSpec, ...],
        target_dir: Path,
        dataset: str,
    ) -> None:
        if dataset != "era5":
            raise ValueError(f"fig7g is ERA5-only, got {dataset}")
        for model in models:
            if not model.root.exists():
                raise FileNotFoundError(f"{model.label} root directory does not exist: {model.root}")
        self.models = models
        self.target_dir = target_dir
        self.temp_dir = target_dir / "tmp_fig7f"
        self.dataset: Literal["era5"] = dataset
        self.metadata = MetaData(dataset_name=dataset, split="test")
        self.target_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def _season_index(cls, month: int) -> int:
        for season_idx, season_months in enumerate(cls.SEASON_MONTHS):
            if month in season_months:
                return season_idx
        raise ValueError(f"Unsupported month: {month}")

    def _load_historical_output_climatology(self, output_name: str) -> torch.Tensor:
        train_metadata = MetaData(dataset_name=self.dataset, split="train")
        climatology = load_historical_daily_climatology(train_metadata, output_name)
        print(f"[fig7g] {output_name} historical daily climatology samples: {climatology.shape[0]}")
        return climatology

    @staticmethod
    def _score_totals(values: torch.Tensor, valid_cells: torch.Tensor) -> tuple[float, int]:
        valid_values = values[valid_cells & torch.isfinite(values)]
        return float(valid_values.sum(dtype=torch.float64)), valid_values.numel()

    @classmethod
    def _region_mask(cls, height: int, width: int, region_key: RegionKey, device: torch.device) -> torch.Tensor:
        latitudes = torch.linspace(-90.0, 90.0, steps=height, dtype=torch.float32, device=device)
        tropical_mask = latitudes.abs() <= cls.TROPICAL_LATITUDE_LIMIT
        if region_key == "global":
            lat_mask = torch.ones_like(tropical_mask, dtype=torch.bool)
        elif region_key == "tropical":
            lat_mask = tropical_mask
        elif region_key == "extratropical":
            lat_mask = ~tropical_mask
        else:
            raise ValueError(f"Unsupported region: {region_key}")
        return lat_mask[:, None].expand(height, width)

    def _crps_components(
        self, components: dict[str, torch.Tensor], model: str,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        groundtruths = components[f"{model}_groundtruths"]
        within_week_variances = components[f"{model}_groundtruth_variances"]
        crps = components[f"{model}_crps"]
        reference_crps = components[f"{model}_reference_crps"]
        daily_variance = groundtruths.var(dim=0, unbiased=False) + within_week_variances.mean(dim=0)
        valid_cells = (
            (daily_variance > self.MIN_GROUNDTRUTH_VARIANCE)
            & (reference_crps.mean(dim=0) > 0)
        )
        return crps, reference_crps, valid_cells


    @classmethod
    def _seasonal_skill_from_components(
        cls,
        months: list[int],
        score: torch.Tensor,
        reference_score: torch.Tensor,
        valid_cells: torch.Tensor,
    ) -> SeasonalSkillSummary:
        model_totals_by_season: list[list[tuple[float, int]]] = [[] for _ in cls.SEASON_LABELS]
        reference_totals_by_season: list[list[tuple[float, int]]] = [[] for _ in cls.SEASON_LABELS]
        for month, model_map, reference_map in zip(months, score, reference_score):
            model_total = cls._score_totals(model_map, valid_cells)
            reference_total = cls._score_totals(reference_map, valid_cells)
            if model_total[1] and reference_total[1]:
                season = cls._season_index(month)
                model_totals_by_season[season].append(model_total)
                reference_totals_by_season[season].append(reference_total)

        model_totals = tuple(np.array(totals, dtype=np.float64).reshape(-1, 2) for totals in model_totals_by_season)
        reference_totals = tuple(
            np.array(totals, dtype=np.float64).reshape(-1, 2) for totals in reference_totals_by_season
        )
        values = np.full(len(cls.SEASON_LABELS), np.nan, dtype=np.float64)
        for season, (model, reference) in enumerate(zip(model_totals, reference_totals)):
            model_sum, model_count = model.sum(axis=0)
            reference_sum, reference_count = reference.sum(axis=0)
            if reference_sum > 0.0:
                values[season] = 1.0 - (model_sum / model_count) / (reference_sum / reference_count)
        return SeasonalSkillSummary(values, model_totals, reference_totals)

    @classmethod
    def _bootstrap_significant_difference(
        cls,
        left_model: NDArray[np.float64],
        left_reference: NDArray[np.float64],
        right_model: NDArray[np.float64],
        right_reference: NDArray[np.float64],
        seed_offset: int,
    ) -> bool:
        if len(left_model) == 0 or len(right_model) == 0:
            return False

        rng = np.random.default_rng(cls.BOOTSTRAP_SEED + seed_offset)
        differences = np.full(cls.BOOTSTRAP_SAMPLES, np.nan, dtype=np.float64)
        for sample_idx in range(cls.BOOTSTRAP_SAMPLES):
            left_indices = rng.integers(low=0, high=len(left_model), size=len(left_model))
            right_indices = rng.integers(low=0, high=len(right_model), size=len(right_model))
            left_model_sum, left_model_count = left_model[left_indices].sum(axis=0)
            left_reference_sum, left_reference_count = left_reference[left_indices].sum(axis=0)
            right_model_sum, right_model_count = right_model[right_indices].sum(axis=0)
            right_reference_sum, right_reference_count = right_reference[right_indices].sum(axis=0)
            if left_reference_sum > 0.0 and right_reference_sum > 0.0:
                left_ratio = (left_model_sum / left_model_count) / (left_reference_sum / left_reference_count)
                right_ratio = (right_model_sum / right_model_count) / (right_reference_sum / right_reference_count)
                differences[sample_idx] = right_ratio - left_ratio

        differences = differences[np.isfinite(differences)]
        if differences.size == 0:
            return False
        alpha = 1.0 - cls.BOOTSTRAP_CONFIDENCE
        lower, upper = np.quantile(differences, [alpha / 2.0, 1.0 - alpha / 2.0])
        return bool(lower > 0.0 or upper < 0.0)

    @classmethod
    def _seasonal_significance(
        cls,
        left: SeasonalSkillSummary,
        right: SeasonalSkillSummary,
        seed_offset: int,
    ) -> NDArray[np.bool_]:
        return np.array([
            cls._bootstrap_significant_difference(
                left_model=left.model_totals[season],
                left_reference=left.reference_totals[season],
                right_model=right.model_totals[season],
                right_reference=right.reference_totals[season],
                seed_offset=seed_offset + season,
            )
            for season in range(len(cls.SEASON_LABELS))
        ], dtype=np.bool_)

    def collect(self, output_name: str) -> FigureSummary:
        simcast_model = next(model for model in self.models if "simcast" in model.slug.lower())
        ecmwf_model = next(model for model in self.models if "ecmwf" in model.slug.lower())
        periods = self._score_periods(
            {"simcast": simcast_model.root, "ecmwf": ecmwf_model.root},
            output_name, self.temp_dir, lambda: self._load_historical_output_climatology(output_name),
        )
        result: FigureSummary = {}
        for period_idx, (weeks, pairs, components) in enumerate(periods):
            # Assign each pair to the SimCast verification season, even when dates straddle a boundary.
            months = [
                datetime.strptime(left[1], "%Y/%m/%d").month
                for week in weeks for left, _ in pairs[week]
            ]
            summaries: dict[RegionKey, dict[str, SeasonalSkillSummary]] = {region: {} for region, _ in self.REGION_SPECS}
            for model, cache_key in ((simcast_model, "simcast"), (ecmwf_model, "ecmwf")):
                print(f"[fig7g] Weeks {weeks[0]}–{weeks[1]} {model.label}: daily scores", flush=True)
                score, reference, valid_cells = self._crps_components(components, cache_key)
                height, width = valid_cells.shape
                for region, _ in self.REGION_SPECS:
                    region_mask = self._region_mask(height, width, region, valid_cells.device)
                    summaries[region][model.slug] = self._seasonal_skill_from_components(
                        months, score, reference, valid_cells & region_mask,
                    )

            left, right = self.models
            result[weeks] = {
                region: {
                    "crpss": {slug: summary.values for slug, summary in models.items()},
                    "significant": self._seasonal_significance(
                        models[left.slug], models[right.slug],
                        seed_offset=1000 * period_idx + 100 * region_idx,
                    ),
                }
                for region_idx, (region, models) in enumerate(summaries.items(), start=1)
            }
        return result


    def _plot_metric_bars(self, ax: Axes, summary: RegionalSkillSummary) -> None:
        x = np.arange(len(self.SEASON_LABELS))
        width = 0.38
        for model_idx, model in enumerate(self.models):
            offset = (model_idx - (len(self.models) - 1) / 2.0) * width
            colors = [
                model.color if significant else self.PALE_COLORS[model.slug]
                for significant in summary["significant"]
            ]
            ax.bar(
                x + offset,
                summary["crpss"][model.slug],
                width=width,
                color=colors,
                edgecolor="#2f2f2f",
                linewidth=0.5,
            )
        ax.axhline(y=0.0, color="#606060", linestyle="--", linewidth=1.0)
        ax.set_xticks(x, self.SEASON_LABELS)
        ax.tick_params(axis="both", labelsize=self.TICK_FONT_SIZE)
        ax.grid(axis="y", linestyle="--", alpha=0.3)

    def plot(self, summary: FigureSummary) -> Path:
        fig, axs = plt.subplots(
            nrows=len(self.LEAD_WEEK_GROUPS),
            ncols=len(self.REGION_SPECS),
            figsize=(15.0, 7.0),
            sharex="col",
            sharey=True,
            squeeze=False,
        )
        fig.subplots_adjust(left=0.09, right=0.99, bottom=0.16, top=0.92, hspace=0.12, wspace=0.08)
        for row_idx, weeks in enumerate(self.LEAD_WEEK_GROUPS):
            for col_idx, (region_key, region_label) in enumerate(self.REGION_SPECS):
                ax = axs[row_idx, col_idx]
                self._plot_metric_bars(ax, summary[weeks][region_key])
                if row_idx == 0:
                    ax.set_title(region_label, fontsize=self.TITLE_FONT_SIZE)
                if col_idx == 0:
                    ax.set_ylabel(f"Weeks {weeks[0]}–{weeks[1]}\nCRPSS", fontsize=self.LABEL_FONT_SIZE)
        model_handles = [
            Patch(facecolor=model.color, edgecolor="#2f2f2f", label=model.label)
            for model in self.models
        ]
        fig.legend(
            handles=model_handles,
            frameon=False,
            fontsize=self.LEGEND_FONT_SIZE,
            ncols=len(self.models),
            loc="lower center",
            bbox_to_anchor=(0.5, 0.01),
        )

        output_path = self.target_dir.joinpath("fig7g.png")
        fig.savefig(output_path, dpi=500, bbox_inches="tight")
        plt.close(fig)
        return output_path

    def run(self) -> None:
        output_name = str(self.metadata.output_vars[0])
        summary = self.collect(output_name=output_name)
        output_path = self.plot(summary=summary)
        print(f"[fig7g] Saved seasonal CRPSS by lead time to: {output_path}")


def main() -> None:
    builder = SeasonalSkillScoreFigureBuilder(
        models=MODEL_SPECS,
        target_dir=TARGET_ROOT,
        dataset=DATASET,
    )
    builder.run()


if __name__ == "__main__":
    from argparse import ArgumentParser

    parse_config_args(ArgumentParser())
    main()


# python -m reports.fig7g
