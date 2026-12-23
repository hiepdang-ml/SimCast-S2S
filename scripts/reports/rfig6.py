"""Mirrored PIT histograms of daily forecasts, grouped by lead week and region."""

from pathlib import Path
from pickle import UnpicklingError
import sys
import tempfile
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from simcast_s2s.common.configs import MetaData, parse_config_args
from scripts.reports._daily import DailyForecastEvaluator, FileIndex
from scripts.reports._samples import (
    DATASET, MODEL_SPECS, TARGET_ROOT, ModelSpec, EnsembleQuantileBuilder,
    SampleKey, match_sample_keys_by_week,
)
from scripts.reports.helpers import forecast_tensor_source


TEMP_ROOT: Path = TARGET_ROOT / "tmp_rfig6"


class PITSampleBuilder(DailyForecastEvaluator):
    """Collect matched daily PIT samples and pool their values within each lead week."""

    LEAD_WEEK_GROUPS: tuple[tuple[int, int], ...] = ((3, 4), (5, 6))
    CACHE_VERSION: int = 1
    REGION_SPECS = (
        ("global", "Global"),
        ("tropical", "Tropical"),
        ("extratropical", "Extra-\ntropical"),
    )

    def __init__(
        self,
        models: tuple[ModelSpec, ...],
        target_dir: Path,
        temp_dir: Path,
        dataset: str,
    ) -> None:
        self.models: tuple[ModelSpec, ...] = models
        self.target_dir: Path = target_dir
        self.temp_dir: Path = temp_dir
        if dataset != "era5":
            raise ValueError(f"PIT evaluation is ERA5-only, got {dataset}")
        self.dataset: Literal["era5", "cesm2"] = dataset
        self.metadata: MetaData = MetaData(dataset_name="era5", split="test")
        self.target_dir.mkdir(parents=True, exist_ok=True)
        self.temp_dir.mkdir(parents=True, exist_ok=True)

    def _cache_metadata(self, output_name: str) -> dict[str, Any]:
        sources: dict[str, tuple[str, int]] = {}
        for model in self.models:
            directory = forecast_tensor_source(model.root / self.dataset, resolution="daily")
            sources[model.slug] = (str(directory.resolve()), directory.stat().st_mtime_ns)
        return {
            "version": self.CACHE_VERSION,
            "score_resolution": "daily",
            "dataset": self.dataset,
            "output_name": output_name,
            "forecast_weeks": sorted({week for group in self.LEAD_WEEK_GROUPS for week in group}),
            "tropical_latitude_limit": EnsembleQuantileBuilder.TROPICAL_LATITUDE_LIMIT,
            "sources": sources,
        }

    def _collect_model(
        self,
        model: ModelSpec,
        output_name: str,
        index: FileIndex,
        daily_by_week: dict[int, list[tuple[int, SampleKey]]],
    ) -> dict[str, Any]:
        n_samples = sum(len(samples) for samples in daily_by_week.values())
        quantile_maps: torch.Tensor | None = None
        selected_prefixes: list[str] = []
        sample_idx = 0
        for week, samples in daily_by_week.items():
            for day, key in tqdm(samples, desc=f"[rfig6] {model.label} Week {week}", unit="day"):
                members = index[day][key]
                predictions, groundtruth = self._load_indexed_sample(day, key, members)
                quantile_map = EnsembleQuantileBuilder.compute_quantile_map(groundtruth, predictions)
                if quantile_maps is None:
                    quantile_maps = torch.empty((n_samples, *quantile_map.shape), dtype=torch.float32)
                if quantile_map.shape != quantile_maps.shape[1:]:
                    raise ValueError(f"Inconsistent map shape for {model.label}, day {day}, {key}")
                quantile_maps[sample_idx] = quantile_map
                selected_prefixes.append(members[0][2])
                sample_idx += 1
        assert quantile_maps is not None

        # Normalize once and let the weekly slices share storage with the pooled PIT values.
        region_pit_values = EnsembleQuantileBuilder._region_pit_values(quantile_maps)
        pit_values = quantile_maps.div_(100.0).clamp_(0.0, 1.0).reshape(n_samples, -1)
        regional = {region: values.reshape(n_samples, -1) for region, values in region_pit_values.items()}
        model_info = {
            "model_label": model.label, "model_slug": model.slug, "model_color": model.color,
            "output_name": output_name,
        }
        weeks: dict[int, dict[str, Any]] = {}
        start = 0
        for week, samples in daily_by_week.items():
            end = start + len(samples)
            weeks[week] = {
                **model_info, "forecast_week": week, "n_samples": len(samples),
                "pit_values": pit_values[start:end].reshape(-1),
                "region_pit_values": {region: values[start:end].reshape(-1) for region, values in regional.items()},
            }
            start = end
        return {
            **model_info, "n_samples": n_samples, "pit_values": pit_values.reshape(-1),
            "region_pit_values": region_pit_values, "weeks": weeks, "selected_prefixes": selected_prefixes,
        }

    def collect(self, output_name: str) -> list[dict[str, Any]]:
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        metadata = self._cache_metadata(output_name)
        stats_paths = {
            model.slug: self.temp_dir / f"rfig6_{model.slug}_{output_name}_matched_daily_pit.pt"
            for model in self.models
        }
        cached: dict[str, dict[str, Any]] = {}
        for model in self.models:
            path = stats_paths[model.slug]
            if path.is_file():
                try:
                    summary = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
                    if (summary["cache_metadata"] != metadata or summary["model_slug"] != model.slug
                            or set(summary["weeks"]) != set(metadata["forecast_weeks"])):
                        raise ValueError("Daily forecast sources or PIT settings changed")
                except (AttributeError, EOFError, KeyError, OSError, RuntimeError, TypeError, UnpicklingError, ValueError) as exc:
                    print(f"[rfig6] Ignoring invalid PIT cache {path}: {exc}")
                else:
                    cached[model.slug] = summary
                    print(f"[rfig6] Reusing daily PIT summary: {path}")

        if len(cached) != len(self.models):
            self._collect_missing(output_name, stats_paths, metadata, cached)

        summaries = [cached[model.slug] for model in self.models]
        self.common_forecast_weeks(summaries)
        for summary, model in zip(summaries, self.models):
            summary.update(model_label=model.label, model_color=model.color)
            for weekly in summary["weeks"].values():
                weekly.update(model_label=model.label, model_color=model.color)
        return summaries

    def _collect_missing(
        self,
        output_name: str,
        stats_paths: dict[str, Path],
        metadata: dict[str, Any],
        cached: dict[str, dict[str, Any]],
    ) -> None:
        indices = {model.slug: self._index_member_files(model.root, output_name) for model in self.models}

        simcast_model = next(model for model in self.models if "simcast" in model.slug.lower())
        ecmwf_model = next(model for model in self.models if "ecmwf" in model.slug.lower())
        weekly_indices = {slug: self._weekly_samples(index, require_complete=slug == simcast_model.slug)
                          for slug, index in indices.items()}
        initializations = {
            slug: {week: {key: sample.initialization for key, sample in samples.items()}
                   for week, samples in weeks.items()}
            for slug, weeks in weekly_indices.items()
        }
        pairs_by_week = match_sample_keys_by_week(
            initializations[simcast_model.slug], initializations[ecmwf_model.slug],
        )
        keys_by_model = {
            simcast_model.slug: {week: [left for left, _ in pairs] for week, pairs in pairs_by_week.items()},
            ecmwf_model.slug: {week: [right for _, right in pairs] for week, pairs in pairs_by_week.items()},
        }
        for model in self.models:
            daily_by_week = {
                week: [(day, daily_key) for key in keys
                       for day, daily_key in zip(self._lead_days(week), weekly_indices[model.slug][week][key].daily_keys)]
                for week, keys in keys_by_model[model.slug].items()
            }
            index = indices[model.slug]
            selected_prefixes = [index[day][key][0][2] for samples in daily_by_week.values() for day, key in samples]
            if model.slug in cached and cached[model.slug].get("selected_prefixes") == selected_prefixes:
                continue
            summary = self._collect_model(model, output_name, index, daily_by_week)
            summary["cache_metadata"] = metadata
            path = stats_paths[model.slug]
            with tempfile.NamedTemporaryFile(dir=self.temp_dir, suffix=".pt", delete=False) as tmp:
                temp_path = Path(tmp.name)
            try:
                torch.save(summary, temp_path)
                temp_path.replace(path)
            finally:
                temp_path.unlink(missing_ok=True)
            del summary
            cached[model.slug] = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            print(f"[rfig6] Saved {model.label} daily PIT stats to: {path}")

    @staticmethod
    def _pit_histogram_ratio(pit_percentiles: np.ndarray, n_bins: int) -> tuple[np.ndarray, np.ndarray, float]:
        counts, edges = np.histogram(pit_percentiles, bins=n_bins, range=(0.0, 100.0))
        expected_count = counts.sum() / float(n_bins)
        if expected_count == 0.0:
            return np.zeros_like(counts, dtype=np.float64), edges, float("nan")
        ratio = counts.astype(np.float64) / expected_count
        probabilities = counts.astype(np.float64) / float(counts.sum())
        expected_probability = 1.0 / float(n_bins)
        chi2_distance = float(np.sum((probabilities - expected_probability) ** 2 / expected_probability))
        return ratio, edges, chi2_distance

    @staticmethod
    def common_forecast_weeks(summaries: list[dict[str, Any]]) -> list[int]:
        """Validate that each plotted week has equally sized model samples."""
        weeks = sorted({week for summary in summaries for week in summary.get("weeks", {})})
        for week in weeks:
            if any(week not in summary.get("weeks", {}) for summary in summaries):
                raise ValueError(f"Week {week} is missing from a model summary")
            counts = {summary["weeks"][week]["n_samples"] for summary in summaries}
            if len(counts) != 1 or next(iter(counts)) <= 0:
                raise ValueError(f"Week {week} must have the same positive sample count for every model")
        return weeks


class WeeklyPITFigureBuilder(PITSampleBuilder):
    def plot_pit_grid(
        self, output_name: str, summaries: list[dict[str, Any]], n_bins: int = 20,
    ) -> Path:
        if n_bins <= 1:
            raise ValueError("n_bins must be greater than one")
        weeks = self.common_forecast_weeks(summaries)
        if len(weeks) != 4:
            raise ValueError(f"Expected four common forecast weeks for the grouped layout; found {weeks}")

        fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
        layout_engine = fig.get_layout_engine()
        if layout_engine is not None:
            layout_engine.set(w_pad=0.02, h_pad=0.02)
        week_centers = np.arange(len(weeks)) * 10.0
        band_height = 0.8
        band_spacing = 1.05
        region_bases = [(len(self.REGION_SPECS) - 1 - idx) * band_spacing for idx in range(len(self.REGION_SPECS))]
        for week_idx, (center, week) in enumerate(zip(week_centers, weeks)):
            for reference in (-1.0, 1.0):
                ax.vlines(
                    [center + reference] * len(region_bases),
                    region_bases,
                    [base + band_height for base in region_bases],
                    color="black",
                    linestyle="--",
                    linewidth=0.5,
                    label="Ideal" if week_idx == 0 and reference == -1.0 else "_nolegend_",
                )
            for region_idx, ((region, _), base) in enumerate(zip(self.REGION_SPECS, region_bases)):
                for summary in summaries:
                    direction = -1 if summary["model_label"] == "ECMWF-S2S" else 1
                    weekly = summary["weeks"][week]
                    values = weekly["pit_values"] if region == "global" else weekly["region_pit_values"][region]
                    ratio, edges, distance = self._pit_histogram_ratio(
                        (values.cpu().numpy() * 100.0).clip(0.0, 100.0), n_bins,
                    )
                    ax.barh(
                        base + edges[:-1] / 100.0 * band_height,
                        direction * np.minimum(ratio, 4.0), left=center,
                        height=np.diff(edges) / 100.0 * band_height,
                        align="edge", color=summary["model_color"], edgecolor="black",
                        linewidth=0.4, alpha=0.85,
                        label=summary["model_label"] if week_idx == 0 and region_idx == 0 else "_nolegend_",
                    )
                    ax.annotate(
                        rf"$\chi^2$={distance:.2f}",
                        xy=(center + direction, base + 0.05),
                        xytext=(direction * 8, 0), textcoords="offset points",
                        color=summary["model_color"], fontsize=9,
                        ha="left" if direction > 0 else "right", va="bottom",
                    )
        sorted_region_bases = sorted(region_bases)
        for lower_base, upper_base in zip(sorted_region_bases[:-1], sorted_region_bases[1:]):
            separator = (lower_base + band_height + upper_base) / 2.0
            ax.axhline(separator, color="black", linewidth=0.8)
        ax.set_xticks(week_centers)
        ax.set_xticklabels([f"Week {week}" for week in weeks])
        ax.tick_params(axis="x", labelsize=12)
        half_week_spacing = (week_centers[1] - week_centers[0]) / 2.0
        ax.set_xlim(
            week_centers[0] - half_week_spacing,
            week_centers[-1] + half_week_spacing,
        )
        percentiles = (0, 25, 50, 75, 100)
        ax.set_yticks([base + percentile / 100.0 * band_height
                      for base in region_bases for percentile in percentiles])
        ax.set_yticklabels([str(percentile) for _ in region_bases for percentile in percentiles])
        ax.tick_params(axis="y", labelsize=10)
        ax.set_ylabel("Percentile", fontsize=12)
        for (_, label), base in zip(self.REGION_SPECS, region_bases):
            ax.text(0.01, base + band_height / 2, label, transform=ax.get_yaxis_transform(), fontsize=10, ha="left", va="center")
        region_margin = (band_spacing - band_height) / 2.0
        ax.set_ylim(
            min(region_bases) - region_margin,
            max(region_bases) + band_height + region_margin,
        )
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=3, frameon=False, fontsize=11,
                  borderpad=0.0, borderaxespad=0.0)
        ax.grid(axis="x", linestyle="--", alpha=0.25)
        ax.set_axisbelow(True)
        output_path = self.target_dir / "rfig6.png"
        fig.savefig(output_path, dpi=500, bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)
        return output_path

    def run(self) -> None:
        for output_name in self.metadata.output_vars:
            summaries = self.collect(output_name=output_name)
            output_path = self.plot_pit_grid(output_name, summaries)
            print(f"[rfig6] Saved: {output_path}")


def main() -> None:
    builder = WeeklyPITFigureBuilder(
        models=MODEL_SPECS, target_dir=TARGET_ROOT, temp_dir=TEMP_ROOT, dataset=DATASET,
    )
    builder.run()


if __name__ == "__main__":
    from argparse import ArgumentParser

    parse_config_args(ArgumentParser())
    main()
