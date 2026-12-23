from scripts.reports._samples import DATASET, ECMWF_ROOT, SIMCAST_ROOT, TARGET_ROOT

from pathlib import Path
from typing import Literal

import cartopy.crs as ccrs
from cartopy.mpl.geoaxes import GeoAxes
import matplotlib.pyplot as plt
import numpy as np
import torch
from simcast_s2s.common.configs import MetaData, parse_config_args
from scripts.reports._daily import DailyForecastEvaluator, load_historical_daily_climatology
from simcast_s2s.datapipeline.readers import ERA5_CoordinatesReader, ERA5_LandmaskReader
from matplotlib.colors import LinearSegmentedColormap
from tqdm import tqdm


TEMP_ROOT: Path = TARGET_ROOT / "tmp_fig7f"


class ProbabilitySkillScoreMapFigureBuilder(DailyForecastEvaluator):

    LEAD_WEEK_GROUPS: tuple[tuple[int, int], ...] = ((3, 4), (5, 6))
    MAX_COMMON_SAMPLES: int | None = None  # for testing the plot only, must set to None for full comparison
    DATA_CMAP = LinearSegmentedColormap.from_list(
        "reference_soft_blue_orange_red",
        [
            (0.00, "#2f5597"),
            (0.08, "#5379bf"),
            (0.22, "#9bb7e5"),
            (0.38, "#d6e3f6"),
            (0.50, "#f7f4ee"),
            (0.62, "#f5d8c2"),
            (0.78, "#e26f55"),
            (0.92, "#bd252c"),
            (1.00, "#7f0d21"),
        ],
    )
    DATA_CMAP.set_bad(color="#000000", alpha=0.0)
    DATA_VMIN: float = -0.4
    DATA_VMAX: float = 0.4
    DIFF_VMIN: float = -0.2
    DIFF_VMAX: float = 0.2
    MIN_GROUNDTRUTH_VARIANCE: float = 5e-5 # 5e-6
    BOOTSTRAP_SAMPLES: int = 100
    BOOTSTRAP_CONFIDENCE: float = 0.975
    BOOTSTRAP_SEED: int = 7341
    STIPPLE_STRIDE: int = 4
    TITLE_FONT_SIZE: int = 20
    ROW_LABEL_FONT_SIZE: int = 20
    COLORBAR_LABEL_FONT_SIZE: int = 15
    COLORBAR_TICK_FONT_SIZE: int = 15

    def __init__(self, simcast_root: Path, ecmwf_root: Path, target_dir: Path, temp_dir: Path) -> None:
        if not simcast_root.exists():
            raise FileNotFoundError(f"SimCast-S2S root directory does not exist: {simcast_root}")
        if not ecmwf_root.exists():
            raise FileNotFoundError(f"ECMWF-S2S root directory does not exist: {ecmwf_root}")
        self.dataset: Literal["cesm2", "era5"] = DATASET
        self.simcast_root: Path = simcast_root
        self.ecmwf_root: Path = ecmwf_root
        self.target_dir: Path = target_dir
        self.temp_dir: Path = temp_dir
        self.target_dir.mkdir(parents=True, exist_ok=True)
        self.temp_dir.mkdir(parents=True, exist_ok=True)

    def _load_historical_output_climatology(self) -> torch.Tensor:
        train_metadata = MetaData(dataset_name=self.dataset, split="train")
        climatology = load_historical_daily_climatology(train_metadata, train_metadata.output_vars[0])
        print(f"[fig7f] Historical daily climatology samples: {climatology.shape[0]}")
        return climatology

    @classmethod
    def _crpss_from_components(
        cls,
        crps: torch.Tensor,
        reference_crps: torch.Tensor,
        groundtruth_variance: torch.Tensor,
    ) -> torch.Tensor:
        mean_crps = crps.mean(dim=0)
        mean_reference_crps = reference_crps.mean(dim=0)
        skill = 1.0 - mean_crps / mean_reference_crps
        valid_cells = (
            (groundtruth_variance > cls.MIN_GROUNDTRUTH_VARIANCE)
            & (mean_reference_crps > 0)
        )
        return torch.where(valid_cells, skill, torch.full_like(skill, torch.nan))

    @staticmethod
    def _bss_from_components(
        brier_score: torch.Tensor,
        reference_brier_score: torch.Tensor,
        valid_cells: torch.Tensor,
    ) -> torch.Tensor:
        mean_brier_score = brier_score.mean(dim=0)
        mean_reference_score = reference_brier_score.mean(dim=0)
        valid_cells = valid_cells & (mean_reference_score > 0)
        skill = 1.0 - mean_brier_score / mean_reference_score
        return torch.where(valid_cells, skill, torch.full_like(skill, torch.nan))

    @classmethod
    def _bootstrap_positive_skill_mask(
        cls,
        score: torch.Tensor,
        reference_score: torch.Tensor,
        valid_cells: torch.Tensor,
        description: str,
    ) -> torch.Tensor:
        n_samples = score.shape[0]
        generator = torch.Generator(device=score.device).manual_seed(cls.BOOTSTRAP_SEED)
        positive_counts = torch.zeros_like(valid_cells, dtype=torch.int32)
        for _ in tqdm(range(cls.BOOTSTRAP_SAMPLES), desc=description, unit="sample"):
            sample_indices = torch.randint(
                low=0,
                high=n_samples,
                size=(n_samples,),
                device=score.device,
                generator=generator,
            )
            boot_score = score.index_select(dim=0, index=sample_indices).mean(dim=0)
            boot_reference_score = reference_score.index_select(dim=0, index=sample_indices).mean(dim=0)
            boot_skill = 1.0 - boot_score / boot_reference_score
            positive_counts += (valid_cells & (boot_reference_score > 0) & (boot_skill > 0)).to(dtype=torch.int32)
        return valid_cells & ((positive_counts.to(dtype=torch.float32) / cls.BOOTSTRAP_SAMPLES) >= cls.BOOTSTRAP_CONFIDENCE)

    @classmethod
    def _bootstrap_positive_difference_mask(
        cls,
        left_score: torch.Tensor,
        left_reference_score: torch.Tensor,
        right_score: torch.Tensor,
        right_reference_score: torch.Tensor,
        valid_cells: torch.Tensor,
        description: str,
    ) -> torch.Tensor:
        assert left_score.shape == right_score.shape
        n_samples = left_score.shape[0]
        generator = torch.Generator(device=left_score.device).manual_seed(cls.BOOTSTRAP_SEED)
        positive_counts = torch.zeros_like(valid_cells, dtype=torch.int32)
        for _ in tqdm(range(cls.BOOTSTRAP_SAMPLES), desc=description, unit="sample"):
            sample_indices = torch.randint(
                low=0,
                high=n_samples,
                size=(n_samples,),
                device=left_score.device,
                generator=generator,
            )
            left_boot_score = left_score.index_select(dim=0, index=sample_indices).mean(dim=0)
            left_boot_reference_score = left_reference_score.index_select(dim=0, index=sample_indices).mean(dim=0)
            right_boot_score = right_score.index_select(dim=0, index=sample_indices).mean(dim=0)
            right_boot_reference_score = right_reference_score.index_select(dim=0, index=sample_indices).mean(dim=0)
            left_skill = 1.0 - left_boot_score / left_boot_reference_score
            right_skill = 1.0 - right_boot_score / right_boot_reference_score
            positive_counts += (
                valid_cells
                & (left_boot_reference_score > 0)
                & (right_boot_reference_score > 0)
                & ((left_skill - right_skill) > 0)
            ).to(dtype=torch.int32)
        return valid_cells & ((positive_counts.to(dtype=torch.float32) / cls.BOOTSTRAP_SAMPLES) >= cls.BOOTSTRAP_CONFIDENCE)

    @classmethod
    def _bootstrap_positive_unpaired_difference_mask(
        cls,
        left_score: torch.Tensor,
        left_reference_score: torch.Tensor,
        left_valid_cells: torch.Tensor,
        right_score: torch.Tensor,
        right_reference_score: torch.Tensor,
        right_valid_cells: torch.Tensor,
        description: str,
    ) -> torch.Tensor:
        left_n_samples = left_score.shape[0]
        right_n_samples = right_score.shape[0]
        valid_cells = left_valid_cells & right_valid_cells
        left_generator = torch.Generator(device=left_score.device).manual_seed(cls.BOOTSTRAP_SEED)
        right_generator = torch.Generator(device=right_score.device).manual_seed(cls.BOOTSTRAP_SEED + 1)
        positive_counts = torch.zeros_like(valid_cells, dtype=torch.int32)
        for _ in tqdm(range(cls.BOOTSTRAP_SAMPLES), desc=description, unit="sample"):
            left_sample_indices = torch.randint(
                low=0,
                high=left_n_samples,
                size=(left_n_samples,),
                device=left_score.device,
                generator=left_generator,
            )
            right_sample_indices = torch.randint(
                low=0,
                high=right_n_samples,
                size=(right_n_samples,),
                device=right_score.device,
                generator=right_generator,
            )
            left_boot_score = left_score.index_select(dim=0, index=left_sample_indices).mean(dim=0)
            left_boot_reference_score = left_reference_score.index_select(dim=0, index=left_sample_indices).mean(dim=0)
            right_boot_score = right_score.index_select(dim=0, index=right_sample_indices).mean(dim=0)
            right_boot_reference_score = right_reference_score.index_select(dim=0, index=right_sample_indices).mean(dim=0)
            left_skill = 1.0 - left_boot_score / left_boot_reference_score
            right_skill = 1.0 - right_boot_score / right_boot_reference_score
            positive_counts += (
                valid_cells
                & (left_boot_reference_score > 0)
                & (right_boot_reference_score > 0)
                & ((left_skill - right_skill) > 0)
            ).to(dtype=torch.int32)
        return valid_cells & ((positive_counts.to(dtype=torch.float32) / cls.BOOTSTRAP_SAMPLES) >= cls.BOOTSTRAP_CONFIDENCE)

    def _cache_path(self, weeks: tuple[int, int]) -> Path:
        return self._score_cache_path(self.temp_dir, weeks)

    def _prompt_cache_reuse(self) -> bool:
        if not any(self._cache_path(weeks).exists() for weeks in self.LEAD_WEEK_GROUPS):
            return True
        while True:
            try:
                answer = input(
                    "[fig7f] Reuse Gaussian score caches [yes] or recreate them [no]? "
                ).strip().lower()
            except EOFError:
                return True
            if answer in {"yes", "y", ""}:
                return True
            if answer in {"no", "n"}:
                return False
            print("[fig7f] Please enter yes or no.")

    def collect(self) -> dict[tuple[int, int], dict[str, torch.Tensor]]:
        output_name = MetaData(dataset_name=self.dataset, split="train").output_vars[0]
        periods = self._score_periods(
            {"simcast": self.simcast_root, "ecmwf": self.ecmwf_root},
            output_name, self.temp_dir, self._load_historical_output_climatology,
            reuse_cache=self._prompt_cache_reuse(),
        )
        return {
            weeks: self._maps_from_components(components, weeks)
            for weeks, _, components in periods
        }


    def _selected_component_indices(self, sample_weeks: torch.Tensor) -> torch.Tensor:
        selected: list[torch.Tensor] = []
        for week in torch.unique(sample_weeks, sorted=True):
            indices = torch.nonzero(sample_weeks == week, as_tuple=False).flatten()
            if self.MAX_COMMON_SAMPLES is not None:
                indices = indices[:self.MAX_COMMON_SAMPLES]
            selected.append(indices)
        if not selected:
            raise ValueError("No cached samples available for fig7f")
        return torch.cat(selected)

    def _maps_from_components(
        self,
        components: dict[str, torch.Tensor],
        weeks: tuple[int, int],
    ) -> dict[str, torch.Tensor]:
        period_label = f"Weeks {weeks[0]}-{weeks[1]}"
        indices = self._selected_component_indices(components["sample_weeks"])
        selected_weeks = components["sample_weeks"].index_select(0, indices)
        counts = {int(week): int((selected_weeks == week).sum()) * 7 for week in torch.unique(selected_weeks)}
        print(
            f"[fig7f] {period_label}; selected daily samples={counts}; "
            f"bootstrap samples={self.BOOTSTRAP_SAMPLES}"
        )

        def selected(name: str) -> torch.Tensor:
            return components[name].index_select(0, indices)

        simcast_groundtruths = selected("simcast_groundtruths")
        ecmwf_groundtruths = selected("ecmwf_groundtruths")
        simcast_crps_values = selected("simcast_crps")
        ecmwf_crps_values = selected("ecmwf_crps")
        simcast_reference_crps_values = selected("simcast_reference_crps")
        ecmwf_reference_crps_values = selected("ecmwf_reference_crps")
        simcast_bs = selected("simcast_bs")
        ecmwf_bs = selected("ecmwf_bs")
        simcast_reference_bs = selected("simcast_reference_bs")
        ecmwf_reference_bs = selected("ecmwf_reference_bs")
        simcast_extreme_observations = selected("simcast_extreme_observations")
        ecmwf_extreme_observations = selected("ecmwf_extreme_observations")

        simcast_crpss = self._crpss_from_components(
            simcast_crps_values, simcast_reference_crps_values,
            simcast_groundtruths.var(dim=0, unbiased=False)
            + selected("simcast_groundtruth_variances").mean(dim=0),
        )
        ecmwf_crpss = self._crpss_from_components(
            ecmwf_crps_values, ecmwf_reference_crps_values,
            ecmwf_groundtruths.var(dim=0, unbiased=False)
            + selected("ecmwf_groundtruth_variances").mean(dim=0),
        )
        reference_means = torch.stack((
            simcast_reference_crps_values.mean(dim=0),
            ecmwf_reference_crps_values.mean(dim=0),
        ))
        crpss_valid = (
            torch.isfinite(simcast_crpss)
            & torch.isfinite(ecmwf_crpss)
            & (torch.isfinite(reference_means) & (reference_means > 0)).all(dim=0)
        )
        simcast_crpss = simcast_crpss.masked_fill(~crpss_valid, torch.nan)
        ecmwf_crpss = ecmwf_crpss.masked_fill(~crpss_valid, torch.nan)
        simcast_event_frequency = simcast_extreme_observations.mean(dim=0)
        ecmwf_event_frequency = ecmwf_extreme_observations.mean(dim=0)
        simcast_bss_valid = (simcast_event_frequency > 0) & (simcast_event_frequency < 1)
        ecmwf_bss_valid = (ecmwf_event_frequency > 0) & (ecmwf_event_frequency < 1)
        simcast_bss = self._bss_from_components(
            simcast_bs, simcast_reference_bs, simcast_bss_valid,
        )
        ecmwf_bss = self._bss_from_components(
            ecmwf_bs, ecmwf_reference_bs, ecmwf_bss_valid,
        )
        simcast_crpss_significant = torch.zeros_like(simcast_crpss, dtype=torch.bool)
        ecmwf_crpss_significant = torch.zeros_like(ecmwf_crpss, dtype=torch.bool)
        crpss_diff_significant = self._bootstrap_positive_difference_mask(
            left_score=simcast_crps_values,
            left_reference_score=simcast_reference_crps_values,
            right_score=ecmwf_crps_values,
            right_reference_score=ecmwf_reference_crps_values,
            valid_cells=crpss_valid,
            description=f"{period_label} CRPSS difference",
        )
        simcast_bss_significant = torch.zeros_like(simcast_bss, dtype=torch.bool)
        ecmwf_bss_significant = torch.zeros_like(ecmwf_bss, dtype=torch.bool)
        bss_diff_significant = self._bootstrap_positive_difference_mask(
            left_score=simcast_bs,
            left_reference_score=simcast_reference_bs,
            right_score=ecmwf_bs,
            right_reference_score=ecmwf_reference_bs,
            valid_cells=torch.isfinite(simcast_bss) & torch.isfinite(ecmwf_bss),
            description=f"{period_label} BSS difference",
        )
        return {
            "crpss_ecmwf": ecmwf_crpss,
            "crpss_simcast": simcast_crpss,
            "crpss_diff": simcast_crpss - ecmwf_crpss,
            "crpss_ecmwf_significant": ecmwf_crpss_significant,
            "crpss_simcast_significant": simcast_crpss_significant,
            "crpss_diff_significant": crpss_diff_significant,
            "bss_ecmwf": ecmwf_bss,
            "bss_simcast": simcast_bss,
            "bss_diff": simcast_bss - ecmwf_bss,
            "bss_ecmwf_significant": ecmwf_bss_significant,
            "bss_simcast_significant": simcast_bss_significant,
            "bss_diff_significant": bss_diff_significant,
        }

    @staticmethod
    def _landmask_context(height: int, width: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        landmask = ERA5_LandmaskReader(resolution=(height, width)).tensor.cpu().numpy()
        latitudes, longitudes = (
            coord.cpu().numpy()
            for coord in ERA5_CoordinatesReader(resolution=(height, width)).tensors
        )
        return landmask, latitudes, longitudes

    def plot(self, maps_by_period: dict[tuple[int, int], dict[str, torch.Tensor]]) -> Path:
        first_map = maps_by_period[self.LEAD_WEEK_GROUPS[0]]["crpss_ecmwf"]
        height, width = first_map.shape
        landmask, latitudes, longitudes = self._landmask_context(height=height, width=width)

        fig = plt.figure(figsize=(16.2, 12.2))
        gs = fig.add_gridspec(
            nrows=5,
            ncols=3,
            height_ratios=[1.0, 1.0, 1.0, 1.0, 0.055],
            hspace=0.0,
            wspace=0.08,
        )
        central_longitude: int = int((longitudes.min() + longitudes.max()) / 2)
        projection = ccrs.Robinson(central_longitude=central_longitude)
        data_crs = ccrs.PlateCarree()
        longitude_grid, latitude_grid = np.meshgrid(longitudes, latitudes)
        titles = ["ECMWF-S2S", "SimCast-S2S", "SimCast-S2S - ECMWF-S2S"]
        row_specs = (
            ((3, 4), "crpss", "CRPSS\nWeeks 3-4"),
            ((5, 6), "crpss", "CRPSS\nWeeks 5-6"),
            ((3, 4), "bss", "BSS\nWeeks 3-4"),
            ((5, 6), "bss", "BSS\nWeeks 5-6"),
        )
        column_keys = ("ecmwf", "simcast", "diff")
        data_levels = np.linspace(self.DATA_VMIN, self.DATA_VMAX, 65)
        diff_levels = np.linspace(self.DIFF_VMIN, self.DIFF_VMAX, 65)
        data_mappable = None
        diff_mappable = None

        for row_idx, (weeks, row_key, row_label) in enumerate(row_specs):
            maps = maps_by_period[weeks]
            for col_idx, column_key in enumerate(column_keys):
                ax = fig.add_subplot(gs[row_idx, col_idx], projection=projection)
                key = f"{row_key}_{column_key}"
                frame = maps[key].cpu().numpy()
                if column_key == "diff":
                    im = ax.contourf(
                        longitude_grid,
                        latitude_grid,
                        frame,
                        levels=diff_levels,
                        cmap=self.DATA_CMAP,
                        extend="both",
                        transform=data_crs,
                        transform_first=True,
                    )
                    diff_mappable = im
                else:
                    im = ax.contourf(
                        longitude_grid,
                        latitude_grid,
                        frame,
                        levels=data_levels,
                        cmap=self.DATA_CMAP,
                        extend="both",
                        transform=data_crs,
                        transform_first=True,
                    )
                    data_mappable = im
                stipple_mask = maps[f"{key}_significant"].cpu().numpy().astype(bool)
                stipple_lons, stipple_lats = np.meshgrid(
                    longitudes[::self.STIPPLE_STRIDE],
                    latitudes[::self.STIPPLE_STRIDE],
                )
                stipple_points = stipple_mask[::self.STIPPLE_STRIDE, ::self.STIPPLE_STRIDE]
                ax.scatter(
                    stipple_lons[stipple_points],
                    stipple_lats[stipple_points],
                    s=2,
                    c="#4b3621",
                    marker=".",
                    linewidths=0.8,
                    transform=data_crs,
                )
                ax.contour(
                    longitude_grid,
                    latitude_grid,
                    landmask,
                    levels=[0.5],
                    colors="#6f6f6f",
                    linewidths=0.45,
                    transform=data_crs,
                    transform_first=True,
                )
                assert isinstance(ax, GeoAxes)
                ax.set_global()
                if row_idx == 0:
                    ax.set_title(titles[col_idx], fontsize=self.TITLE_FONT_SIZE, pad=12.0)
                if col_idx == 0:
                    ax.annotate(
                        text=row_label,
                        xy=(-0.08, 0.5),
                        xycoords=ax.transAxes,
                        rotation=90,
                        va="center",
                        ha="center",
                        fontsize=self.ROW_LABEL_FONT_SIZE,
                    )
                ax.set_xticks([])
                ax.set_yticks([])

        cax_data = fig.add_subplot(gs[4, :2])
        cax_diff = fig.add_subplot(gs[4, 2])
        for cax, width_scale in ((cax_data, 0.96), (cax_diff, 0.9)):
            pos = cax.get_position()
            new_width = pos.width * width_scale
            cax.set_position((pos.x0 + (pos.width - new_width) / 2.0, pos.y0, new_width, pos.height))

        assert data_mappable is not None and diff_mappable is not None
        cbar_data = fig.colorbar(data_mappable, cax=cax_data, orientation="horizontal")
        cbar_data.set_label("Skill Score", fontsize=self.COLORBAR_LABEL_FONT_SIZE, labelpad=8.0)
        cbar_data.set_ticks(np.linspace(self.DATA_VMIN, self.DATA_VMAX, 9).tolist())
        cbar_data.ax.tick_params(labelsize=self.COLORBAR_TICK_FONT_SIZE)
        cbar_diff = fig.colorbar(diff_mappable, cax=cax_diff, orientation="horizontal")
        cbar_diff.set_label("Difference", fontsize=self.COLORBAR_LABEL_FONT_SIZE, labelpad=8.0)
        cbar_diff.set_ticks(np.linspace(self.DIFF_VMIN, self.DIFF_VMAX, 5).tolist())
        cbar_diff.ax.tick_params(labelsize=self.COLORBAR_TICK_FONT_SIZE)

        self.target_dir.mkdir(parents=True, exist_ok=True)
        output_path = self.target_dir / "fig7f.png"
        fig.savefig(output_path, dpi=800, bbox_inches="tight")
        plt.close(fig)
        return output_path

    def run(self) -> Path:
        return self.plot(maps_by_period=self.collect())


def main() -> None:
    builder = ProbabilitySkillScoreMapFigureBuilder(
        simcast_root=SIMCAST_ROOT,
        ecmwf_root=ECMWF_ROOT,
        target_dir=TARGET_ROOT,
        temp_dir=TEMP_ROOT,
    )
    output_path = builder.run()
    print(f"[fig7f] Saved: {output_path}")


if __name__ == "__main__":
    from argparse import ArgumentParser

    parse_config_args(ArgumentParser())
    main()


# python -m scripts.reports.fig7f
