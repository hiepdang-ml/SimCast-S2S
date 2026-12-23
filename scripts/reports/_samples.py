"""Shared sample alignment, PIT evaluation, and report configuration."""

from collections.abc import Iterable, Mapping
from datetime import date
from pathlib import Path
from typing import Any, TypeVar
from dataclasses import dataclass
from functools import cached_property
import re
import shutil

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment

from simcast_s2s.common.configs import DatasetName, MetaData
from scripts.reports.helpers import forecast_tensor_source

RESULTS_ROOT: Path = Path("/scratch/zgp2ps/s2s_results")
TARGET_ROOT: Path = RESULTS_ROOT / "reports"
DATASET: DatasetName = "era5"

@dataclass(frozen=True)
class ModelSpec:
    label: str
    slug: str
    root: Path
    color: str

MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        label="SimCast-S2S",
        slug="simcast_s2s",
        root=RESULTS_ROOT.joinpath("train_cesm2/diffusion_v5.2/nsteps100/"),
        color="#3b6e8f",
    ),
    ModelSpec(
        label="ECMWF-S2S",
        slug="ecmwf_s2s",
        root=RESULTS_ROOT.joinpath("ecmwfs2s"),
        color="#c44e52",
    ),
)
MODEL_ROOTS: dict[str, Path] = {model.slug: model.root for model in MODEL_SPECS}
SIMCAST_ROOT: Path = MODEL_ROOTS["simcast_s2s"]
ECMWF_ROOT: Path = MODEL_ROOTS["ecmwf_s2s"]

SampleKey = tuple[str, str, str]
MatchedSample = tuple[SampleKey, SampleKey]
WeekKey = TypeVar("WeekKey", bound=int | None)


def sample_key(payload: Mapping[str, Any]) -> SampleKey:
    """Match the output variable and verification window, never model filenames."""
    return (
        str(payload["output_name"]),
        str(payload["out_startdate"]),
        str(payload["out_enddate"]),
    )


def common_sample_keys(samples_by_model: Mapping[str, Iterable[SampleKey]]) -> list[SampleKey]:
    """Return the full, ordered intersection or fail rather than compare disjoint sets."""
    if not samples_by_model:
        raise ValueError("No models supplied for sample alignment")
    common = set.intersection(*(set(samples) for samples in samples_by_model.values()))
    if not common:
        counts = ", ".join(f"{name}" for name in samples_by_model)
        raise ValueError(f"No common test samples across: {counts}")
    return sorted(common)


def _verification_ordinals(keys: list[SampleKey]) -> NDArray[np.int64]:
    return np.array([
        [date.fromisoformat(value.replace("/", "-")).toordinal() for value in key[1:]]
        for key in keys
    ], dtype=np.int64)


def _report_date_offsets(pairs: list[MatchedSample]) -> None:
    offsets: NDArray[np.int64] = np.abs(
        _verification_ordinals([left for left, _ in pairs])
        - _verification_ordinals([right for _, right in pairs])
    )
    print(
        f"[sample matching] {len(pairs)} pairs; absolute date offsets (days), "
        f"start median={np.median(offsets[:, 0]):.1f}, max={offsets[:, 0].max()}; "
        f"end median={np.median(offsets[:, 1]):.1f}, max={offsets[:, 1].max()}"
    )


def match_sample_keys(
    simcast_keys: Iterable[SampleKey],
    ecmwf_keys: Iterable[SampleKey],
) -> list[MatchedSample]:
    """Keep every unique SimCast window and minimize total date offset without replacement.

    Call with samples from the same forecast lead. Output variables are matched
    independently, and each model retains its own verification window.
    """
    simcast: list[SampleKey] = sorted(set(simcast_keys))
    ecmwf: list[SampleKey] = sorted(set(ecmwf_keys))
    if not simcast:
        raise ValueError("No SimCast samples supplied for temporal matching")
    pairs: list[MatchedSample] = []
    for variable in sorted({key[0] for key in simcast}):
        left: list[SampleKey] = [key for key in simcast if key[0] == variable]
        right: list[SampleKey] = [key for key in ecmwf if key[0] == variable]
        if len(right) < len(left):
            raise ValueError(
                f"Insufficient ECMWF samples for {variable}: need {len(left)}, found {len(right)}"
            )
        # Consider both endpoints, including calendars with a skipped leap day.
        offsets: NDArray[np.int64] = np.abs(
            _verification_ordinals(left)[:, None, :] - _verification_ordinals(right)[None, :, :]
        ).sum(axis=2)
        # Break ties in total offset by preferring smaller individual offsets.
        scale: float = float(max(int(offsets.max()), 1))
        costs: NDArray[np.float64] = offsets.astype(np.float64) + (offsets / scale) ** 2 / (len(left) + 1)
        row_indices, column_indices = linear_sum_assignment(costs)
        pairs.extend((left[int(i)], right[int(j)]) for i, j in zip(row_indices, column_indices))
    pairs.sort()
    _report_date_offsets(pairs)
    return pairs


def matched_sample_keys_by_model(
    samples_by_model: Mapping[str, Iterable[SampleKey]],
    ecmwf_models: Iterable[str] | None = None,
) -> dict[str, list[SampleKey]]:
    """Keep common dates among SimCast variants and date-match each ECMWF dataset."""
    temporal_models: set[str] = (set(ecmwf_models) if ecmwf_models is not None
                                 else {name for name in samples_by_model if "ecmwf" in name.lower()})
    reference_models: dict[str, Iterable[SampleKey]] = {
        name: keys for name, keys in samples_by_model.items() if name not in temporal_models
    }
    if not reference_models:
        common: list[SampleKey] = common_sample_keys(samples_by_model)
        return {name: common for name in samples_by_model}
    reference_keys: list[SampleKey] = common_sample_keys(reference_models)
    return {
        name: [right for _, right in match_sample_keys(reference_keys, keys)]
        if name in temporal_models else reference_keys
        for name, keys in samples_by_model.items()
    }


def forecast_initialization(prefix: str) -> str | None:
    """Read the input-date window shared by the forecast's lead periods."""
    match: re.Match[str] | None = re.search(r"_(\d{16})_\d{16}_(?:week|day)\d+$", prefix)
    return match.group(1) if match else None


def match_sample_keys_by_week(
    simcast_by_week: Mapping[WeekKey, Mapping[SampleKey, str | None]],
    ecmwf_by_week: Mapping[WeekKey, Mapping[SampleKey, str | None]],
) -> dict[WeekKey, list[MatchedSample]]:
    """Reuse initialization pairs across leads with the same forecast coverage.

    Older files without initialization metadata or different lead coverage
    are matched within each lead so every available SimCast case is retained.
    """
    weeks: list[WeekKey] = sorted(simcast_by_week, key=lambda week: -1 if week is None else week)
    if not weeks:
        raise ValueError("No SimCast forecast weeks supplied for temporal matching")
    missing: list[WeekKey] = [week for week in weeks if not ecmwf_by_week.get(week)]
    if missing:
        raise ValueError(f"ECMWF samples missing for SimCast forecast weeks: {missing}")

    def by_initialization(
        index: Mapping[WeekKey, Mapping[SampleKey, str | None]],
    ) -> dict[WeekKey, dict[tuple[str, str | None], SampleKey]]:
        return {week: {(key[0], init): key for key, init in index[week].items()} for week in weeks}

    reference_week: WeekKey = weeks[0]
    simcast_runs = by_initialization(simcast_by_week)
    ecmwf_runs = by_initialization(ecmwf_by_week)
    same_coverage: bool = all(
        len(runs[week]) == len(index[week])
        and all(init is not None for _, init in runs[week])
        and runs[week].keys() == runs[reference_week].keys()
        for runs, index in ((simcast_runs, simcast_by_week), (ecmwf_runs, ecmwf_by_week))
        for week in weeks
    )
    if not same_coverage:
        return {week: match_sample_keys(simcast_by_week[week], ecmwf_by_week[week]) for week in weeks}

    reference_pairs: list[MatchedSample] = match_sample_keys(
        simcast_by_week[reference_week], ecmwf_by_week[reference_week],
    )
    matched_runs: list[tuple[tuple[str, str | None], tuple[str, str | None]]] = [
        ((left[0], simcast_by_week[reference_week][left]), (right[0], ecmwf_by_week[reference_week][right]))
        for left, right in reference_pairs
    ]
    matches: dict[WeekKey, list[MatchedSample]] = {reference_week: reference_pairs}
    for week in weeks[1:]:
        matches[week] = sorted((simcast_runs[week][left], ecmwf_runs[week][right])
                               for left, right in matched_runs)
        _report_date_offsets(matches[week])
    return matches


def forecast_week(payload: dict[str, Any], prefix: str) -> int | None:
    """Read the lead week without guessing it from a verification date."""
    match = re.search(r"_week(\d+)$", prefix)
    filename_week = int(match.group(1)) if match else None
    value = payload.get("forecast_week", filename_week)
    if value is None:
        return None  # Legacy files can still contribute to the pooled comparison.
    week = int(value)
    if week < 1 or week != float(value):
        raise ValueError(f"Invalid forecast week {value!r} for {prefix}")
    if filename_week is not None and week != filename_week:
        raise ValueError(f"Forecast week disagrees with filename for {prefix}")
    return week


class EnsembleQuantileBuilder:

    _MEMBER_PATTERN = re.compile(r"^(?P<prefix>.+)_ens_(?P<member>\d{4})\.pt$")
    TROPICAL_LATITUDE_LIMIT: float = 25.0

    def __init__(
        self,
        model: ModelSpec,
        output_name: str,
        target_dir: Path,
    ) -> None:
        self.model: ModelSpec = model
        self.output_name: str = output_name
        self.source_dir: Path = forecast_tensor_source(model.root / DATASET)
        self.target_dir: Path = target_dir
        self.target_dir.mkdir(parents=True, exist_ok=True)

    @cached_property
    def _ensemble_groups(self) -> dict[str, list[Path]]:
        if not self.source_dir.exists():
            raise FileNotFoundError(f"Missing tensor directory: {self.source_dir}")

        groups: dict[str, list[Path]] = {}
        for path in sorted(self.source_dir.glob("*_ens_*.pt")):
            if path.name.endswith("_ens_aggregate.pt"):
                continue
            match: re.Match | None = self._MEMBER_PATTERN.match(path.name)
            if match is None:
                continue
            prefix: str = match.group("prefix")
            if f"_{self.output_name}_" not in prefix:
                continue
            groups.setdefault(prefix, []).append(path)

        for prefix in groups:
            groups[prefix].sort(key=lambda x: x.name)
        if not groups:
            raise FileNotFoundError(f"No ensemble member files found for {self.model.label} {self.output_name}")
        return groups

    @staticmethod
    def compute_quantile_map(
        groundtruth: torch.Tensor,
        member_predictions: torch.Tensor,
    ) -> torch.Tensor:
        assert groundtruth.ndim == 2
        assert member_predictions.ndim == 3
        assert groundtruth.shape == member_predictions.shape[1:]
        n_members, H, W = member_predictions.shape
        if n_members == 1:
            return torch.full_like(groundtruth, fill_value=50.0, dtype=torch.float32)

        sorted_members: torch.Tensor = member_predictions.sort(dim=0).values
        sorted_members_flat: torch.Tensor = sorted_members.permute(1, 2, 0).reshape(H * W, n_members).contiguous()
        groundtruth_flat: torch.Tensor = groundtruth.reshape(H * W, 1).contiguous()
        lower_idx: torch.Tensor = torch.searchsorted(
            sorted_sequence=sorted_members_flat,
            input=groundtruth_flat,
            right=True,
        ).squeeze(dim=-1).to(dtype=torch.long)

        below_mask: torch.Tensor = lower_idx == 0
        above_mask: torch.Tensor = lower_idx == n_members

        lower_idx = lower_idx.clamp(min=1, max=n_members - 1)
        left_index: torch.Tensor = lower_idx - 1
        right_index: torch.Tensor = lower_idx

        left_value: torch.Tensor = torch.gather(
            sorted_members_flat, dim=1, index=left_index.unsqueeze(dim=1)
        ).squeeze(dim=1)
        right_value: torch.Tensor = torch.gather(
            sorted_members_flat, dim=1, index=right_index.unsqueeze(dim=1)
        ).squeeze(dim=1)

        denom: torch.Tensor = right_value - left_value
        same_value_mask: torch.Tensor = denom == 0
        truth_values: torch.Tensor = groundtruth_flat.squeeze(dim=1)
        frac: torch.Tensor = torch.zeros_like(truth_values, dtype=torch.float32)
        frac[~same_value_mask] = (
            (truth_values[~same_value_mask] - left_value[~same_value_mask]) / denom[~same_value_mask]
        ).to(dtype=torch.float32)
        frac = frac.clamp(min=0.0, max=1.0)

        rank: torch.Tensor = left_index.to(dtype=torch.float32) + frac
        if same_value_mask.any():
            equal_to_truth: torch.Tensor = sorted_members_flat == groundtruth_flat
            first_equal: torch.Tensor = equal_to_truth.to(dtype=torch.int64).argmax(dim=1)
            last_equal: torch.Tensor = (
                n_members - 1
            ) - equal_to_truth.flip(dims=(1,)).to(dtype=torch.int64).argmax(dim=1)
            rank[same_value_mask] = (
                (first_equal[same_value_mask] + last_equal[same_value_mask]).to(dtype=torch.float32)
            ) / 2.0

        rank[below_mask] = 0.0
        rank[above_mask] = float(n_members - 1)
        quantile_map: torch.Tensor = (rank / float(n_members - 1) * 100.0).reshape(H, W)
        return quantile_map

    def _quantile_path(self, prefix: str) -> Path:
        return self.target_dir.joinpath(f"fig4a_{self.model.slug}_{prefix}_quantile.pt")

    def build_one(self, prefix: str, member_paths: list[Path]) -> None:
        if self._quantile_path(prefix).is_file():
            return
        assert len(member_paths) > 0
        predictions: list[torch.Tensor] = []
        groundtruth: torch.Tensor | None = None
        last_object: dict[str, Any] | None = None
        for path in member_paths:
            obj: dict[str, Any] = torch.load(path, map_location="cpu")
            last_object = obj
            if groundtruth is None:
                groundtruth = torch.as_tensor(obj["groundtruth"], dtype=torch.float32)
            predictions.append(torch.as_tensor(obj["prediction"], dtype=torch.float32))

        assert groundtruth is not None
        assert last_object is not None
        prediction_stack: torch.Tensor = torch.stack(predictions, dim=0)
        quantile_map: torch.Tensor = self.compute_quantile_map(
            groundtruth=groundtruth,
            member_predictions=prediction_stack,
        )
        result_object: dict[str, Any] = {
            "prefix": prefix,
            "model_label": self.model.label,
            "model_slug": self.model.slug,
            "model_root": self.model.root.as_posix(),
            "model_color": self.model.color,
            "dataset": DATASET,
            "quantile_map": quantile_map,
            "output_name": last_object["output_name"],
            "sim_id": last_object["sim_id"],
            "in_startdate": last_object["in_startdate"],
            "in_enddate": last_object["in_enddate"],
            "out_startdate": last_object["out_startdate"],
            "out_enddate": last_object["out_enddate"],
            "forecast_week": forecast_week(last_object, prefix),
        }
        torch.save(obj=result_object, f=self._quantile_path(prefix=prefix))

    def build_quantile_maps(self, selected_prefixes: list[str] | None = None) -> None:
        groups: dict[str, list[Path]] = self._ensemble_groups
        prefixes = selected_prefixes if selected_prefixes is not None else sorted(groups.keys())
        for prefix in prefixes:
            self.build_one(prefix=prefix, member_paths=groups[prefix])

    def load_all_quantile_maps(self, selected_prefixes: list[str] | None = None) -> torch.Tensor:
        pattern: str = f"fig4a_{self.model.slug}_*_{self.output_name}_*_quantile.pt"
        if selected_prefixes is None:
            filepaths: list[Path] = sorted(self.target_dir.glob(pattern))
        else:
            filepaths = [self._quantile_path(prefix=prefix) for prefix in selected_prefixes]
        if not filepaths:
            raise FileNotFoundError(f"No quantile files found for {self.model.label} in: {self.target_dir}")

        quantile_maps: list[torch.Tensor] = []
        for filepath in filepaths:
            result_object: dict[str, Any] = torch.load(filepath, map_location="cpu")
            quantile_maps.append(torch.as_tensor(result_object["quantile_map"], dtype=torch.float32))
        return torch.stack(quantile_maps, dim=0)

    def collect(
        self,
        selected_prefixes: list[str] | None = None,
        forecast_weeks: list[int | None] | None = None,
    ) -> dict[str, Any]:
        quantile_maps: torch.Tensor = self.load_all_quantile_maps(selected_prefixes=selected_prefixes)
        summary = self._summarize_quantile_maps(quantile_maps)
        summary["weeks"] = {}
        if forecast_weeks is not None:
            if selected_prefixes is None or len(forecast_weeks) != quantile_maps.shape[0]:
                raise ValueError("Forecast weeks must correspond to the selected quantile maps")
            for week in sorted({week for week in forecast_weeks if week is not None}):
                indices = [idx for idx, value in enumerate(forecast_weeks) if value == week]
                weekly_summary = self._summarize_quantile_maps(quantile_maps[indices])
                weekly_summary["forecast_week"] = week
                summary["weeks"][week] = weekly_summary
        return summary

    def _summarize_quantile_maps(self, quantile_maps: torch.Tensor) -> dict[str, Any]:
        pit_values: torch.Tensor = (quantile_maps.reshape(-1) / 100.0).clamp(min=0.0, max=1.0)
        region_pit_values = self._region_pit_values(quantile_maps=quantile_maps)
        return {
            "model_label": self.model.label,
            "model_slug": self.model.slug,
            "model_color": self.model.color,
            "output_name": self.output_name,
            "n_samples": int(quantile_maps.shape[0]),
            "pit_values": pit_values,
            "region_pit_values": region_pit_values,
        }

    @classmethod
    def _region_pit_values(cls, quantile_maps: torch.Tensor) -> dict[str, torch.Tensor]:
        assert quantile_maps.ndim == 3
        height = quantile_maps.shape[-2]
        latitudes = torch.linspace(-90.0, 90.0, steps=height, dtype=torch.float32)
        tropical_mask = latitudes.abs() <= cls.TROPICAL_LATITUDE_LIMIT
        extratropical_mask = ~tropical_mask
        normalized = (quantile_maps / 100.0).clamp(min=0.0, max=1.0)
        return {
            "tropical": normalized[:, tropical_mask, :].reshape(-1),
            "extratropical": normalized[:, extratropical_mask, :].reshape(-1),
        }
