"""Daily forecast verification shared by the probability skill figures."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
import math
from pathlib import Path
import re
import tempfile
from typing import Any

import torch
from tqdm import tqdm

from simcast_s2s.common.configs import DatasetName, MetaData
from scripts.reports._samples import MatchedSample, SampleKey, forecast_initialization, match_sample_keys_by_week, sample_key
from scripts.reports.helpers import forecast_tensor_source


IndexedMember = tuple[int, Path, str]
FileIndex = dict[int, dict[SampleKey, list[IndexedMember]]]


@dataclass(frozen=True)
class WeeklySample:
    initialization: str
    daily_keys: tuple[SampleKey, ...]


WeeklyIndex = dict[int, dict[SampleKey, WeeklySample]]


@dataclass(frozen=True)
class DailyClimatology:
    lower_threshold: torch.Tensor
    upper_threshold: torch.Tensor
    event_probability: torch.Tensor


def load_historical_daily_climatology(train_metadata: MetaData, output_name: str) -> torch.Tensor:
    tensor_dir = train_metadata.write_directory.joinpath("output", output_name)
    if not tensor_dir.exists():
        raise FileNotFoundError(f"Missing historical climatology tensor directory: {tensor_dir}")

    paths = sorted(tensor_dir.glob("*.pt"))
    if not paths:
        raise FileNotFoundError(f"No historical climatology output tensors found in: {tensor_dir}")
    climatology = torch.empty((len(paths) * 7, *train_metadata.resolution), dtype=torch.float32)
    for idx, path in enumerate(paths):
        _, output_tensor = torch.load(path, map_location="cpu", weights_only=False)
        output_tensor = torch.as_tensor(output_tensor, dtype=torch.float32)
        assert output_tensor.shape == (train_metadata.n_output_days, *train_metadata.resolution)
        # Retain individual days from the first week of each training
        # window, which start seven days apart.
        climatology[idx * 7:(idx + 1) * 7] = output_tensor[:7]
    return climatology


class DailyForecastEvaluator:

    dataset: DatasetName
    LEAD_WEEK_GROUPS: tuple[tuple[int, int], ...]
    EXTREME_PERCENTILES: tuple[float, float] = (5.0, 95.0)

    _sample_key = staticmethod(sample_key)

    _MEMBER_FILE_PATTERN = re.compile(
        r"^[^_]+_(?P<output_name>[^_]+)_.+_(?P<verification_dates>\d{16})_"
        r"day(?P<day>\d+)_ens_(?P<member>\d+)\.pt$"
    )

    @staticmethod
    def _format_filename_date(value: str) -> str:
        return f"{value[:4]}/{value[4:6]}/{value[6:8]}"

    def _index_member_files(
        self, root: Path, output_name: str | None = None, *, first_member_only: bool = False,
    ) -> FileIndex:
        tensor_dir: Path = forecast_tensor_source(root / self.dataset, resolution="daily")
        if not tensor_dir.exists():
            raise FileNotFoundError(f"Missing tensor directory: {tensor_dir}")

        index: FileIndex = {}
        pattern = "*_ens_0000.pt" if first_member_only else "*_ens_*.pt"
        for path in tensor_dir.glob(pattern):
            if path.name.endswith("_ens_aggregate.pt"):
                continue
            match = self._MEMBER_FILE_PATTERN.match(path.name)
            if match is None:
                raise ValueError(f"Cannot parse ensemble filename: {path}")
            if output_name is not None and match.group("output_name") != output_name:
                continue
            verification_dates = match.group("verification_dates")
            key: SampleKey = (
                match.group("output_name"),
                self._format_filename_date(verification_dates[:8]),
                self._format_filename_date(verification_dates[8:]),
            )
            day = int(match.group("day"))
            if key[1] != key[2]:
                raise ValueError(f"Daily forecast must verify on a single date: {path}")
            member = int(match.group("member"))
            prefix = path.stem.rsplit("_ens_", 1)[0]
            index.setdefault(day, {}).setdefault(key, []).append((member, path, prefix))
        if not index:
            raise FileNotFoundError(f"No ensemble-member tensor files found in: {tensor_dir}")
        for day, samples in index.items():
            for key, members in samples.items():
                members.sort(key=lambda item: item[0])
                if len({member for member, _, _ in members}) != len(members):
                    raise ValueError(f"Duplicate ensemble member for day {day}, sample {key} under {root}")
        return index

    @staticmethod
    def _lead_days(week: int) -> range:
        return range((week - 1) * 7 + 1, week * 7 + 1)

    @classmethod
    def _weekly_samples(cls, index: FileIndex, require_complete: bool) -> WeeklyIndex:
        weekly_index: WeeklyIndex = {}
        for week in sorted({week for group in cls.LEAD_WEEK_GROUPS for week in group}):
            days = cls._lead_days(week)
            runs: dict[tuple[str, str], dict[int, SampleKey]] = {}
            for day in days:
                for key, members in index.get(day, {}).items():
                    initialization = forecast_initialization(members[0][2])
                    if initialization is None:
                        raise ValueError(f"Missing initialization dates for daily forecast {members[0][2]}")
                    run = runs.setdefault((key[0], initialization), {})
                    if day in run:
                        raise ValueError(f"Duplicate forecast for initialization {initialization}, day {day}")
                    run[day] = key
            samples: dict[SampleKey, WeeklySample] = {}
            for (output_name, initialization), run in runs.items():
                if len(run) != len(days):
                    if require_complete:
                        raise ValueError(f"Incomplete SimCast daily coverage for week {week}, {initialization}")
                    continue
                daily_keys = tuple(run[day] for day in days)
                key = (output_name, daily_keys[0][1], daily_keys[-1][2])
                if key in samples:
                    raise ValueError(f"Duplicate verification window for week {week}: {key}")
                samples[key] = WeeklySample(initialization, daily_keys)
            if not samples:
                raise ValueError(f"No complete daily forecast windows for week {week}")
            weekly_index[week] = samples
        return weekly_index

    def _load_indexed_sample(
        self,
        day: int,
        key: SampleKey,
        members: list[IndexedMember],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        predictions: list[torch.Tensor] = []
        groundtruth: torch.Tensor | None = None
        for expected_member, path, _ in members:
            payload = torch.load(path, map_location="cpu")
            if payload.get("forecast_day", day) != day or self._sample_key(payload) != key:
                raise ValueError(f"Payload metadata disagrees with filename: {path}")
            if int(payload["ensemble_member"]) != expected_member + 1:
                raise ValueError(f"Payload ensemble member disagrees with filename: {path}")
            prediction = torch.as_tensor(payload["prediction"], dtype=torch.float32)
            member_groundtruth = torch.as_tensor(payload["groundtruth"], dtype=torch.float32)
            if groundtruth is None:
                groundtruth = member_groundtruth
            elif not torch.equal(groundtruth, member_groundtruth):
                raise ValueError(f"Ground truth differs across ensemble members for sample {key}")
            predictions.append(prediction)
        if groundtruth is None:
            raise ValueError(f"No ensemble members found for day {day}, sample {key}")
        prediction_tensor = torch.stack(predictions, dim=0)
        if prediction_tensor.ndim != 3 or groundtruth.shape != prediction_tensor.shape[1:]:
            raise ValueError(f"Unexpected tensor shape for day {day}, sample {key}")
        return prediction_tensor, groundtruth

    @classmethod
    def _prepare_daily_climatology(cls, samples: torch.Tensor) -> DailyClimatology:
        n_samples, height, width = samples.shape
        n_cells = height * width
        flattened = samples.flatten(1)
        lower_threshold = torch.empty(n_cells, dtype=samples.dtype)
        upper_threshold = torch.empty_like(lower_threshold)
        # Preserve the historical extreme-event thresholds. Only the reference
        # probability comes from the standard Gaussian distribution.
        for start in tqdm(range(0, n_cells, 256), desc="Preparing historical extreme thresholds", unit="chunk"):
            end = min(start + 256, n_cells)
            ranked = flattened[:, start:end].T.contiguous().sort(dim=1).values
            for percentile, threshold in zip(cls.EXTREME_PERCENTILES, (lower_threshold, upper_threshold)):
                position = (n_samples - 1) * percentile / 100.0
                lower_idx = int(position)
                upper_idx = min(lower_idx + 1, n_samples - 1)
                quantile = torch.lerp(ranked[:, lower_idx], ranked[:, upper_idx], position - lower_idx)
                threshold[start:end] = quantile.masked_fill(torch.isnan(ranked[:, -1]), torch.nan)
        event_probability = torch.special.ndtr(lower_threshold) + torch.special.ndtr(-upper_threshold)
        return DailyClimatology(
            lower_threshold.reshape(height, width), upper_threshold.reshape(height, width),
            event_probability.reshape(height, width),
        )

    @staticmethod
    def _pairwise_abs_mean(sorted_predictions: torch.Tensor) -> torch.Tensor:
        n_members = sorted_predictions.shape[0]
        weights = (2 * torch.arange(1, n_members + 1, device=sorted_predictions.device) - n_members - 1).to(
            dtype=sorted_predictions.dtype
        )
        weighted_sum = (weights[:, None, None] * sorted_predictions).sum(dim=0)
        return 2.0 * weighted_sum / float(n_members * n_members)

    @classmethod
    def _sample_crps_map(
        cls,
        prediction_members: torch.Tensor,
        groundtruth: torch.Tensor,
    ) -> torch.Tensor:
        assert prediction_members.ndim == 3
        assert groundtruth.ndim == 2
        first_term = torch.mean(torch.abs(prediction_members - groundtruth.unsqueeze(dim=0)), dim=0)
        sorted_predictions = prediction_members.sort(dim=0).values
        second_term = 0.5 * cls._pairwise_abs_mean(sorted_predictions=sorted_predictions)
        return first_term - second_term

    @staticmethod
    def _reference_crps_map(groundtruth: torch.Tensor) -> torch.Tensor:
        """Analytic CRPS of a standard Gaussian forecast in anomaly units."""
        return (
            groundtruth * torch.erf(groundtruth / math.sqrt(2.0))
            + math.sqrt(2.0 / math.pi) * torch.exp(-0.5 * groundtruth.square())
            - 1.0 / math.sqrt(math.pi)
        )

    @staticmethod
    def _bss_components(
        prediction_members: torch.Tensor,
        groundtruth: torch.Tensor,
        climatology: DailyClimatology,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        lower_threshold = climatology.lower_threshold
        upper_threshold = climatology.upper_threshold
        forecast_probabilities = (
            (prediction_members < lower_threshold)
            | (prediction_members > upper_threshold)
        ).to(dtype=torch.float32).mean(dim=0)
        observations = (
            (groundtruth < lower_threshold)
            | (groundtruth > upper_threshold)
        ).to(dtype=torch.float32)
        brier_score = (forecast_probabilities - observations) ** 2
        reference_brier_score = (climatology.event_probability - observations) ** 2
        return brier_score, reference_brier_score, observations

    def _score_week(
        self,
        week: int,
        index: FileIndex,
        sample: WeeklySample,
        climatology: DailyClimatology,
        *,
        include_brier_scores: bool = True,
    ) -> dict[str, torch.Tensor]:
        names = ["groundtruths", "crps", "reference_crps"]
        if include_brier_scores:
            names.extend(("bs", "reference_bs", "extreme_observations"))
        daily: dict[str, list[torch.Tensor]] = {name: [] for name in names}
        for day, key in zip(self._lead_days(week), sample.daily_keys):
            members, groundtruth = self._load_indexed_sample(day, key, index[day][key])
            daily["groundtruths"].append(groundtruth)
            daily["crps"].append(self._sample_crps_map(members, groundtruth))
            daily["reference_crps"].append(self._reference_crps_map(groundtruth))
            if include_brier_scores:
                bs, reference_bs, event = self._bss_components(members, groundtruth, climatology)
                daily["bs"].append(bs)
                daily["reference_bs"].append(reference_bs)
                daily["extreme_observations"].append(event)
        stacked = {name: torch.stack(values, dim=0) for name, values in daily.items()}
        # Average scores after verifying each day. Keeping the within-week
        # variance permits the validity mask to use the daily observations.
        components = {name: values.mean(dim=0) for name, values in stacked.items()}
        components["groundtruth_variances"] = stacked["groundtruths"].var(dim=0, unbiased=False)
        return components

    @staticmethod
    def _score_cache_path(cache_dir: Path, weeks: tuple[int, int], *, legacy: bool = False) -> Path:
        suffix = "_maps.pt" if legacy else "_gaussian_maps.pt"
        return cache_dir / f"fig7f_daily_scores_weeks{weeks[0]:02d}-{weeks[1]:02d}{suffix}"

    @staticmethod
    def _read_score_cache(
        path: Path, weeks: tuple[int, int], output_name: str, model_roots: dict[str, str], *, legacy: bool,
    ) -> dict[str, Any]:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        reference = "historical" if legacy else "standard_gaussian"
        if (tuple(payload["forecast_weeks"]) != weeks or payload.get("score_resolution") != "daily"
                or payload.get("crps_reference") != reference):
            raise ValueError(f"Incompatible daily score cache: {path}")
        if not legacy and (payload.get("brier_reference") != reference
                           or payload.get("output_name") != output_name
                           or payload.get("model_roots") != model_roots):
            raise ValueError(f"Cache reference or forecast sources differ: {path}")
        pairs = payload["matched_keys"]
        expected_sample_weeks = [week for week in weeks for _ in pairs[week]]
        if (not expected_sample_weeks or set(pairs) != set(weeks)
                or any(key[0] != output_name for week in weeks for pair in pairs[week] for key in pair)):
            raise ValueError(f"Invalid matched verification dates: {path}")
        components = payload["components"]
        if components["sample_weeks"].tolist() != expected_sample_weeks:
            raise ValueError(f"Cache sample order differs from matched dates: {path}")
        for model in ("simcast", "ecmwf"):
            for name in ("groundtruths", "groundtruth_variances", "crps", "reference_crps",
                         "bs", "reference_bs", "extreme_observations"):
                values = components[f"{model}_{name}"]
                if values.ndim != 3 or values.shape[0] != len(expected_sample_weeks):
                    raise ValueError(f"Invalid per-sample score arrays: {path}")
        return payload

    def _collect_period_components(
        self,
        weeks: tuple[int, int],
        indices: dict[str, FileIndex],
        weekly_indices: dict[str, WeeklyIndex],
        pairs: dict[int, list[MatchedSample]],
        climatology: DailyClimatology,
    ) -> dict[str, torch.Tensor]:
        sample_weeks: list[int] = []
        collected: dict[str, list[torch.Tensor]] = {}
        for week in weeks:
            for left, right in tqdm(pairs[week], desc=f"Week {week} daily scores", unit="pair"):
                for model, key in (("simcast", left), ("ecmwf", right)):
                    components = self._score_week(week, indices[model], weekly_indices[model][week][key], climatology)
                    for name, value in components.items():
                        collected.setdefault(f"{model}_{name}", []).append(value)
                sample_weeks.append(week)
        return {
            "sample_weeks": torch.tensor(sample_weeks, dtype=torch.int16),
            **{name: torch.stack(values) for name, values in collected.items()},
        }

    def _update_reference_components(
        self,
        weeks: tuple[int, int],
        indices: dict[str, FileIndex],
        weekly_indices: dict[str, WeeklyIndex],
        pairs: dict[int, list[MatchedSample]],
        components: dict[str, torch.Tensor],
        climatology: DailyClimatology,
    ) -> None:
        probability = climatology.event_probability
        for model in ("simcast", "ecmwf"):
            observed_frequency = components[f"{model}_extreme_observations"]
            # E[(p - o)^2] = p^2 + (1 - 2p) E[o] for binary observations.
            components[f"{model}_reference_bs"] = probability.square() + (1 - 2 * probability) * observed_frequency
        sample_idx = 0
        for week in weeks:
            for left, right in tqdm(pairs[week], desc=f"Week {week} Gaussian reference CRPS", unit="pair"):
                for model, key in (("simcast", left), ("ecmwf", right)):
                    sample = weekly_indices[model][week][key]
                    observations = torch.stack([
                        self._load_indexed_sample(day, daily_key, indices[model][day][daily_key][:1])[1]
                        for day, daily_key in zip(self._lead_days(week), sample.daily_keys)
                    ])
                    if (not torch.allclose(observations.mean(dim=0), components[f"{model}_groundtruths"][sample_idx], equal_nan=True)
                            or not torch.allclose(observations.var(dim=0, unbiased=False),
                                                  components[f"{model}_groundtruth_variances"][sample_idx], equal_nan=True)):
                        raise ValueError(f"Cached observations differ for {model} week {week}, {key}")
                    components[f"{model}_reference_crps"][sample_idx] = self._reference_crps_map(observations).mean(dim=0)
                sample_idx += 1

    def _score_periods(
        self,
        roots: dict[str, Path],
        output_name: str,
        cache_dir: Path,
        load_history: Callable[[], torch.Tensor],
        *,
        reuse_cache: bool = True,
    ) -> Iterator[tuple[tuple[int, int], dict[int, list[MatchedSample]], dict[str, torch.Tensor]]]:
        """Share Gaussian per-week score components between Figures 7f and 7g."""
        cache_dir.mkdir(parents=True, exist_ok=True)
        model_roots = {model: str(root.resolve()) for model, root in roots.items()}
        climatology: DailyClimatology | None = None
        full_index: tuple[dict[str, FileIndex], dict[str, WeeklyIndex], dict[int, list[MatchedSample]]] | None = None
        first_index: tuple[dict[str, FileIndex], dict[str, WeeklyIndex], dict[int, list[MatchedSample]]] | None = None

        def index_forecasts(first_member_only: bool):
            indices = {model: self._index_member_files(root, output_name, first_member_only=first_member_only)
                       for model, root in roots.items()}
            weekly = {model: self._weekly_samples(index, require_complete=model == "simcast")
                      for model, index in indices.items()}
            pairs = match_sample_keys_by_week(*(
                {week: {key: sample.initialization for key, sample in samples.items()}
                 for week, samples in weekly[model].items()}
                for model in ("simcast", "ecmwf")
            ))
            return indices, weekly, pairs

        for weeks in self.LEAD_WEEK_GROUPS:
            path = self._score_cache_path(cache_dir, weeks)
            if reuse_cache and path.exists():
                try:
                    payload = self._read_score_cache(path, weeks, output_name, model_roots, legacy=False)
                except (KeyError, TypeError, ValueError, RuntimeError, OSError) as exc:
                    print(f"[daily scores] Ignoring invalid cache {path}: {exc}")
                else:
                    print(f"[daily scores] Reusing Gaussian cache: {path}")
                    yield weeks, payload["matched_keys"], payload["components"]
                    del payload
                    continue

            if climatology is None:
                climatology = self._prepare_daily_climatology(load_history())
            legacy_path = self._score_cache_path(cache_dir, weeks, legacy=True)
            components = None
            if reuse_cache and legacy_path.exists():
                try:
                    payload = self._read_score_cache(legacy_path, weeks, output_name, model_roots, legacy=True)
                    if first_index is None:
                        first_index = index_forecasts(first_member_only=True)
                    indices, weekly, pairs = first_index
                    if payload["matched_keys"] != {week: pairs[week] for week in weeks}:
                        raise ValueError("Forecast dates differ from the cached matches")
                    print(f"[daily scores] Reusing model scores from {legacy_path}")
                    self._update_reference_components(weeks, indices, weekly, pairs, payload["components"], climatology)
                    components = payload["components"]
                except (KeyError, TypeError, ValueError, RuntimeError, OSError) as exc:
                    print(f"[daily scores] Unable to migrate {legacy_path}: {exc}")
            if components is None:
                if full_index is None:
                    full_index = index_forecasts(first_member_only=False)
                indices, weekly, pairs = full_index
                components = self._collect_period_components(weeks, indices, weekly, pairs, climatology)
            selected_pairs = {week: pairs[week] for week in weeks}
            payload = {"forecast_weeks": weeks, "score_resolution": "daily", "crps_reference": "standard_gaussian",
                       "brier_reference": "standard_gaussian", "output_name": output_name, "model_roots": model_roots,
                       "matched_keys": selected_pairs, "components": components}
            with tempfile.NamedTemporaryFile(dir=cache_dir, suffix=".pt", delete=False) as tmp:
                temp_path = Path(tmp.name)
            try:
                torch.save(payload, temp_path)
                temp_path.replace(path)
            finally:
                temp_path.unlink(missing_ok=True)
            print(f"[daily scores] Saved Gaussian cache: {path}")
            yield weeks, selected_pairs, components
            del payload, components
