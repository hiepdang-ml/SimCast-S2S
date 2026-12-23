"""Weekly forecast verification shared by the probability skill figures."""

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
from simcast_s2s.datapipeline.utils import WeeklyAveraging
from scripts.reports._samples import MatchedSample, SampleKey, forecast_initialization, match_sample_keys_by_week, sample_key
from scripts.reports.helpers import forecast_tensor_source


IndexedMember = tuple[int, Path, str]
FileIndex = dict[int, dict[SampleKey, list[IndexedMember]]]


WeeklyIndex = dict[int, dict[SampleKey, str]]


@dataclass(frozen=True)
class WeeklyClimatology:
    lower_threshold: torch.Tensor
    upper_threshold: torch.Tensor
    event_probability: torch.Tensor
    mean: torch.Tensor
    std: torch.Tensor


def load_historical_weekly_climatology(train_metadata: MetaData, output_name: str) -> torch.Tensor:
    tensor_dir = train_metadata.write_directory.joinpath("output", output_name)
    if not tensor_dir.exists():
        raise FileNotFoundError(f"Missing historical climatology tensor directory: {tensor_dir}")

    paths = sorted(tensor_dir.glob("*.pt"))
    if not paths:
        raise FileNotFoundError(f"No historical climatology output tensors found in: {tensor_dir}")
    climatology: list[torch.Tensor] = []
    seen: set[tuple[str, str, int]] = set()
    for path in paths:
        sim_id, _, year = path.stem.split("__")[1].split("_")
        if sim_id not in train_metadata.sim_ids:
            continue
        days, output_tensor = torch.load(path, map_location="cpu", weights_only=True)
        output_tensor = torch.as_tensor(output_tensor, dtype=torch.float32)
        assert output_tensor.shape == (train_metadata.n_output_days, *train_metadata.resolution)
        weekly = WeeklyAveraging.mean(output_tensor.unsqueeze(-1)).squeeze(-1)
        for start_day, field in zip(days[::7].tolist(), weekly):
            key = (sim_id, year, start_day)
            if key not in seen:
                climatology.append(field.clone())
                seen.add(key)
    if not climatology:
        raise ValueError("No historical weekly maps found for the configured simulations")
    return torch.stack(climatology)


class WeeklyForecastEvaluator:

    dataset: DatasetName
    LEAD_WEEK_GROUPS: tuple[tuple[int, int], ...]
    EXTREME_PERCENTILES: tuple[float, float] = (5.0, 95.0)

    _sample_key = staticmethod(sample_key)

    _MEMBER_FILE_PATTERN = re.compile(
        r"^[^_]+_(?P<output_name>[^_]+)_.+_(?P<verification_dates>\d{16})_"
        r"week(?P<week>\d+)_ens_(?P<member>\d+)\.pt$"
    )

    @staticmethod
    def _format_filename_date(value: str) -> str:
        return f"{value[:4]}/{value[4:6]}/{value[6:8]}"

    def _index_member_files(
        self, root: Path, output_name: str | None = None,
    ) -> FileIndex:
        tensor_dir: Path = forecast_tensor_source(root / self.dataset, resolution="weekly")
        if not tensor_dir.exists():
            raise FileNotFoundError(f"Missing tensor directory: {tensor_dir}")

        index: FileIndex = {}
        for path in tensor_dir.glob("*_ens_*.pt"):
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
            week = int(match.group("week"))
            member = int(match.group("member"))
            prefix = path.stem.rsplit("_ens_", 1)[0]
            index.setdefault(week, {}).setdefault(key, []).append((member, path, prefix))
        if not index:
            raise FileNotFoundError(f"No ensemble-member tensor files found in: {tensor_dir}")
        for week, samples in index.items():
            for key, members in samples.items():
                members.sort(key=lambda item: item[0])
                if len({member for member, _, _ in members}) != len(members):
                    raise ValueError(f"Duplicate ensemble member for week {week}, sample {key} under {root}")
        return index

    @classmethod
    def _weekly_samples(cls, index: FileIndex, require_complete: bool) -> WeeklyIndex:
        weekly_index: WeeklyIndex = {}
        for week in sorted({week for group in cls.LEAD_WEEK_GROUPS for week in group}):
            samples: dict[SampleKey, str] = {}
            runs: set[tuple[str, str]] = set()
            for key, members in index.get(week, {}).items():
                initialization = forecast_initialization(members[0][2])
                if initialization is None:
                    raise ValueError(f"Missing initialization dates for weekly forecast {members[0][2]}")
                run = (key[0], initialization)
                if run in runs:
                    raise ValueError(f"Duplicate forecast for initialization {initialization}, week {week}")
                runs.add(run)
                samples[key] = initialization
            if not samples:
                raise ValueError(f"No forecasts found for week {week}")
            weekly_index[week] = samples
        if require_complete:
            runs_by_week = [{(key[0], initialization) for key, initialization in samples.items()}
                            for samples in weekly_index.values()]
            if any(runs != runs_by_week[0] for runs in runs_by_week[1:]):
                raise ValueError("Incomplete SimCast weekly forecast coverage")
        return weekly_index

    def _load_indexed_sample(
        self,
        week: int,
        key: SampleKey,
        members: list[IndexedMember],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        predictions: list[torch.Tensor] = []
        groundtruth: torch.Tensor | None = None
        for expected_member, path, _ in members:
            payload = torch.load(path, map_location="cpu")
            if (payload.get("forecast_week") != week or payload.get("averaging_days") != 7
                    or self._sample_key(payload) != key):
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
            raise ValueError(f"No ensemble members found for week {week}, sample {key}")
        prediction_tensor = torch.stack(predictions, dim=0)
        if prediction_tensor.ndim != 3 or groundtruth.shape != prediction_tensor.shape[1:]:
            raise ValueError(f"Unexpected tensor shape for week {week}, sample {key}")
        return prediction_tensor, groundtruth

    @classmethod
    def _prepare_weekly_climatology(cls, samples: torch.Tensor) -> WeeklyClimatology:
        n_samples, height, width = samples.shape
        n_cells = height * width
        flattened = samples.flatten(1)
        lower_threshold = torch.empty(n_cells, dtype=samples.dtype)
        upper_threshold = torch.empty_like(lower_threshold)
        # Fit extreme-event thresholds to historical weekly means.
        for start in tqdm(range(0, n_cells, 256), desc="Preparing historical extreme thresholds", unit="chunk"):
            end = min(start + 256, n_cells)
            ranked = flattened[:, start:end].T.contiguous().sort(dim=1).values
            for percentile, threshold in zip(cls.EXTREME_PERCENTILES, (lower_threshold, upper_threshold)):
                position = (n_samples - 1) * percentile / 100.0
                lower_idx = int(position)
                upper_idx = min(lower_idx + 1, n_samples - 1)
                quantile = torch.lerp(ranked[:, lower_idx], ranked[:, upper_idx], position - lower_idx)
                threshold[start:end] = quantile.masked_fill(torch.isnan(ranked[:, -1]), torch.nan)
        lower_threshold = lower_threshold.reshape(height, width)
        upper_threshold = upper_threshold.reshape(height, width)
        variance, mean = torch.var_mean(samples, dim=0, correction=0)
        std = variance.sqrt()
        scale = torch.where(std == 0, 1.0, std)
        event_probability = torch.special.ndtr((lower_threshold - mean) / scale) + torch.special.ndtr((mean - upper_threshold) / scale)
        constant_event = ((mean < lower_threshold) | (mean > upper_threshold)).to(mean.dtype)
        event_probability = torch.where(std == 0, constant_event, event_probability)
        return WeeklyClimatology(
            lower_threshold, upper_threshold, event_probability, mean, std,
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
    def _reference_crps_map(groundtruth: torch.Tensor, climatology: WeeklyClimatology) -> torch.Tensor:
        """Analytic CRPS of the Gaussian fitted to weekly historical anomalies."""
        error = groundtruth - climatology.mean
        std = climatology.std
        standardized = error / torch.where(std == 0, 1.0, std)
        gaussian_crps = std * (
            standardized * torch.erf(standardized / math.sqrt(2.0))
            + math.sqrt(2.0 / math.pi) * torch.exp(-0.5 * standardized.square())
            - 1.0 / math.sqrt(math.pi)
        )
        return torch.where(std == 0, error.abs(), gaussian_crps)

    @staticmethod
    def _bss_components(
        prediction_members: torch.Tensor,
        groundtruth: torch.Tensor,
        climatology: WeeklyClimatology,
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
        key: SampleKey,
        climatology: WeeklyClimatology,
    ) -> dict[str, torch.Tensor]:
        members, groundtruth = self._load_indexed_sample(week, key, index[week][key])
        bs, reference_bs, event = self._bss_components(members, groundtruth, climatology)
        return {
            "groundtruths": groundtruth,
            "crps": self._sample_crps_map(members, groundtruth),
            "reference_crps": self._reference_crps_map(groundtruth, climatology),
            "bs": bs, "reference_bs": reference_bs, "extreme_observations": event,
        }

    @staticmethod
    def _score_cache_path(cache_dir: Path, weeks: tuple[int, int]) -> Path:
        return cache_dir / f"fig7f_weekly_scores_weeks{weeks[0]:02d}-{weeks[1]:02d}_gaussian_maps.pt"

    @staticmethod
    def _read_score_cache(
        path: Path, weeks: tuple[int, int], output_name: str, model_roots: dict[str, str],
    ) -> dict[str, Any]:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        reference = "historical_weekly_gaussian"
        if (tuple(payload["forecast_weeks"]) != weeks or payload.get("score_resolution") != "weekly"
                or payload.get("crps_reference") != reference):
            raise ValueError(f"Incompatible weekly score cache: {path}")
        if (payload.get("brier_reference") != reference or payload.get("output_name") != output_name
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
            for name in ("groundtruths", "crps", "reference_crps",
                         "bs", "reference_bs", "extreme_observations"):
                values = components[f"{model}_{name}"]
                if values.ndim != 3 or values.shape[0] != len(expected_sample_weeks):
                    raise ValueError(f"Invalid per-sample score arrays: {path}")
        return payload

    def _collect_period_components(
        self,
        weeks: tuple[int, int],
        indices: dict[str, FileIndex],
        pairs: dict[int, list[MatchedSample]],
        climatology: WeeklyClimatology,
    ) -> dict[str, torch.Tensor]:
        sample_weeks: list[int] = []
        collected: dict[str, list[torch.Tensor]] = {}
        for week in weeks:
            for left, right in tqdm(pairs[week], desc=f"Week {week} scores", unit="pair"):
                for model, key in (("simcast", left), ("ecmwf", right)):
                    components = self._score_week(week, indices[model], key, climatology)
                    for name, value in components.items():
                        collected.setdefault(f"{model}_{name}", []).append(value)
                sample_weeks.append(week)
        return {
            "sample_weeks": torch.tensor(sample_weeks, dtype=torch.int16),
            **{name: torch.stack(values) for name, values in collected.items()},
        }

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
        climatology: WeeklyClimatology | None = None
        indices: dict[str, FileIndex] | None = None
        pairs: dict[int, list[MatchedSample]] = {}

        for weeks in self.LEAD_WEEK_GROUPS:
            path = self._score_cache_path(cache_dir, weeks)
            if reuse_cache and path.exists():
                try:
                    payload = self._read_score_cache(path, weeks, output_name, model_roots)
                except (KeyError, TypeError, ValueError, RuntimeError, OSError) as exc:
                    print(f"[weekly scores] Ignoring invalid cache {path}: {exc}")
                else:
                    print(f"[weekly scores] Reusing Gaussian cache: {path}")
                    yield weeks, payload["matched_keys"], payload["components"]
                    del payload
                    continue

            if climatology is None:
                climatology = self._prepare_weekly_climatology(load_history())
            if indices is None:
                indices = {model: self._index_member_files(root, output_name) for model, root in roots.items()}
                weekly = {model: self._weekly_samples(index, require_complete=model == "simcast")
                          for model, index in indices.items()}
                pairs = match_sample_keys_by_week(weekly["simcast"], weekly["ecmwf"])
            components = self._collect_period_components(weeks, indices, pairs, climatology)
            selected_pairs = {week: pairs[week] for week in weeks}
            payload = {"forecast_weeks": weeks, "score_resolution": "weekly", "crps_reference": "historical_weekly_gaussian",
                       "brier_reference": "historical_weekly_gaussian", "output_name": output_name, "model_roots": model_roots,
                       "matched_keys": selected_pairs, "components": components}
            with tempfile.NamedTemporaryFile(dir=cache_dir, suffix=".pt", delete=False) as tmp:
                temp_path = Path(tmp.name)
            try:
                torch.save(payload, temp_path)
                temp_path.replace(path)
            finally:
                temp_path.unlink(missing_ok=True)
            print(f"[weekly scores] Saved Gaussian cache: {path}")
            yield weeks, selected_pairs, components
            del payload, components
