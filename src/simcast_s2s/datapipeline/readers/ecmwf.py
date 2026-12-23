from argparse import ArgumentParser, Namespace
from collections.abc import Collection
from pathlib import Path
from functools import cached_property
import datetime as dt
from typing import Any, Literal
import numpy as np
from numpy.typing import NDArray
import xarray as xr
import torch

from simcast_s2s.common.configs import MetaData, ECMWFS2SConfig, parse_config_args
from simcast_s2s.common.metrics import GeographicalMAE, GeographicalMSE
from simcast_s2s.common.utils import TorchDictIO
from simcast_s2s.datapipeline.preprocessing import Detrender, FunctionalTransform, PrecipitationMask, SeasonalCycle, Standardization, TrendLine
from simcast_s2s.datapipeline.readers.era5 import ERA5Utilities
from simcast_s2s.datapipeline.units import ERA5_TP_TO_DAILY_MM
from simcast_s2s.datapipeline.utils import SampleInfo


class ECMWFReader:

    VAR_NAME: str = "tp"

    def __init__(
        self,
        root: str, n_lead_days: int, n_output_days: int,
        target_latitudes: NDArray[np.float64],
        target_longitudes: NDArray[np.float64],
        from_year: int,
        to_year: int,
        verification_years: Collection[int] | None = None,
    ) -> None:
        self.root: Path = Path(root)
        filepaths: list[Path] = sorted(self.root.glob("*.grib"))
        filepaths = [
            filepath for filepath in filepaths
            if from_year <= int(filepath.stem[:4]) <= to_year
        ]
        self.filepaths: list[Path] = filepaths
        assert len(self.filepaths) > 0, f"No ECMWF GRIB files found in {self.root}"
        self.n_lead_days: int = n_lead_days
        self.n_output_days: int = n_output_days
        self.target_latitudes: NDArray[np.float64] = target_latitudes
        self.target_longitudes: NDArray[np.float64] = target_longitudes
        self.verification_years: Collection[int] | None = verification_years

    @cached_property
    def output_steps(self) -> list[np.timedelta64]:
        start_day: int = self.n_lead_days + 1
        end_day: int = start_day + self.n_output_days
        return [np.timedelta64(d, "D") for d in range(start_day, end_day)]

    @cached_property
    def boundary_steps(self) -> list[np.timedelta64]:
        return [np.timedelta64(self.n_lead_days, "D")] + self.output_steps

    @staticmethod
    def resize(
        da: xr.DataArray,
        target_latitudes: NDArray[np.float64],
        target_longitudes: NDArray[np.float64],
    ) -> xr.DataArray:
        da = ERA5Utilities.fliplatitude(da)
        first_longitude: float = float(da.longitude.values[0])
        # Extend the source grid across the seam to interpolate ERA5 cells east of its last column.
        wrapped_column: xr.DataArray = da.isel(longitude=slice(0, 1)).assign_coords(
            longitude=[first_longitude + 360.0],
        )
        periodic: xr.DataArray = xr.concat(
            [da, wrapped_column], dim="longitude", coords="minimal", join="exact",
        )
        wrapped_targets: NDArray[np.float64] = (target_longitudes - first_longitude) % 360.0 + first_longitude
        resized: xr.DataArray = periodic.interp(
            latitude=target_latitudes, longitude=wrapped_targets, method="linear", assume_sorted=True,
        )
        return resized.assign_coords(longitude=target_longitudes)

    @staticmethod
    def _verification_dates(end_times: xr.DataArray) -> xr.DataArray:
        assert end_times.dims == ("time", "step")
        if bool((end_times != end_times.dt.floor("D")).any()):
            raise ValueError("ECMWF daily precipitation must end at 00:00 UTC to match ERA5 daily fields")
        # The accumulation ending at midnight belongs to the preceding UTC calendar day.
        return end_times - np.timedelta64(1, "D")

    @staticmethod
    def eligible_forecast_indices(
        da: xr.DataArray,
        verification_years: Collection[int] | None = None,
    ) -> list[int]:
        dates: xr.DataArray = ECMWFReader._verification_dates(da.coords["valid_time"])
        if verification_years is None:
            return list(range(dates.sizes["time"]))
        covered_days: NDArray[np.bool_] = np.isin(dates.dt.year.values, tuple(verification_years))
        return np.flatnonzero(covered_days.all(axis=1)).tolist()

    def accumulated_tp_to_daily_totals(self, da: xr.DataArray) -> xr.DataArray:
        cumulative: xr.DataArray = da.sel(step=self.boundary_steps)
        daily_totals: xr.DataArray = cumulative.diff(dim="step", label="upper")
        assert daily_totals.dims == ("number", "time", "step", "latitude", "longitude")
        valid_time: xr.DataArray = da["valid_time"].sel(step=self.output_steps)
        return daily_totals.assign_coords(
            valid_time=valid_time, verification_date=self._verification_dates(valid_time),
        )

    def read(self) -> xr.DataArray:
        monthly_outputs: list[xr.DataArray] = []
        for filepath in self.filepaths:
            ds: xr.Dataset = xr.open_dataset(filepath, engine="cfgrib")
            raw_tp: xr.DataArray = ds[self.VAR_NAME]
            output_window: xr.DataArray = raw_tp.sel(step=self.output_steps)
            time_indices: list[int] = self.eligible_forecast_indices(output_window, self.verification_years)
            skipped: int = output_window.sizes["time"] - len(time_indices)
            if skipped:
                print(
                    f"Skipped {skipped} starts in {filepath.name} because ERA5 observations "
                    "or detrending state are unavailable for part of the verification window."
                )
            if not time_indices:
                continue
            da: xr.DataArray = raw_tp.isel(time=time_indices)
            da = self.accumulated_tp_to_daily_totals(da)
            # Daily kg m^-2 is daily mm of water equivalent. Convert to mean hourly depth in metres.
            da = (da / ERA5_TP_TO_DAILY_MM).assign_attrs(units="m")
            da = self.resize(da, self.target_latitudes, self.target_longitudes)
            monthly_outputs.append(da.clip(min=0, keep_attrs=True))
            print(f"Read: {filepath}")
        if not monthly_outputs:
            raise ValueError("No ECMWF forecasts have verification data for their full output window")
        return xr.concat(objs=monthly_outputs, dim="time")


class ECMWFPreprocessor:

    def __init__(self, train_metadata: MetaData) -> None:
        assert train_metadata.dataset_name == "era5"
        assert train_metadata.split == "train"
        self.train_metadata: MetaData = train_metadata
        self.var_name: str = train_metadata.output_vars[0]
        self.sim_id: str = train_metadata.sim_ids[0]
        self.H, self.W = train_metadata.resolution
        self.functional_transform = FunctionalTransform(train_metadata)
        mask_path: Path = PrecipitationMask.state_path(train_metadata, self.sim_id)
        self.precipitation_mask: NDArray[np.bool_] = PrecipitationMask.load_mask(
            mask_path, train_metadata.resolution,
        ).numpy()

        state: dict[int, TrendLine] = torch.load(
            f=Detrender.state_path(train_metadata, self.var_name, self.sim_id),
            weights_only=True,
            map_location="cpu",
        )
        expected_years: set[int] = set(range(
            train_metadata.detrend_start_year,
            train_metadata.detrend_end_year + 1,
        ))
        if set(state) != expected_years:
            raise ValueError("Detrending state does not cover the configured target years")
        self.trend_lines: dict[int, TrendLine] = {
            int(year): {
                "window_start_year": int(line["window_start_year"]),
                "window_end_year": int(line["window_end_year"]),
                "a": line["a"].to(dtype=torch.float64),
                "b": line["b"].to(dtype=torch.float64),
            }
            for year, line in state.items()
        }
        self.seasonal_cycle: NDArray[np.float32] = torch.load(
            f=SeasonalCycle.state_path(train_metadata, self.var_name, self.sim_id),
            weights_only=True,
            map_location="cpu",
        ).numpy().astype(np.float32, copy=False)
        self.standard_deviation: NDArray[np.float32] = torch.load(
            f=Standardization.state_path(train_metadata, self.var_name, self.sim_id),
            weights_only=True,
            map_location="cpu",
        ).numpy().astype(np.float32, copy=False)
        assert all(
            line["a"].shape == line["b"].shape == (self.H, self.W)
            for line in self.trend_lines.values()
        )
        assert self.seasonal_cycle.shape == (365, self.H, self.W)
        assert self.standard_deviation.shape == (365, self.H, self.W)

    def preprocess_predictions(self, da: xr.DataArray) -> xr.DataArray:
        required_dims: tuple[str, ...] = ("number", "time", "step", "latitude", "longitude")
        assert da.dims == required_dims, f"Expected dims {required_dims}, got {da.dims}"
        dates: xr.DataArray = da.coords["verification_date"]
        feb29_mask: NDArray[np.bool_] = (
            (dates.dt.month.values == 2) & (dates.dt.day.values == 29)
        )
        keep_mask: NDArray[np.bool_] = ~np.any(feb29_mask, axis=1)
        keep_indices: NDArray[np.int64] = np.flatnonzero(keep_mask).astype(np.int64, copy=False)
        da = da.isel(time=keep_indices)
        n_members: int = da.sizes["number"]
        n_samples: int = da.sizes["time"]
        n_output_days: int = da.sizes["step"]
        assert da.shape == (n_members, n_samples, n_output_days, self.H, self.W), (
            "Unexpected prediction shape: "
            f"expected {(n_members, n_samples, n_output_days, self.H, self.W)}, got {da.shape}"
        )
        dates = da.coords["verification_date"]
        assert dates.shape == (n_samples, n_output_days)
        flattened: xr.DataArray = da.transpose("time", "step", "number", "latitude", "longitude").stack(
            sample=("time", "step", "number")
        ).transpose("sample", "latitude", "longitude")
        assert flattened.shape == (n_samples * n_output_days * n_members, self.H, self.W)
        flat_dates: xr.DataArray = dates.expand_dims(number=da.coords["number"]).transpose(
            "time", "step", "number"
        ).stack(sample=("time", "step", "number"))
        assert flat_dates.shape == (n_samples * n_output_days * n_members,)
        processed: xr.DataArray = self._preprocess(da=flattened, valid_time=flat_dates)
        output: xr.DataArray = processed.unstack("sample").transpose("number", "time", "step", "latitude", "longitude")
        output = output.assign_coords(valid_time=da.coords["valid_time"], verification_date=dates)
        assert output.shape == (n_members, n_samples, n_output_days, self.H, self.W)
        assert output.coords["verification_date"].dims == ("time", "step")
        return output

    def preprocess_groundtruths(self, da: xr.DataArray) -> xr.DataArray:
        required_dims: tuple[str, ...] = ("valid_time", "latitude", "longitude")
        assert da.dims == required_dims, f"Expected dims {required_dims}, got {da.dims}"
        da = ERA5Utilities.dropfeb29(da)
        n_valid_times: int = da.sizes["valid_time"]
        assert da.shape == (n_valid_times, self.H, self.W), (
            f"Unexpected groundtruth shape: expected {(n_valid_times, self.H, self.W)}, got {da.shape}"
        )
        valid_time: xr.DataArray = da.coords["valid_time"]
        assert valid_time.shape == (n_valid_times,)
        flattened: xr.DataArray = da.rename(valid_time="sample")
        processed: xr.DataArray = self._preprocess(da=flattened, valid_time=valid_time)
        return processed.rename(sample="valid_time")

    def _preprocess(self, da: xr.DataArray, valid_time: xr.DataArray) -> xr.DataArray:
        required_dims: tuple[str, ...] = ("sample", "latitude", "longitude")
        assert da.dims == required_dims, f"Expected dims {required_dims}, got {da.dims}"
        n_samples: int = da.sizes["sample"]
        assert da.shape == (n_samples, self.H, self.W), (
            f"Unexpected flattened shape: expected {(n_samples, self.H, self.W)}, got {da.shape}"
        )
        assert valid_time.shape == (n_samples,), (
            f"Unexpected valid_time shape: expected {(n_samples,)}, got {valid_time.shape}"
        )
        months: NDArray[np.int64] = valid_time.dt.month.values.astype(np.int64)
        years: NDArray[np.float32] = valid_time.dt.year.values.astype(np.float32)
        dayofyears: NDArray[np.int64] = valid_time.dt.dayofyear.values.astype(np.int64)
        leap_day_offset = valid_time.dt.is_leap_year.values & (months > 2)
        day_index: NDArray[np.int64] = dayofyears - 1 - leap_day_offset.astype(np.int64)
        assert np.all((0 <= day_index) & (day_index < 365))

        trend: NDArray[np.float32] = self._compute_trend(years=years)
        seasonal_cycle: NDArray[np.float32] = self.seasonal_cycle[day_index]
        standard_deviation: NDArray[np.float32] = self.standard_deviation[day_index]
        assert trend.shape == seasonal_cycle.shape == standard_deviation.shape == (n_samples, self.H, self.W)

        input_array: NDArray[np.float32] = da.values.astype(np.float32)
        assert input_array.shape == (n_samples, self.H, self.W)
        transformed: torch.Tensor = self.functional_transform.transform(
            torch.from_numpy(input_array), var_name=self.var_name,
        )
        anomaly: NDArray[np.float32] = transformed.numpy() - trend - seasonal_cycle
        # A zero training standard deviation uses a unit scale.
        np.divide(anomaly, standard_deviation, out=anomaly, where=standard_deviation != 0)
        anomaly[:, self.precipitation_mask] = 0
        return da.copy(data=anomaly)

    def _compute_trend(self, years: NDArray[np.float32]) -> NDArray[np.float32]:
        assert years.ndim == 1
        target_years: NDArray[np.int64] = years.astype(np.int64)
        if not np.array_equal(years, target_years):
            raise ValueError("Trend target years must be integers")
        trend: NDArray[np.float32] = np.empty(
            (years.shape[0], self.H, self.W), dtype=np.float32,
        )
        unique_years: NDArray[np.int64] = np.unique(target_years)
        for target_year in unique_years:
            year: int = int(target_year)
            if year not in self.trend_lines:
                raise KeyError(f"No detrending line for target year {year}")
            line: TrendLine = self.trend_lines[year]
            a: NDArray[np.float64] = line["a"].numpy()
            b: NDArray[np.float64] = line["b"].numpy()
            trend[target_years == year] = a + year * b
        return trend


class ECMWFGenerator:

    def __init__(
        self,
        groundtruth_path: str | Path,
        prediction_path: str | Path,
        metadata: MetaData,
        train_metadata: MetaData,
        from_year: int,
        to_year: int,
    ) -> None:
        assert metadata.dataset_name == "era5"
        assert metadata.split == "test"
        assert len(metadata.output_vars) == 1

        self.metadata: MetaData = metadata
        if metadata.n_output_days <= 0 or metadata.n_output_days % 7 != 0:
            raise ValueError("n_output_days must be positive and divisible by 7")
        self.n_output_weeks: int = metadata.n_output_days // 7
        self.output_name: str = metadata.output_vars[0]
        self.groundtruth_path: Path = Path(groundtruth_path)
        self.prediction_path: Path = Path(prediction_path)
        self.from_year: int = from_year
        self.to_year: int = to_year
        self.preprocessor: ECMWFPreprocessor = ECMWFPreprocessor(train_metadata=train_metadata)
        self.model_name: str = "ECMWFS2S"
        self.tropical_lats: tuple[float, float] = (-25.0, 25.0) # fixed
        self.mse = GeographicalMSE(
            landmask_path=metadata.landmask_path.as_posix(),
            tropical_lats=self.tropical_lats,
        )
        self.mae = GeographicalMAE(
            landmask_path=metadata.landmask_path.as_posix(),
            tropical_lats=self.tropical_lats,
        )
        self.n_members, self.n_samples, self.n_output_days, self.H, self.W = self.prediction_tensor.shape
        assert (self.H, self.W) == metadata.resolution

    @cached_property
    def verification_dates_by_sample(self) -> NDArray[np.datetime64]:
        dates: xr.DataArray = self.prediction_array.coords["verification_date"]
        assert dates.dims == ("time", "step")
        assert dates.shape == (self.n_samples, self.n_output_days)
        return dates.values.astype("datetime64[D]")

    @cached_property
    def prediction_years(self) -> list[int]:
        years: NDArray[np.datetime64] = self.verification_dates_by_sample.astype("datetime64[Y]")
        return (np.unique(years).astype(np.int64) + 1970).tolist()

    def _era5_truth_path(self, year: int) -> Path:
        return self.groundtruth_path / self.output_name / f"{self.output_name}_{year}.nc"

    @cached_property
    def era5_truth(self) -> dict[np.datetime64, torch.Tensor]:
        result: dict[np.datetime64, torch.Tensor] = {}
        for year in self.prediction_years:
            filepath: Path = self._era5_truth_path(year)
            with xr.open_dataarray(filepath, engine="netcdf4") as observations:
                if not all(
                    np.array_equal(observations[axis].values, self.prediction_array[axis].values)
                    for axis in ("latitude", "longitude")
                ):
                    raise ValueError(f"ERA5 verification grid differs from the ECMWF output grid in {filepath}")
                da: xr.DataArray = observations.load()
            ERA5Utilities.validate_complete_data(da=da, var_name=self.output_name, year=year)
            da = self.preprocessor.preprocess_groundtruths(da=da)
            tensor: torch.Tensor = torch.from_numpy(da.values.astype(np.float32))
            assert tensor.shape == (365, self.H, self.W)
            dates = da.coords["valid_time"].values.astype("datetime64[D]")
            for day_idx, date_value in enumerate(dates):
                record: torch.Tensor = tensor[day_idx]
                assert record.shape == (self.H, self.W)
                result[date_value] = record
        return result

    @cached_property
    def prediction_array(self) -> xr.DataArray:
        verification_years: set[int] = {
            year for year in self.preprocessor.trend_lines
            if year >= self.from_year and self._era5_truth_path(year).is_file()
        }
        if not verification_years:
            raise FileNotFoundError("No ERA5 precipitation arrays with detrending state are available for verification")
        with xr.open_dataarray(self._era5_truth_path(min(verification_years)), engine="netcdf4") as reference:
            target_latitudes: NDArray[np.float64] = reference.latitude.values.astype(np.float64, copy=False)
            target_longitudes: NDArray[np.float64] = reference.longitude.values.astype(np.float64, copy=False)
        reader: ECMWFReader = ECMWFReader(
            root=self.prediction_path.as_posix(),
            n_lead_days=self.metadata.n_lead_days,
            n_output_days=self.metadata.n_output_days,
            target_latitudes=target_latitudes,
            target_longitudes=target_longitudes,
            from_year=self.from_year,
            to_year=self.to_year,
            verification_years=verification_years,
        )
        predictions: xr.DataArray = reader.read()
        predictions = self.preprocessor.preprocess_predictions(da=predictions)
        expected_shape: tuple[int, int, int, int, int] = (
            predictions.sizes["number"],
            predictions.sizes["time"],
            self.metadata.n_output_days,
            self.metadata.resolution[0],
            self.metadata.resolution[1],
        )
        assert predictions.shape == expected_shape, (
            "Unexpected raw ECMWF-S2S prediction shape: "
            f"expected {expected_shape}, got {predictions.shape}"
        )
        return predictions

    @cached_property
    def prediction_tensor(self) -> torch.Tensor:
        tensor: torch.Tensor = torch.from_numpy(self.prediction_array.values.astype(np.float32))
        assert tensor.ndim == 5 # n_members, n_samples, n_output_days, H, W
        return tensor

    @staticmethod
    def _to_datetime(value: np.datetime64) -> dt.datetime:
        timestamp_us: int = int(value.astype("datetime64[us]").astype(np.int64))
        return dt.datetime(1970, 1, 1) + dt.timedelta(microseconds=timestamp_us)

    def get_sample_info(self, sample_id: int, week_idx: int) -> SampleInfo:
        start = week_idx * 7
        return self._sample_info(sample_id, start, start + 6)

    def _sample_info(self, sample_id: int, first_day: int, last_day: int) -> SampleInfo:
        dates: NDArray[np.datetime64] = self.verification_dates_by_sample[sample_id]
        init_time: np.datetime64 = self.prediction_array.coords["time"].values[sample_id]
        init_dt: dt.datetime = self._to_datetime(init_time)
        out_start_dt: dt.datetime = self._to_datetime(dates[first_day])
        out_end_dt: dt.datetime = self._to_datetime(dates[last_day])
        return SampleInfo(
            sim_id="ecmwf",
            in_startdate=init_dt.strftime("%Y/%m/%d"),
            in_enddate=init_dt.strftime("%Y/%m/%d"),
            out_startdate=out_start_dt.strftime("%Y/%m/%d"),
            out_enddate=out_end_dt.strftime("%Y/%m/%d"),
        )

    def get_prediction(self, sample_id: int, week_idx: int) -> torch.Tensor:
        start: int = week_idx * 7
        daily: torch.Tensor = self.prediction_tensor[:, sample_id, start:start + 7]
        return daily.mean(dim=1)

    def get_groundtruth(self, sample_id: int, week_idx: int) -> torch.Tensor:
        dates: NDArray[np.datetime64] = self.verification_dates_by_sample[sample_id]
        start: int = week_idx * 7
        tensors = [self._daily_groundtruth(date) for date in dates[start:start + 7]]
        groundtruth: torch.Tensor = torch.stack(tensors, dim=0)
        assert groundtruth.shape == (7, self.H, self.W)
        return groundtruth.mean(dim=0)

    def _daily_groundtruth(self, date: np.datetime64) -> torch.Tensor:
        if date not in self.era5_truth:
            raise KeyError(f"Missing ERA5 groundtruth for verification date {date}")
        return self.era5_truth[date]

    def _make_filename_prefix(self, sampleinfo: SampleInfo) -> str:
        prefix: str = (
            f"{self.model_name}_{self.output_name}_{sampleinfo.sim_id}_"
            f"{sampleinfo.in_startdate}{sampleinfo.in_enddate}_"
            f"{sampleinfo.out_startdate}{sampleinfo.out_enddate}"
        )
        return prefix.replace("/", "")

    def generate(self, target_dir: str | Path) -> None:
        """Export daily fields and weekly averages under the dataset output directory."""
        dataset_dir = Path(target_dir)
        daily_io = TorchDictIO(dirpath=(dataset_dir / "daily" / "tensors").as_posix())
        weekly_io = TorchDictIO(dirpath=(dataset_dir / "weekly" / "tensors").as_posix())
        for sample_id in range(self.n_samples):
            for day_idx, date in enumerate(self.verification_dates_by_sample[sample_id]):
                self._save_period(
                    daily_io, self._sample_info(sample_id, day_idx, day_idx),
                    self.prediction_tensor[:, sample_id, day_idx], self._daily_groundtruth(date),
                    period="day", lead=self.metadata.n_lead_days + day_idx + 1,
                )
            for week_idx in range(self.n_output_weeks):
                self._save_period(
                    weekly_io, self.get_sample_info(sample_id, week_idx),
                    self.get_prediction(sample_id, week_idx), self.get_groundtruth(sample_id, week_idx),
                    period="week", lead=self.metadata.n_lead_days // 7 + week_idx + 1,
                )

    def _forecast_metrics(self, prediction: torch.Tensor, groundtruth: torch.Tensor) -> dict[str, float]:
        metrics: dict[str, float] = {}
        regions = ("global", "tropical", "extratropical")
        for name, metric in (("mse", self.mse), ("mae", self.mae)):
            values = metric(prediction=prediction, groundtruth=groundtruth)
            for region, value in zip(regions, values):
                metrics[f"{region}_{name}"] = value.item()
        for region in regions:
            metrics[f"{region}_rmse"] = metrics[f"{region}_mse"] ** 0.5
        return metrics

    def _save_period(
        self,
        torchio: TorchDictIO,
        sampleinfo: SampleInfo,
        prediction: torch.Tensor,
        groundtruth: torch.Tensor,
        *,
        period: Literal["day", "week"],
        lead: int,
    ) -> None:
        assert prediction.shape == (self.n_members, self.H, self.W)
        assert groundtruth.shape == (self.H, self.W)
        prefix = self._make_filename_prefix(sampleinfo) + f"_{period}{lead:02d}"
        metadata: dict[str, Any] = {
            # Daily fields can share storage with the entire ERA5 year.
            "groundtruth": groundtruth.clone(),
            "model_name": self.model_name,
            "output_name": self.output_name,
            "sim_id": sampleinfo.sim_id,
            "in_startdate": sampleinfo.in_startdate,
            "in_enddate": sampleinfo.in_enddate,
            "out_startdate": sampleinfo.out_startdate,
            "out_enddate": sampleinfo.out_enddate,
            f"forecast_{period}": lead,
            "averaging_days": 1 if period == "day" else 7,
            "tropical_lats": self.tropical_lats,
            "ensemble_size": self.n_members,
            "prefix": prefix,
        }
        for member_idx, member in enumerate(prediction):
            suffix = f"ens_{member_idx:04d}.pt"
            result = {
                **metadata,
                "prediction": member.clone(),
                "error_map": groundtruth - member,
                **self._forecast_metrics(member, groundtruth),
                "ensemble_member": member_idx + 1,
                "ensemble_stat": "member",
                "suffix": suffix,
            }
            torchio.save(obj=result, filename=f"{prefix}_{suffix}")

        ensemble_mean = prediction.mean(dim=0)
        ensemble_var = prediction.var(dim=0, unbiased=self.n_members > 1)
        percentages = (1, 5, 10, 25, 50, 75, 90, 95, 99)
        probabilities = prediction.new_tensor(percentages) / 100
        quantiles = prediction.quantile(q=probabilities, dim=0)
        quantile_fields = {f"ensemble_q{percent:03d}": value for percent, value in zip(percentages, quantiles)}
        suffix = "ens_aggregate.pt"
        result = {
            **metadata,
            "ensemble_mean": ensemble_mean,
            "ensemble_std": ensemble_var.sqrt(),
            "ensemble_var": ensemble_var,
            **quantile_fields,
            "error_mean_frame": groundtruth - ensemble_mean,
            "error_q050_frame": groundtruth - quantile_fields["ensemble_q050"],
            **self._forecast_metrics(ensemble_mean, groundtruth),
            "ensemble_member": -1,
            "ensemble_stat": "aggregate",
            "suffix": suffix,
        }
        torchio.save(obj=result, filename=f"{prefix}_{suffix}")


def main() -> None:
    parser: ArgumentParser = ArgumentParser()
    parser.add_argument("--fromyear", type=int, required=True)
    parser.add_argument("--toyear", type=int, required=True)
    args: Namespace = parse_config_args(parser)
    assert args.fromyear <= args.toyear, "fromyear must be <= toyear"

    dataset: str = "era5"
    model_config: ECMWFS2SConfig = ECMWFS2SConfig()
    ecmwf_metadata: MetaData = MetaData(dataset_name=dataset, split="test")
    era5_metadata: MetaData = MetaData(dataset_name=dataset, split="train")
    # To save memory:
    for year in range(args.fromyear, args.toyear + 1, 1):
        generator = ECMWFGenerator(
            groundtruth_path=model_config.groundtruth_path,
            prediction_path=model_config.prediction_path,
            metadata=ecmwf_metadata,
            train_metadata=era5_metadata,
            from_year=year,
            to_year=year,
        )
        generator.generate(target_dir=model_config.target_path / dataset)


if __name__ == "__main__":
    main()


# python -m scripts.export_ecmwf --fromyear=2021 --toyear=2025
