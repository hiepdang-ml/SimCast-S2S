from pathlib import Path
from typing import Literal, TypeAlias


ForecastResolution: TypeAlias = Literal["daily", "weekly"]


def forecast_tensor_source(dataset_dir: Path, resolution: ForecastResolution = "weekly") -> Path:
    source = dataset_dir / resolution / "tensors"
    legacy_source = dataset_dir / "tensors"
    if resolution == "daily":
        legacy_source /= "daily"
    if legacy_source.is_dir() and not any(source.glob("*.pt")):
        return legacy_source
    return source
