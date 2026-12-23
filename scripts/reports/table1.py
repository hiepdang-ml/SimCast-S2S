if __package__:
    from ._samples import matched_sample_keys_by_model, sample_key
else:
    from _samples import matched_sample_keys_by_model, sample_key

from typing import Any
from pathlib import Path

import sys
import json
import numpy as np
from simcast_s2s.common.utils import TorchDictIO


def main(root_string: str) -> str:
    """
    Produce table 1 in the paper as JSON (saved as file and print as string)
    """
    root_path: Path = Path(root_string)
    report: dict[str, Any] = {}

    # Group files by parent directory to avoid rescanning/recomputing per file.
    pt_files: list[Path] = sorted(
        path for path in root_path.rglob("tensors/*.pt")
        if "vae" not in path.as_posix().lower()
    )
    parents: set[Path] = {p.parent for p in pt_files}

    # Keep datasets separate: CESM2 and ERA5 verification samples are not comparable.
    records_by_parent: dict[Path, dict[tuple[str, str, str], dict[str, float]]] = {}
    metrics = ("global_mae", "tropical_mae", "extratropical_mae")
    for parent in sorted(parents):
        dataset_dir = parent.parent
        if dataset_dir.name == "daily":
            continue
        if dataset_dir.name == "weekly":
            report_dir = dataset_dir.parent / "tensors"
        else:
            if dataset_dir / "weekly" / "tensors" in parents:
                continue
            report_dir = parent

        if "diffusion" in parent.as_posix() or "ecmwfs2s" in parent.as_posix():
            filepaths: list[Path] = sorted(parent.glob("*_ens_aggregate.pt"))
        else:
            filepaths = sorted(parent.glob("*.pt"))

        if not filepaths:
            continue

        records: dict[tuple[str, str, str], dict[str, float]] = {}
        torchio = TorchDictIO(dirpath=parent.as_posix())
        for f in filepaths:
            try:
                data = torchio.load(filename=f.name)
            except Exception as err:
                print(f"[table1] skip invalid file: {f} ({err})", file=sys.stderr)
                continue
            key = sample_key(data)
            if key in records:
                raise ValueError(f"Duplicate sample {key} in {parent}")
            records[key] = {metric: float(data[metric]) for metric in metrics}
        records_by_parent[report_dir] = records

    keys_by_dataset = {
        dataset: matched_sample_keys_by_model({
            str(parent.relative_to(root_path)): records
            for parent, records in records_by_parent.items()
            if parent.parent.name == dataset
        })
        for dataset in sorted({parent.parent.name for parent in records_by_parent})
    }
    for parent, records in records_by_parent.items():
        directories = parent.relative_to(root_path).parts
        keys = keys_by_dataset[parent.parent.name][str(parent.relative_to(root_path))]
        print(f"[table1] {parent}: matched samples={len(keys)}")
        global_mae_values = [records[key]["global_mae"] for key in keys]
        tropical_mae_values = [records[key]["tropical_mae"] for key in keys]
        extratropical_mae_values = [records[key]["extratropical_mae"] for key in keys]

        node: dict[str, Any] = report
        for d in directories:
            node = node.setdefault(d, {})

        node["global_mean_mae"] = np.mean(global_mae_values).item()
        node["global_std_mae"] = np.std(global_mae_values).item()
        node["tropical_mean_mae"] = np.mean(tropical_mae_values).item()
        node["tropical_std_mae"] = np.std(tropical_mae_values).item()
        node["extratropical_mean_mae"] = np.mean(extratropical_mae_values).item()
        node["extratropical_std_mae"] = np.std(extratropical_mae_values).item()

    report_string: str = json.dumps(report)
    with open(root_path.joinpath("table1.json"), mode="w") as report_path:
        report_path.write(report_string)

    return report_string


if __name__ == "__main__":
    from argparse import ArgumentParser, Namespace
    parser: ArgumentParser = ArgumentParser()
    parser.add_argument("--root", type=str, required=True)
    args: Namespace = parser.parse_args()
    assert isinstance(args.root, str)
    main(args.root)

# Example: python -m scripts.reports.table1 --root="/scratch/zgp2ps/s2s_results/"
