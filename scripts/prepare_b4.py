"""Convert the Ito et al. archive workbook to the arrays used by benchmark B4."""

import argparse
from contextlib import closing
from itertools import chain, islice
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from openpyxl import load_workbook


ROOT = Path(__file__).resolve().parents[1]
WORKBOOK = ROOT / "data" / "raw" / "B4a_Ito2024" / "ExperimentData.XLSX"
OUTPUT = ROOT / "results" / "experiments" / "b4_parsed_cache.npz"


def read_observations(path):
    """Read the recorded values in their published units, preserving channel order."""
    arrays = {}
    with closing(load_workbook(path, read_only=True, data_only=True)) as wb:
        for index, sheet in enumerate(("Experiment I", "Experiment II", "Experiment III"), 1):
            rows = wb[sheet].iter_rows(values_only=True)
            header = list(islice(rows, 16))
            channels = np.asarray(header[7][1:], dtype=str)
            if (header[7][0] != "CH id" or header[15][0] != "Time(sec)"
                    or len(channels) != 42 or list(channels[-3:]) != ["inj-pre", "x-pre", "y-pre"]):
                raise ValueError(f"{sheet}: unexpected channel layout")
            if index > 1 and not np.array_equal(channels, arrays["ch_names"]):
                raise ValueError(f"{sheet}: channel names differ from Experiment I")
            values = np.fromiter(chain.from_iterable(rows), dtype=np.float64)
            count = int(header[5][1])
            if values.size != count * 43 or not np.isfinite(values).all():
                raise ValueError(f"{sheet}: missing or invalid measured values for {count} samples")
            values = values.reshape(count, 43)
            prefix = f"exp{index}_"
            arrays[prefix + "t"] = values[:, 0]
            arrays[prefix + "strain"] = values[:, 1:40]
            arrays[prefix + "pinj"] = values[:, 40]
            arrays[prefix + "sx"] = values[:, 41]
            arrays[prefix + "sy"] = values[:, 42]
            arrays["ch_names"] = channels
    return arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path, default=WORKBOOK)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    arrays = read_observations(args.workbook)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent, suffix=".npz", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        np.savez_compressed(tmp_path, **arrays)
        tmp_path.replace(args.output)
    finally:
        tmp_path.unlink(missing_ok=True)
    print(f"Wrote {len(arrays)} arrays to {args.output}")


if __name__ == "__main__":
    main()
