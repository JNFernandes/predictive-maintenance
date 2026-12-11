"""AzurePdMDataset: this project's BaseDataset.

ingest   -> load the 5 raw CSVs (versioned by DVC)
validate -> check columns, values and the hourly grid
split    -> build the prediction grid (one row per machine every 3 h), the label
            "fails within the next 24 h", and a time-based split with gaps

Run:  uv run python -m predictive_maintenance.dataset
"""

import hashlib
import logging

import numpy as np
import pandas as pd
from mlops_platform.core.interfaces import BaseDataset, DataSplits

from predictive_maintenance.config import PdMConfig
from predictive_maintenance.features import build_features, feature_columns, hourly_signals

log = logging.getLogger(__name__)


def hours(n: int) -> pd.Timedelta:
    """A time span of n hours (this form avoids a NumPy deprecation warning)."""
    return pd.Timedelta(n, unit="h")


# The columns each raw file must have
FILES = {
    "telemetry": ["datetime", "machineID", "volt", "rotate", "pressure", "vibration"],
    "errors": ["datetime", "machineID", "errorID"],
    "maint": ["datetime", "machineID", "comp"],
    "failures": ["datetime", "machineID", "failure"],
    "machines": ["machineID", "model", "age"],
}
COMPONENTS = {"comp1", "comp2", "comp3", "comp4"}
ERROR_TYPES = {"error1", "error2", "error3", "error4", "error5"}


class AzurePdMDataset(BaseDataset):
    name = "azure_pdm"

    def __init__(self, config: PdMConfig | None = None):
        self.config = config or PdMConfig()
        self.tables: dict[str, pd.DataFrame] = {}

    # ------------------------------------------------------------------ ingest
    def _path(self, table: str):
        return self.config.raw_dir / f"PdM_{table}.csv"

    def ingest(self) -> None:
        """Load the raw CSVs. They are already on disk, versioned by DVC."""
        missing = [str(self._path(t)) for t in FILES if not self._path(t).exists()]
        if missing:
            raise FileNotFoundError(
                "Raw data not found (run `uv run dvc pull`):\n- " + "\n- ".join(missing)
            )
        for table in FILES:
            df = pd.read_csv(self._path(table))
            if "datetime" in df.columns:
                df["datetime"] = pd.to_datetime(df["datetime"])
            self.tables[table] = df
        log.info("Loaded %s", ", ".join(f"{t}={len(df):,}" for t, df in self.tables.items()))

    # ---------------------------------------------------------------- validate
    def validate(self) -> None:
        """Fail fast if the raw data is unusable."""
        t = self.tables
        problems = [
            f"{table}: missing columns {sorted(set(cols) - set(t[table].columns))}"
            for table, cols in FILES.items()
            if set(cols) - set(t[table].columns)
        ]
        if problems:  # nothing below works without the columns
            raise ValueError("Data validation failed:\n- " + "\n- ".join(problems))

        tel = t["telemetry"]
        if tel.isna().any().any():
            problems.append("telemetry has missing values")
        if tel.duplicated(["machineID", "datetime"]).any():
            problems.append("telemetry has duplicate (machine, hour) rows")
        rows_per_machine = tel.groupby("machineID").size()
        if rows_per_machine.nunique() != 1:
            problems.append(
                f"machines have different numbers of hourly rows "
                f"({rows_per_machine.min()} to {rows_per_machine.max()})"
            )

        known = set(t["machines"].machineID)
        for table in ["telemetry", "errors", "maint", "failures"]:
            unknown = set(t[table].machineID) - known
            if unknown:
                problems.append(f"{table}: unknown machineIDs {sorted(unknown)[:5]}")

        for table, column, allowed in [
            ("failures", "failure", COMPONENTS),
            ("maint", "comp", COMPONENTS),
            ("errors", "errorID", ERROR_TYPES),
        ]:
            unexpected = set(t[table][column]) - allowed
            if unexpected:
                problems.append(f"{table}.{column}: unexpected values {sorted(unexpected)}")

        if problems:
            raise ValueError("Data validation failed:\n- " + "\n- ".join(problems))
        log.info("Validation passed")

    # ------------------------------------------------------------------ grid
    def build_grid(self) -> pd.DataFrame:
        """One row per machine every `stride_hours`, with its label.

        label = 1 if the machine's next failure happens within (now, now + horizon].
        """
        c = self.config
        tel, failures = self.tables["telemetry"], self.tables["failures"]
        first, last = tel.datetime.min(), tel.datetime.max()

        # Keep moments that (a) sit on the stride, (b) have a full look-back behind them,
        # and (c) have a full look-ahead in the data, so their label is known.
        hours_from_start = (tel.datetime - first) // hours(1)
        keep = (
            (hours_from_start % c.stride_hours == 0)
            & (tel.datetime >= first + hours(c.max_lookback_hours))
            & (tel.datetime <= last - hours(c.horizon_hours))
        )
        grid = tel.loc[keep, ["machineID", "datetime"]]

        # For every moment, find the machine's NEXT failure strictly after it
        next_failure = failures.rename(
            columns={"datetime": "next_failure", "failure": "next_component"}
        )[["machineID", "next_failure", "next_component"]]
        grid = pd.merge_asof(
            grid.sort_values("datetime"),
            next_failure.sort_values("next_failure"),
            left_on="datetime",
            right_on="next_failure",
            by="machineID",
            direction="forward",
            allow_exact_matches=False,
        )
        hours_to_failure = (grid.next_failure - grid.datetime) / hours(1)
        grid["label"] = (hours_to_failure <= c.horizon_hours).astype("int8")
        # Which component fails (for a later multi-class model); "none" if label is 0
        grid["component"] = grid.next_component.where(grid.label == 1, "none")

        return (
            grid.drop(columns=["next_failure", "next_component"])
            .sort_values(["machineID", "datetime"])
            .reset_index(drop=True)
        )

    # ----------------------------------------------------------------- split
    def assign_split(self, grid: pd.DataFrame) -> pd.DataFrame:
        """Split by time, leaving a gap before each boundary.

        Rows in the last `max_lookback_hours` before a boundary are dropped, so no
        training row's label (24 h ahead) or look-back window (48 h back) overlaps
        the next period.
        """
        c = self.config
        gap = hours(c.max_lookback_hours)
        t = grid.datetime
        split = pd.Series(None, index=grid.index, dtype="object")
        split[t < c.train_end - gap] = "train"
        split[(t >= c.train_end) & (t < c.validation_end - gap)] = "validation"
        is_test = t >= c.validation_end
        if c.test_end is not None:  # a window: stop where the labels are still unknown
            is_test &= t < c.test_end - hours(c.horizon_hours)
        split[is_test] = "test"
        return grid.assign(split=split).dropna(subset=["split"])

    def add_features(self, grid: pd.DataFrame) -> pd.DataFrame:
        """Add the features (see features.py): everything known at "now", nothing after."""
        rows = build_features(grid, self.tables, self.config)
        log.info("Built %d features: %s", len(feature_columns(rows)), feature_columns(rows))
        return rows

    def split(self) -> DataSplits:
        grid = self.assign_split(self.add_features(self.build_grid()))
        out = self.config.processed_dir
        out.mkdir(parents=True, exist_ok=True)

        paths = {}
        for name in ["train", "validation", "test"]:
            part = grid[grid.split == name].drop(columns="split")
            paths[name] = out / f"{name}.parquet"
            part.to_parquet(paths[name], index=False)
            log.info(
                "%-10s %s → %s   rows=%7s   positives=%5s (%.2f%%)",
                name,
                part.datetime.min().date(),
                part.datetime.max().date(),
                f"{len(part):,}",
                f"{int(part.label.sum()):,}",
                part.label.mean() * 100,
            )
        # Raw hourly signals for sequence models (Step 6), saved next to the splits
        values, machines, first = hourly_signals(self.tables["telemetry"], self.tables["errors"])
        np.savez(out / "hourly.npz", values=values, machines=machines, first=str(first))
        log.info("hourly     signals %s → hourly.npz", values.shape)
        return DataSplits(train=paths["train"], test=paths["test"], validation=paths["validation"])

    # ----------------------------------------------------------- fingerprint
    def fingerprint(self) -> str:
        """md5 over the 5 raw files: changes if any raw value changes."""
        md5 = hashlib.md5()
        for table in sorted(FILES):
            md5.update(self._path(table).read_bytes())
        return md5.hexdigest()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    dataset = AzurePdMDataset()
    print(dataset.run())
    print("fingerprint:", dataset.fingerprint())
