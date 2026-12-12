"""Project settings: where the data lives and how prediction rows are built."""

from dataclasses import dataclass, field, replace
from pathlib import Path

import pandas as pd
from mlops_platform.config import settings


@dataclass
class PdMConfig:
    # Where the data lives (inside THIS project, found via its pyproject.toml)
    raw_dir: Path = field(default_factory=lambda: settings.data_dir / "raw" / "azure_pdm")
    processed_dir: Path = field(
        default_factory=lambda: settings.data_dir / "processed" / "azure_pdm"
    )

    # The sliding window (see the explorer from the data walkthrough)
    stride_hours: int = 3  # a prediction row every 3 h per machine
    horizon_hours: int = 24  # label: "does it fail within the next 24 h?"
    max_lookback_hours: int = 48  # longest look-back any feature uses (errors: 48 h)

    # Feature windows (from the exploration in Step 2)
    sensor_windows_hours: tuple[int, ...] = (3, 24)  # sensor means / std devs
    error_window_hours: int = 48  # errors arrive 24-48 h before a failure

    # Time split: train < train_end <= validation < validation_end <= test < test_end
    train_end: pd.Timestamp = field(default_factory=lambda: pd.Timestamp("2015-09-01"))
    validation_end: pd.Timestamp = field(default_factory=lambda: pd.Timestamp("2015-11-01"))
    test_end: pd.Timestamp | None = None  # None = until the data ends

    def window_ending(self, month_end: pd.Timestamp) -> "PdMConfig":
        """Sliding window for retraining (Step 9), ending at `month_end`:
        test = the last month, validation = the month before, train = everything earlier.
        Processed files go to their own folder, so the default splits are not overwritten.
        """
        test_start = month_end - pd.DateOffset(months=1)
        return replace(
            self,
            processed_dir=self.processed_dir.with_name(
                f"{self.processed_dir.name}_until_{month_end:%Y-%m}"
            ),
            train_end=test_start - pd.DateOffset(months=1),
            validation_end=test_start,
            test_end=month_end,
        )
