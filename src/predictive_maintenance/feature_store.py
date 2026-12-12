"""Feature store: everything a model may know about a machine at a given hour.

The API receives only (machineID, datetime). This store builds that row's model inputs
with the SAME functions as training (build_features, hourly_signals), so there is no
training/serving skew: the numbers the model sees in production are computed exactly
like the numbers it learned from.

One row contains the inputs of every model type, and each model picks its own columns:
- the 30 tabular features                      (LightGBM, and hybrid MOMENT)
- last 168 h of the 4 sensors (MOMENT_COLUMNS)  (MOMENT)
- last 48 h of the 9 hourly signals (SEQ_COLUMNS) (LSTM)

Here the history comes from the raw files. In a real plant the same class would be fed
by the live sensor stream; the API would not change.
"""

import logging

import numpy as np
import pandas as pd

from predictive_maintenance.config import PdMConfig
from predictive_maintenance.dataset import AzurePdMDataset
from predictive_maintenance.features import KEYS, build_features, feature_columns, hourly_signals
from predictive_maintenance.models.lstm_model import SEQ_COLUMNS, HourlyStore
from predictive_maintenance.models.moment_model import (
    CONTEXT_HOURS,
    moment_frame,
    sensor_windows,
)

log = logging.getLogger(__name__)

HISTORY_HOURS = CONTEXT_HOURS  # the longest look-back of any model (MOMENT: 7 days)


def inputs_for(model, rows: pd.DataFrame) -> pd.DataFrame:
    """Only the columns `model` declares in its MLflow signature (all, if it has none).

    The store's rows carry every model type's inputs; passing only the champion's own
    columns keeps MLflow from warning about the others on every prediction.
    """
    metadata = getattr(model, "metadata", None)
    schema = metadata.get_input_schema() if metadata is not None else None
    return rows if schema is None else rows[schema.input_names()]


class UnknownRequest(ValueError):
    """The store cannot answer: unknown machine, or a time without enough history."""


class FeatureStore:
    def __init__(self, tables: dict[str, pd.DataFrame], config: PdMConfig):
        telemetry = tables["telemetry"]
        # Features for EVERY machine at EVERY hour (training only used every 3rd hour)
        rows = build_features(telemetry[KEYS], tables, config)
        self.feature_names = feature_columns(rows)
        self.features = rows.set_index(KEYS)[self.feature_names].sort_index()

        values, machines, first = hourly_signals(telemetry, tables["errors"])
        self.hourly = HourlyStore(values, machines, first)
        self.first_hour = first + pd.Timedelta(HISTORY_HOURS - 1, unit="h")
        self.last_hour = first + pd.Timedelta(values.shape[1] - 1, unit="h")
        log.info(
            "Feature store ready: %d machines, %s → %s",
            len(machines),
            self.first_hour,
            self.last_hour,
        )

    @classmethod
    def from_raw(cls, config: PdMConfig | None = None) -> "FeatureStore":
        """Load and validate the raw CSVs (same checks as training), then build the store."""
        dataset = AzurePdMDataset(config)
        dataset.ingest()
        dataset.validate()
        return cls(dataset.tables, dataset.config)

    def check(self, requests: pd.DataFrame) -> None:
        """Refuse what we cannot answer correctly, with a message the caller understands."""
        unknown = sorted(set(requests.machineID) - set(self.hourly.machines.tolist()))
        if unknown:
            raise UnknownRequest(f"Unknown machineID: {unknown}")
        off_hour = requests.datetime != requests.datetime.dt.floor("h")
        if off_hour.any():
            raise UnknownRequest("datetime must be on the hour, e.g. 2015-11-05T06:00:00")
        outside = ~requests.datetime.between(self.first_hour, self.last_hour)
        if outside.any():
            raise UnknownRequest(
                f"datetime must be between {self.first_hour} and {self.last_hour} "
                f"(the models need {HISTORY_HOURS} h of history)"
            )

    def tabular(self, keys: pd.DataFrame) -> pd.DataFrame:
        """Only the 30 features (no history windows), e.g. for drift reference data."""
        index = pd.MultiIndex.from_frame(keys[KEYS].reset_index(drop=True))
        return self.features.loc[index].reset_index(drop=True)

    def rows(self, requests: pd.DataFrame) -> pd.DataFrame:
        """(machineID, datetime) per request → one row with every model's inputs."""
        requests = requests[KEYS].reset_index(drop=True)
        requests["datetime"] = pd.to_datetime(requests.datetime)
        self.check(requests)

        tabular = self.tabular(requests)
        m, h = self.hourly.index(requests)
        moment = moment_frame(sensor_windows(self.hourly, m, h))
        sequence = pd.DataFrame(
            self.hourly.windows(m, h).reshape(len(requests), -1).astype(np.float32),
            columns=SEQ_COLUMNS,
        )
        return pd.concat([tabular, moment, sequence], axis=1)
