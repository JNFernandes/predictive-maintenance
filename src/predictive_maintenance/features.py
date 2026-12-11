"""Features for each prediction row: everything the model may know at "now".

Every feature looks BACKWARDS only:
- sensors      mean and std dev over the last 3 h and 24 h (windows end at "now")
- errors       how many of each error type in the last 48 h
- maintenance  days since each component was last replaced (strictly before "now")
- machine      model (one-hot) and age

Sensor and error windows are counted in hourly rows, which is safe because
validate() guarantees one row per machine per hour.
"""

import numpy as np
import pandas as pd

from predictive_maintenance.config import PdMConfig

SENSORS = ["volt", "rotate", "pressure", "vibration"]
COMPONENTS = ["comp1", "comp2", "comp3", "comp4"]
ERROR_TYPES = ["error1", "error2", "error3", "error4", "error5"]
MODELS = ["model1", "model2", "model3", "model4"]
KEYS = ["machineID", "datetime"]
NOT_FEATURES = {"machineID", "datetime", "label", "component"}
CHANNELS = SENSORS + ERROR_TYPES


def sensor_features(telemetry: pd.DataFrame, windows: tuple[int, ...]) -> pd.DataFrame:
    """Rolling mean and std dev of each sensor, per machine, over the last `w` hours."""
    tel = telemetry.sort_values(KEYS).reset_index(drop=True)
    out = tel[KEYS].copy()
    by_machine = tel.groupby("machineID")[SENSORS]
    for w in windows:
        rolling = by_machine.rolling(w, min_periods=w)  # the w hours ending at "now"
        mean = rolling.mean().reset_index(level=0, drop=True)
        std = rolling.std().reset_index(level=0, drop=True)
        for s in SENSORS:
            out[f"{s}_mean_{w}h"] = mean[s]
            out[f"{s}_std_{w}h"] = std[s]
    return out


def hourly_error_counts(telemetry: pd.DataFrame, errors: pd.DataFrame) -> pd.DataFrame:
    """One row per machine per hour, with how many of each error type happened."""
    counts = (
        errors.assign(n=1)
        .pivot_table(index=KEYS, columns="errorID", values="n", aggfunc="sum", fill_value=0)
        .reindex(columns=ERROR_TYPES, fill_value=0)
        .reset_index()
    )
    return (
        telemetry[KEYS]
        .merge(counts, on=KEYS, how="left")
        .fillna({e: 0 for e in ERROR_TYPES})
        .sort_values(KEYS)
        .reset_index(drop=True)
    )


def error_features(telemetry: pd.DataFrame, errors: pd.DataFrame, window: int) -> pd.DataFrame:
    """Count of each error type in the last `window` hours (including "now")."""
    hourly = hourly_error_counts(telemetry, errors)
    rolled = (
        hourly.groupby("machineID")[ERROR_TYPES]
        .rolling(window, min_periods=1)
        .sum()
        .reset_index(level=0, drop=True)
    )
    out = hourly[KEYS].copy()
    for e in ERROR_TYPES:
        out[f"{e}_count_{window}h"] = rolled[e].astype("int16")
    return out


def maintenance_features(rows: pd.DataFrame, maint: pd.DataFrame) -> pd.DataFrame:
    """Days since each component's last replacement STRICTLY BEFORE "now".

    Strictly before matters: a failure is followed by a replacement at the same moment,
    and counting it would quietly reveal the failure (leakage).
    NaN means the component was never replaced in the log (LightGBM handles NaN).
    """
    out = rows.sort_values("datetime")
    for comp in COMPONENTS:
        replaced = (
            maint.loc[maint.comp == comp, KEYS]
            .rename(columns={"datetime": "last_replacement"})
            .sort_values("last_replacement")
        )
        out = pd.merge_asof(
            out,
            replaced,
            left_on="datetime",
            right_on="last_replacement",
            by="machineID",
            direction="backward",
            allow_exact_matches=False,
        )
        out[f"days_since_{comp}"] = (out.datetime - out.last_replacement) / pd.Timedelta(
            1, unit="D"
        )
        out = out.drop(columns="last_replacement")
    return out.sort_values(KEYS).reset_index(drop=True)


def machine_features(machines: pd.DataFrame) -> pd.DataFrame:
    """Age plus one column per model (model_1 ... model_4), one row per machine.

    All four model columns always exist, even if the data only contains some models
    (e.g. a single machine sent to the API): the model must always get the same inputs.
    """
    model = pd.Categorical(machines["model"], categories=MODELS)
    one_hot = pd.get_dummies(model, dtype="int8")
    one_hot.columns = [f"model_{m.removeprefix('model')}" for m in MODELS]
    return pd.concat([machines[["machineID", "age"]], one_hot.set_axis(machines.index)], axis=1)


def build_features(
    grid: pd.DataFrame, tables: dict[str, pd.DataFrame], config: PdMConfig
) -> pd.DataFrame:
    """Add every feature to the prediction grid (one row per machine every 3 h)."""
    telemetry = tables["telemetry"]
    rows = grid.merge(sensor_features(telemetry, config.sensor_windows_hours), on=KEYS, how="left")
    rows = rows.merge(
        error_features(telemetry, tables["errors"], config.error_window_hours),
        on=KEYS,
        how="left",
    )
    rows = maintenance_features(rows, tables["maint"])
    rows = rows.merge(machine_features(tables["machines"]), on="machineID", how="left")
    return rows


def feature_columns(df: pd.DataFrame) -> list[str]:
    """The model inputs: every column except identifiers and targets."""
    return [c for c in df.columns if c not in NOT_FEATURES]


def hourly_signals(
    telemetry: pd.DataFrame, errors: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray, pd.Timestamp]:
    """All raw hourly signals as one array (machines × hours × 9 channels).

    This is what a sequence model (LSTM) reads instead of the summary features.
    Returns (values, machine_ids, first_hour).
    """
    hourly = hourly_error_counts(telemetry, errors).merge(
        telemetry[KEYS + SENSORS], on=KEYS, how="left"
    )
    machines = np.sort(hourly.machineID.unique())
    n_hours = len(hourly) // len(machines)  # validate() guarantees equal hours per machine
    values = hourly[CHANNELS].to_numpy(np.float32).reshape(len(machines), n_hours, len(CHANNELS))
    return values, machines, hourly.datetime.min()
