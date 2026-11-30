import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_preprocessing import clean_and_aggregate_weather, clean_energy, fix_day_month_swap  # noqa: E402


def test_splits_exist_and_chronological():
    splits_dir = Path("data/splits")
    train = pd.read_parquet(splits_dir / "train.parquet")
    val = pd.read_parquet(splits_dir / "val.parquet")
    test = pd.read_parquet(splits_dir / "test.parquet")

    # 1. Row counts sum to 35,064 (no rows duplicated or dropped during left join)
    assert len(train) + len(val) + len(test) == 35064

    # 2. Strict chronological ordering
    assert train["time"].max() < val["time"].min()
    assert val["time"].max() < test["time"].min()

    # 3. No NaNs in key target or weather features
    for split in (train, val, test):
        assert not split["total load actual"].isna().any()
        assert not split["temp_mean"].isna().any()


def test_leakage_free_float32_standardization():
    splits_dir = Path("data/splits")
    feature_cols = ["temp_mean", "pressure_mean", "humidity_mean", "wind_speed_mean"]

    # Parquet projection pushdown
    X_train = np.ascontiguousarray(
        pd.read_parquet(splits_dir / "train.parquet", columns=feature_cols).to_numpy(),
        dtype=np.float32,
    )
    X_val = np.ascontiguousarray(
        pd.read_parquet(splits_dir / "val.parquet", columns=feature_cols).to_numpy(),
        dtype=np.float32,
    )

    mu = X_train.mean(axis=0, keepdims=True)
    sd = X_train.std(axis=0, keepdims=True) + np.float32(1e-8)

    X_train_std = (X_train - mu) / sd
    X_val_std = (X_val - mu) / sd

    assert X_train_std.dtype == np.float32
    assert X_val_std.dtype == np.float32
    assert not np.isnan(X_train_std).any()
    assert np.allclose(X_train_std.mean(axis=0), 0.0, atol=1e-3)


def test_fix_day_month_swap():
    df = pd.DataFrame({
        "time": ["2016-02-06 10:00:00+01:00", "2016-06-02 10:00:00+02:00", "2016-02-15 10:00:00+01:00"],
        "total load actual": [1.0, 2.0, 3.0],
        "price actual": [10.0, 20.0, 30.0],
    })
    out = fix_day_month_swap(df)
    assert out["total load actual"].tolist() == [2.0, 1.0, 3.0]  # day 15 cannot be swapped
    assert out["price actual"].tolist() == [10.0, 20.0, 30.0]


def _weather(n_hours: int = 48) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    t = pd.date_range("2016-01-01", periods=n_hours, freq="h", tz="UTC")
    return pd.concat(
        pd.DataFrame({
            "dt_iso": t.astype(str), "city_name": city, "temp": rng.normal(290, 5, n_hours),
            "temp_min": 285.0, "temp_max": 295.0, "pressure": rng.normal(1015, 5, n_hours),
            "humidity": 60.0, "wind_speed": rng.uniform(0, 10, n_hours), "clouds_all": 20.0,
        })
        for city in (" Barcelona", "Madrid")
    ).reset_index(drop=True)


def test_weather_cleaning_ignores_rows_after_train():
    df = _weather()
    times = pd.to_datetime(df["dt_iso"], utc=True)
    train_end_time = times.iloc[29]
    changed = df.copy()
    later = times > train_end_time
    changed.loc[later, ["temp", "pressure", "wind_speed"]] += 15.0
    base = clean_and_aggregate_weather(df, train_end_time)
    out = clean_and_aggregate_weather(changed, train_end_time)
    is_train = base["time"] <= train_end_time
    pd.testing.assert_frame_equal(base[is_train], out[is_train])
    # The deviation is centred on the training period, not on the whole table.
    assert abs(base.loc[is_train, "temp_dev_mean"].mean()) < 1e-9
    assert abs(base["temp_dev_mean"].mean()) > 1e-3


def test_gaps_are_filled_from_the_past_of_the_same_city():
    df = _weather()
    i = df.index[df["city_name"] == "Madrid"][10]
    df.loc[i, "pressure"] = 0.0  # impossible reading
    out = clean_and_aggregate_weather(df, pd.to_datetime(df["dt_iso"], utc=True).max())
    expected = (df.loc[10, "pressure"] + df.loc[i - 1, "pressure"]) / 2
    assert np.isclose(out["pressure_mean"].iloc[10], expected)


def test_saved_temp_deviation_uses_train_mean_only():
    splits = {k: pd.read_parquet(f"data/splits/{k}.parquet") for k in ("train", "val", "test")}
    train = splits["train"]
    for split in splits.values():
        assert np.allclose(split["temp_mean"] - split["temp_dev_mean"], train["temp_mean"].mean())


def test_energy_gaps_are_forward_filled():
    drop_cols = [
        "generation hydro pumped storage aggregated", "forecast wind offshore eday ahead",
        "generation fossil coal-derived gas", "generation fossil oil shale", "generation fossil peat",
        "generation geothermal", "generation marine", "generation wind offshore",
    ]
    df = pd.DataFrame({
        "time": ["2016-01-01 00:00:00+01:00", "2016-01-01 01:00:00+01:00", "2016-01-01 02:00:00+01:00"],
        "total load actual": [100.0, np.nan, 300.0],
        **{c: 0.0 for c in drop_cols},
    })
    assert clean_energy(df)["total load actual"].tolist() == [100.0, 100.0, 300.0]
    df.loc[0, "total load actual"] = np.nan  # no past value exists, so it must not be filled from the future
    with pytest.raises(AssertionError):
        clean_energy(df)
