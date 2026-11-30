"""Energy & Weather Data Preprocessing, EDA, and Chronological Split Pipeline.

Implements data cleaning, 4-panel Seaborn EDA figure generation, chronological
Train / Validation / Test splitting, Parquet columnar storage, and leakage-free
float32 standardization.
"""

from dataclasses import dataclass
from pathlib import Path
import time
import matplotlib
matplotlib.use("Agg")  # Non-GUI backend for headless script execution
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


ROOT_DIR = Path(__file__).resolve().parent.parent


@dataclass
class PipelineConfig:
    """Configuration for paths and chronological split ratios."""

    data_dir: Path = ROOT_DIR / "data"
    out_dir: Path = ROOT_DIR / "data/splits"
    plot_dir: Path = ROOT_DIR / "plots"
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    seed: int = 0


def timed(fn):
    """Decorator to measure execution time of pipeline functions."""

    def wrapper(*args, **kwargs):
        t0 = time.perf_counter()
        out = fn(*args, **kwargs)
        print(f"[TIMED] {fn.__name__}: {time.perf_counter() - t0:.4f}s")
        return out

    return wrapper


# "price actual" comes from REE and is the only value column with correct dates.
CORRECTLY_DATED_COLS = ("time", "price actual")

_LOCAL_TZ = "Europe/Madrid"
_HOLIDAY_YEARS = range(2014, 2020)
_FIXED_HOLIDAYS = ["01-01", "01-06", "05-01", "08-15", "10-12", "11-01", "12-06", "12-08", "12-25"]
_EASTER_SUNDAYS = pd.to_datetime(
    ["2014-04-20", "2015-04-05", "2016-03-27", "2017-04-16", "2018-04-01", "2019-04-21"]
)
_SPAIN_HOLIDAYS = pd.to_datetime(
    [f"{y}-{md}" for y in _HOLIDAY_YEARS for md in _FIXED_HOLIDAYS]
).union(_EASTER_SUNDAYS - pd.Timedelta(days=2))


@timed
def fix_day_month_swap(df: pd.DataFrame) -> pd.DataFrame:
    """Restore values whose day and month are swapped in the raw energy file.

    For days 1-12, a value labelled (year, month, day, hour) belongs to
    (year, day, month, hour).
    """
    keys = ["year", "month", "day", "hour", "occurrence"]
    stamp = df["time"].str.extract(r"(?P<year>\d{4})-(?P<month>\d{2})-(?P<day>\d{2}) (?P<hour>\d{2})").astype(int)
    # The hour repeated when DST ends appears twice with the same label.
    stamp["occurrence"] = stamp.groupby(keys[:4]).cumcount()
    is_swapped = (stamp["day"] <= 12) & (stamp["day"] != stamp["month"])
    value_cols = df.columns.difference(CORRECTLY_DATED_COLS, sort=False)

    source = stamp[is_swapped].rename(columns={"month": "day", "day": "month"}).join(df.loc[is_swapped, value_cols])
    target = stamp[is_swapped].reset_index().merge(source, on=keys, how="left", validate="one_to_one", indicator=True)
    assert (target["_merge"] == "both").all(), "Some swapped hours have no matching hour"

    out = df.copy()
    out.loc[target["index"].to_numpy(), value_cols] = target[value_cols].to_numpy()
    print(f"Day/month swap fixed for {is_swapped.sum()} hours")
    return out


@timed
def clean_energy(df: pd.DataFrame) -> pd.DataFrame:
    """Clean energy dataset using method chaining and integrity assertions."""
    before_rows = len(df)
    drop_cols = [
        # 100% NaN columns (35,064 missing)
        "generation hydro pumped storage aggregated",
        "forecast wind offshore eday ahead",
        # All-zero columns
        "generation fossil coal-derived gas",
        "generation fossil oil shale",
        "generation fossil peat",
        "generation geothermal",
        "generation marine",
        "generation wind offshore",
    ]
    out = (
        df.drop(columns=drop_cols)
        .assign(time=lambda d: pd.to_datetime(d["time"], utc=True))
        .sort_values("time")
        .reset_index(drop=True)
        .ffill()
        .assign(
            hour=lambda d: d["time"].dt.hour,
            month=lambda d: d["time"].dt.month,
            dayofweek=lambda d: d["time"].dt.day_of_week,
        )
    )
    assert len(out) == before_rows, f"Row count changed: {before_rows} -> {len(out)}"
    assert out["time"].is_unique, "Energy timestamps must be unique!"
    assert out.isna().sum().sum() == 0, "NaNs remain in cleaned energy table!"
    return out


@timed
def clean_and_aggregate_weather(df: pd.DataFrame, train_end_time: pd.Timestamp) -> pd.DataFrame:
    """Clean 5-city weather data, compute city temperature deviation, and aggregate hourly.

    City mean temperatures use only rows up to ``train_end_time``.
    """
    w = (
        df.assign(
            time=lambda d: pd.to_datetime(d["dt_iso"], utc=True),
            city_name=lambda d: d["city_name"].str.strip().astype("category"),
        )
        .drop_duplicates(subset=["time", "city_name"], keep="first")
        .sort_values(["city_name", "time"])
        .reset_index(drop=True)
    )
    # 5 cities x 35,064 hours = 175,320 rows (3,076 duplicate keys removed)
    expected_rows = w["time"].nunique() * w["city_name"].nunique()
    assert len(w) == expected_rows, f"Expected {expected_rows} rows, got {len(w)}"

    # Mask impossible sensor readings using parenthesized boolean masks and .loc[mask, col]
    bad_pressure = (w["pressure"] < 900) | (w["pressure"] > 1080)
    bad_wind = w["wind_speed"] > 50
    print(f"Weather outliers masked -> pressure: {bad_pressure.sum()}, wind_speed: {bad_wind.sum()}")
    w.loc[bad_pressure, "pressure"] = np.nan
    w.loc[bad_wind, "wind_speed"] = np.nan

    # Forward-fill within each city
    w[["pressure", "wind_speed"]] = w.groupby("city_name", observed=True)[["pressure", "wind_speed"]].ffill()
    assert w[["pressure", "wind_speed"]].notna().all().all(), "NaNs remain in weather after forward-fill!"

    # City temperature deviation from the training-period mean of each city
    is_train = w["time"] <= train_end_time
    city_mean = w.loc[is_train].groupby("city_name", observed=True)["temp"].mean().to_dict()
    w["temp_dev_from_city_mean"] = w["temp"] - w["city_name"].astype(str).map(city_mean)

    # Collapse 5 cities into 1 national hourly lookup row via agg
    weather_hourly = w.groupby("time", as_index=False).agg(
        temp_mean=("temp", "mean"),
        temp_min=("temp_min", "min"),
        temp_max=("temp_max", "max"),
        temp_dev_mean=("temp_dev_from_city_mean", "mean"),
        pressure_mean=("pressure", "mean"),
        humidity_mean=("humidity", "mean"),
        wind_speed_mean=("wind_speed", "mean"),
        clouds_all_mean=("clouds_all", "mean"),
    )
    return weather_hourly


@timed
def plot_eda_four_panel(df: pd.DataFrame, out_path: Path) -> None:
    """Generate and save the 4-panel Seaborn EDA figure."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))

    # 1. Distribution (histplot)
    sns.histplot(data=df, x="total load actual", kde=True, ax=axes[0, 0], color="steelblue")
    axes[0, 0].set_title("1. Distribution: Total Load Actual (MW)")

    # 2. Relationship (scatterplot)
    sample_df = df.iloc[::10]
    sns.scatterplot(
        data=sample_df,
        x="temp_mean",
        y="total load actual",
        hue="hour",
        palette="viridis",
        alpha=0.6,
        ax=axes[0, 1],
    )
    axes[0, 1].set_title("2. Relationship: Mean Temp (K) vs Total Load")

    # 3. Category Comparison (boxplot)
    sns.boxplot(
        data=df,
        x="dayofweek",
        y="price actual",
        hue="dayofweek",
        legend=False,
        ax=axes[1, 0],
        palette="Set2",
    )
    axes[1, 0].set_title("3. Category Comparison: Price Actual by Day of Week (0=Mon)")

    # 4. Correlation Matrix (heatmap)
    corr_cols = [
        "total load actual",
        "total load forecast",
        "price actual",
        "price day ahead",
        "generation solar",
        "generation wind onshore",
        "generation fossil gas",
        "temp_mean",
        "humidity_mean",
        "wind_speed_mean",
    ]
    sns.heatmap(
        df[corr_cols].corr(),
        annot=True,
        fmt=".2f",
        vmin=-1,
        vmax=1,
        cmap="coolwarm",
        ax=axes[1, 1],
    )
    axes[1, 1].set_title("4. Correlation Matrix (Spot Forecast vs Actual!)")

    fig.suptitle("Energy & Weather: 4-Panel EDA Diagnostic Figure", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved 4-panel EDA figure to {out_path}")


@timed
def plot_eda_temporal_patterns(df: pd.DataFrame, out_path: Path) -> None:
    """Generate and save the 2-panel temporal EDA figure (diurnal load & ACF)."""
    local = df["time"].dt.tz_convert(_LOCAL_TZ)
    local_date = local.dt.tz_localize(None).dt.normalize()
    dow = local.dt.day_of_week
    is_hol = local_date.isin(_SPAIN_HOLIDAYS)

    tmp = pd.DataFrame(
        {
            "load": df["total load actual"].to_numpy(),
            "local_hour": local.dt.hour.to_numpy(),
            "day_type": np.where(
                is_hol,
                "National holiday",
                np.where(dow == 6, "Sunday", np.where(dow == 5, "Saturday", "Weekday (Mon-Fri)")),
            ),
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))

    # 1. Mean diurnal load profile by day type
    styles = [
        ("Weekday (Mon-Fri)", "#1f77b4", "-", "o"),
        ("Saturday", "#ff7f0e", "--", "s"),
        ("Sunday", "#2ca02c", "-.", "^"),
        ("National holiday", "#d62728", ":", "D"),
    ]
    ax1 = axes[0]
    for label, color, ls, marker in styles:
        sub = tmp[tmp["day_type"] == label]
        hourly = sub.groupby("local_hour")["load"].mean()
        mean_val = sub["load"].mean()
        ax1.plot(
            hourly.index,
            hourly.values,
            label=f"{label} (mean {mean_val:,.0f} MW)",
            color=color,
            linestyle=ls,
            marker=marker,
            markersize=3.5,
            linewidth=1.8,
        )
    ax1.set_title("1. Mean Diurnal Load Profile by Day Type", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Local hour (Europe/Madrid)")
    ax1.set_ylabel("Mean load (MW)")
    ax1.set_xticks(range(0, 24, 3))
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8.5, loc="lower right", frameon=True)

    # 2. Load autocorrelation function (lags 1-168 h)
    ax2 = axes[1]
    lags = np.arange(1, 169)
    y = df["total load actual"]
    acf_vals = np.array([y.autocorr(lag=int(k)) for k in lags])

    ax2.axvspan(1, 23.5, color="gray", alpha=0.15, label="Unavailable for h=24 (1-23 h)")
    ax2.axvline(24, color="gray", linestyle="--", linewidth=0.9)
    ax2.plot(lags, acf_vals, color="#1f77b4", linewidth=1.6, label="Pearson ACF")

    points = [
        (1, f"Lag 1h ({acf_vals[0]:.3f})", "#4c72b0", (12, 0.025)),
        (24, f"Lag 24h ({acf_vals[23]:.3f})", "#d62728", (12, -0.06)),
        (168, f"Lag 168h ({acf_vals[167]:.3f})", "#d62728", (-62, 0.055)),
    ]
    for lag_k, label_txt, pt_color, offset in points:
        val = acf_vals[lag_k - 1]
        ax2.scatter([lag_k], [val], color=pt_color, zorder=5, s=45)
        ax2.annotate(
            label_txt,
            xy=(lag_k, val),
            xytext=(lag_k + offset[0], val + offset[1]),
            arrowprops=dict(arrowstyle="->", color=pt_color, lw=1.0),
            fontsize=8.5,
            fontweight="bold",
            color=pt_color,
        )

    ax2.set_title("2. Load Autocorrelation Function (Lags 1-168 h)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Lag (hours)")
    ax2.set_ylabel("Autocorrelation")
    ax2.set_xticks([1, 24, 48, 72, 96, 120, 144, 168])
    ax2.set_ylim(0.4, 1.03)
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8.5, loc="lower right", frameon=True)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved temporal EDA figure to {out_path}")


def main() -> None:
    cfg = PipelineConfig()
    _rng = np.random.default_rng(cfg.seed)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    cfg.plot_dir.mkdir(parents=True, exist_ok=True)

    energy_raw = pd.read_csv(cfg.data_dir / "energy_dataset.csv")
    weather_raw = pd.read_csv(cfg.data_dir / "weather_features.csv")
    print(f"Raw shapes -> energy: {energy_raw.shape}, weather: {weather_raw.shape}")

    energy = clean_energy(fix_day_month_swap(energy_raw))

    # Split positions are fixed before any statistic is computed
    n = len(energy)
    train_end = int(n * cfg.train_ratio)
    val_end = int(n * (cfg.train_ratio + cfg.val_ratio))
    train_end_time = energy["time"].iloc[train_end - 1]

    weather_hourly = clean_and_aggregate_weather(weather_raw, train_end_time)

    # Validate 1-to-1 left join contract
    assert weather_hourly["time"].is_unique, "Lookup key time is not unique!"
    before = len(energy)
    merged = energy.merge(weather_hourly, on="time", how="left", validate="one_to_one")
    assert len(merged) == before, f"Merge changed row count: {before} -> {len(merged)}"
    assert merged["temp_mean"].notna().all(), "Some hours have no weather!"
    print(f"Unmatched rows after left join: {merged['temp_mean'].isna().sum()}")
    print(f"Merged shape: {merged.shape}")

    # Generate 4-panel Seaborn EDA figure and 2-panel temporal EDA figure
    plot_eda_four_panel(merged, cfg.plot_dir / "eda_4panel.png")
    plot_eda_temporal_patterns(merged, cfg.plot_dir / "eda_temporal_patterns.png")

    # Chronological Train / Val / Test split (70% / 15% / 15%)
    train_df = merged.iloc[:train_end]
    val_df = merged.iloc[train_end:val_end]
    test_df = merged.iloc[val_end:]

    assert len(train_df) + len(val_df) + len(test_df) == n, "Split sizes do not sum to total!"
    assert train_df["time"].max() < val_df["time"].min() < test_df["time"].min(), "Temporal leakage!"

    # Save splits in both Parquet and CSV formats
    for name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        split_df.to_parquet(cfg.out_dir / f"{name}.parquet", index=False)
        split_df.to_csv(cfg.out_dir / f"{name}.csv", index=False)
        print(f"Saved {name}: {split_df.shape} ({split_df['time'].min()} -> {split_df['time'].max()})")

    # Read narrow feature subset from Parquet, standardize using train statistics, and cast to float32.
    # Generation of the target hour is left out because it is not known when the forecast is made.
    feature_cols = [
        "temp_mean",
        "pressure_mean",
        "humidity_mean",
        "wind_speed_mean",
    ]
    X_train_raw = pd.read_parquet(cfg.out_dir / "train.parquet", columns=feature_cols).to_numpy()
    X_val_raw = pd.read_parquet(cfg.out_dir / "val.parquet", columns=feature_cols).to_numpy()
    X_test_raw = pd.read_parquet(cfg.out_dir / "test.parquet", columns=feature_cols).to_numpy()

    mu = X_train_raw.mean(axis=0)
    sd = X_train_raw.std(axis=0)

    X_train = np.ascontiguousarray((X_train_raw - mu) / sd, dtype=np.float32)
    X_val = np.ascontiguousarray((X_val_raw - mu) / sd, dtype=np.float32)
    X_test = np.ascontiguousarray((X_test_raw - mu) / sd, dtype=np.float32)

    assert X_train.dtype == np.float32
    assert not np.isnan(X_train).any() and not np.isnan(X_val).any() and not np.isnan(X_test).any()
    assert np.allclose(X_train.mean(axis=0), 0.0, atol=1e-5)
    assert np.allclose(X_train.std(axis=0), 1.0, atol=1e-5)
    print(f"Verified float32 standardized arrays -> X_train: {X_train.shape}, X_val: {X_val.shape}, X_test: {X_test.shape}")


if __name__ == "__main__":
    main()
