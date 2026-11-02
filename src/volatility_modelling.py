"""
Volatility Modelling Pipeline
==============================
Pure realized-volatility pipeline for FX high-frequency data.
No implied volatility, no VRP — all features are backward-looking
and derived from intraday OHLC bars.

Modules:
    - DataLoader: Load and merge raw OHLC data from CSV files.
    - DataCleaner: Remove duplicates, flat bars, handle missing
      timestamps.
    - ExploratoryAnalysis: EDA plots for missing data, duplicates.
    - RealizedVolatility: Compute realized volatility (Close-to-Close,
      Garman-Klass, Rogers-Satchell).
    - VolatilityPredictor: Predict volatility using exponential decay
      blending and optimize parameters.
    - CorrelationAnalysis: ACF, CCF, PACF analysis across time-of-day
      slices.
    - SpikeAnalysis: Detect and analyze volatility spikes.
    - LassoVolatilityModel: Lasso regression for volatility forecasting.
    - LogVarianceTransformer: Convert vol <-> log-variance.
    - HAR_RV_Model: Pure 3-lag HAR baseline (2h / 24h / 1w).
    - HAR_RS_Model: Signed-semivariance HAR (Patton & Sheppard 2015).
"""

import os
import glob
import warnings
from itertools import product
from typing import Optional, Tuple, List, Dict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import skew, kurtosis
from scipy.optimize import minimize
from sklearn.linear_model import Lasso, LassoCV
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from matplotlib.ticker import FuncFormatter

warnings.filterwarnings("ignore", category=FutureWarning)


# =============================================================================
# 1. DATA LOADER
# =============================================================================

class DataLoader:
    """Load and merge raw OHLC CSV data into a single DataFrame."""

    @staticmethod
    def load_merged_csv(file_path: str) -> pd.DataFrame:
        """
        Load a pre-merged CSV file with columns:
        DateTime (or timestamp), Open, High, Low, Close, Volume.

        Parameters
        ----------
        file_path : str
            Path to the merged CSV file.

        Returns
        -------
        pd.DataFrame
            DataFrame with DatetimeIndex and OHLCV columns.
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        df = pd.read_csv(file_path)

        # Detect and rename timestamp column
        time_col = None
        for candidate in ["DateTime", "Datetime", "datetime", "timestamp", "Date"]:
            if candidate in df.columns:
                time_col = candidate
                break

        if time_col is None and "timestamp" in df.columns:
            time_col = "timestamp"

        if time_col is None:
            # If first column looks like a timestamp, use it
            time_col = df.columns[0]

        df = df.rename(columns={time_col: "DateTime"})
        df["DateTime"] = pd.to_datetime(df["DateTime"])

        # Standardize column names to title case
        rename_map = {}
        for col in df.columns:
            lower = col.lower()
            if lower == "open":
                rename_map[col] = "Open"
            elif lower == "high":
                rename_map[col] = "High"
            elif lower == "low":
                rename_map[col] = "Low"
            elif lower == "close":
                rename_map[col] = "Close"
            elif lower == "volume":
                rename_map[col] = "Volume"
        df = df.rename(columns=rename_map)

        # Ensure required columns exist
        for col in ["Open", "High", "Low", "Close"]:
            if col not in df.columns:
                raise ValueError(f"Missing required column: {col}")

        if "Volume" not in df.columns:
            df["Volume"] = 0

        return df

    @staticmethod
    def merge_csv_files(csv_dir: str, output_path: Optional[str] = None) -> pd.DataFrame:
        """
        Merge multiple CSV files from a directory into a single DataFrame.

        Parameters
        ----------
        csv_dir : str
            Directory containing CSV files.
        output_path : str, optional
            If provided, save the merged DataFrame to this path.

        Returns
        -------
        pd.DataFrame
        """
        csv_files = sorted(glob.glob(os.path.join(csv_dir, "*.csv")))
        if not csv_files:
            raise FileNotFoundError(f"No CSV files found in {csv_dir}")

        frames = []
        for f in csv_files:
            try:
                df = pd.read_csv(f)
                frames.append(df)
                print(f"  Loaded {os.path.basename(f)}: {len(df)} rows")
            except Exception as e:
                print(f"  Error loading {os.path.basename(f)}: {e}")

        merged = pd.concat(frames, ignore_index=True)
        merged = merged.drop_duplicates().reset_index(drop=True)

        if output_path:
            merged.to_csv(output_path, index=False)
            print(f"Saved merged data to {output_path} ({len(merged)} rows)")

        return merged

    @staticmethod
    def load_histdata_csv(
        base_path: str ,
        pair: str = "EURUSD",
        year_start: int = 2012,
        year_end: int = 2022,
    ) -> pd.DataFrame:
        """
        Load HistData-style semicolon-separated CSVs (no header).

        Expected format per row: DateTime;Open;High;Low;Close;Volume

        Parameters
        ----------
        base_path : str
            Directory containing the CSV files.
        pair : str
            Currency pair name used in filename pattern.
        year_start, year_end : int
            Range of years to load (inclusive of year_start, exclusive of year_end).

        Returns
        -------
        pd.DataFrame
        """
        frames = []
        for year in range(year_start, year_end):
            file_path = os.path.join(base_path, f"DAT_ASCII_{pair}_M1_{year}.csv")
            if not os.path.exists(file_path):
                print(f"  Skipping missing file: {file_path}")
                continue
            df = pd.read_csv(file_path, header=None, sep=";")
            frames.append(df)

        if not frames:
            raise FileNotFoundError("No HistData CSV files found.")

        data = pd.concat(frames, ignore_index=True)

        # Detect column layout automatically
        # HistData format: col0=DateTime, col1=Open, col2=High, col3=Low, col4=Close, col5=Volume
        ncols = data.shape[1]

        if ncols == 6:
            data.columns = ["DateTime", "Open", "High", "Low", "Close", "Volume"]
        elif ncols == 5:
            data.columns = ["DateTime", "Open", "High", "Low", "Close"]
            data["Volume"] = 0
        else:
            # Fallback: take first 5 meaningful columns
            data = data.iloc[:, :5]
            data.columns = ["DateTime", "Open", "High", "Low", "Close"]
            data["Volume"] = 0

        data["DateTime"] = pd.to_datetime(data["DateTime"], format="%Y%m%d %H%M%S", errors="coerce")
        for col in ["Open", "High", "Low", "Close"]:
            data[col] = pd.to_numeric(data[col], errors="coerce")
        data["Volume"] = pd.to_numeric(data["Volume"], errors="coerce").fillna(0)
        data = data.dropna(subset=["DateTime"]).reset_index(drop=True)

        return data


# =============================================================================
# 2. DATA CLEANER
# =============================================================================

class DataCleaner:
    """Clean OHLC data: remove duplicate timestamps, flat bars,
    consecutive duplicates, and fill missing timestamps."""

    @staticmethod
    def remove_duplicate_timestamps(df: pd.DataFrame) -> pd.DataFrame:
        """Remove rows with duplicate DateTime values, keeping the first."""
        before = len(df)
        df = df.drop_duplicates(subset=["DateTime"], keep="first").reset_index(drop=True)
        removed = before - len(df)
        if removed > 0:
            print(f"  Removed {removed} duplicate-timestamp rows")
        return df

    @staticmethod
    def remove_consecutive_duplicates_and_flat_bars(df: pd.DataFrame) -> pd.DataFrame:
        """
        Iteratively NaN-out OHLC values that are:
          - consecutive duplicates (same OHLC as previous or next row), or
          - flat bars (Open == High == Low == Close).

        Marks these rows with indicator=1.

        Parameters
        ----------
        df : pd.DataFrame
            Must have columns: Open, High, Low, Close, Volume, indicator.

        Returns
        -------
        pd.DataFrame
        """
        df = df.copy()
        if "indicator" not in df.columns:
            df["indicator"] = 0

        iteration = 0
        while True:
            ohlc = ["Open", "High", "Low", "Close"]

            prev_dup = pd.DataFrame(
                {col: df[col] == df[col].shift(1) for col in ohlc}
            ).all(axis=1)
            next_dup = pd.DataFrame(
                {col: df[col] == df[col].shift(-1) for col in ohlc}
            ).all(axis=1)
            flat_bar = (
                (df["Open"] == df["High"])
                & (df["Open"] == df["Low"])
                & (df["Open"] == df["Close"])
            )

            is_bad = prev_dup | next_dup | flat_bar
            count = is_bad.sum()

            if count == 0:
                break

            iteration += 1
            print(f"  Iteration {iteration}: marking {count} duplicate/flat bars")

            df.loc[is_bad, ohlc] = np.nan
            df.loc[is_bad, "Volume"] = 0
            df.loc[is_bad, "indicator"] = 1

        return df

    @staticmethod
    def fill_missing_timestamps(df: pd.DataFrame, freq: str = "1min") -> pd.DataFrame:
        """
        Create a complete minute-by-minute time grid and merge data onto it.
        Missing rows get indicator=1 and NaN OHLCV.

        Parameters
        ----------
        df : pd.DataFrame
            Must have a 'DateTime' column.
        freq : str
            Pandas frequency string (default '1min').

        Returns
        -------
        pd.DataFrame
        """
        df = df.copy()
        df["DateTime"] = pd.to_datetime(df["DateTime"])

        full_range = pd.date_range(
            start=df["DateTime"].min(), end=df["DateTime"].max(), freq=freq
        )
        complete = pd.DataFrame(full_range, columns=["DateTime"])

        if "indicator" not in df.columns:
            df["indicator"] = 0

        merged = pd.merge(complete, df, on="DateTime", how="left")
        merged["indicator"] = merged["indicator"].fillna(1).astype(int)
        merged = merged.sort_values("DateTime").reset_index(drop=True)

        n_missing = merged["indicator"].sum()
        print(f"  Total timestamps: {len(merged)}, Missing/flagged: {n_missing}")

        return merged

    @classmethod
    def full_clean(cls, df: pd.DataFrame) -> pd.DataFrame:
        """
        Run the complete cleaning pipeline:
        1. Remove duplicate timestamps
        2. Fill missing timestamps
        3. Remove consecutive duplicates and flat bars

        Parameters
        ----------
        df : pd.DataFrame
            Raw data with DateTime, Open, High, Low, Close, Volume columns.

        Returns
        -------
        pd.DataFrame
            Cleaned data with indicator column.
        """
        print("Step 1: Removing duplicate timestamps...")
        df = cls.remove_duplicate_timestamps(df)

        print("Step 2: Filling missing timestamps...")
        df = cls.fill_missing_timestamps(df)

        print("Step 3: Removing consecutive duplicates and flat bars...")
        df = cls.remove_consecutive_duplicates_and_flat_bars(df)

        return df

    @staticmethod
    def check_duplicates(df: pd.DataFrame) -> int:
        """Verify no consecutive duplicates or flat bars remain."""
        ohlc = ["Open", "High", "Low", "Close"]

        prev_dup = pd.DataFrame(
            {col: df[col] == df[col].shift(1) for col in ohlc}
        ).all(axis=1)
        next_dup = pd.DataFrame(
            {col: df[col] == df[col].shift(-1) for col in ohlc}
        ).all(axis=1)
        flat_bar = (
            (df["Open"] == df["High"])
            & (df["Open"] == df["Low"])
            & (df["Open"] == df["Close"])
        )

        consecutive = (prev_dup | next_dup).sum()
        flat = flat_bar.sum()
        total = (prev_dup | next_dup | flat_bar).sum()

        print(f"  Consecutive duplicates: {consecutive}")
        print(f"  Flat bars: {flat}")
        print(f"  Total issues: {total}")
        return total


# =============================================================================
# 3. EXPLORATORY ANALYSIS
# =============================================================================

class ExploratoryAnalysis:
    """Exploratory data analysis plots for OHLC time series."""

    @staticmethod
    def plot_close_price(df: pd.DataFrame, pair_name: str = "FX") -> None:
        """Plot the Close price time series."""
        plt.figure(figsize=(14, 6))
        plt.plot(df["DateTime"], df["Close"], linewidth=0.8, color="steelblue")
        plt.title(f"{pair_name} Close Price Over Time", fontsize=16)
        plt.xlabel("Date", fontsize=12)
        plt.ylabel("Close Price", fontsize=12)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()

    @staticmethod
    def plot_duplicate_distribution(df: pd.DataFrame) -> None:
        """
        Plot daily and hourly distributions of consecutive-duplicate OHLC rows.

        Parameters
        ----------
        df : pd.DataFrame
            Must have DateTime and OHLC columns.
        """
        df = df.copy()
        df["DateTime"] = pd.to_datetime(df["DateTime"])

        ohlc = ["Open", "High", "Low", "Close"]
        dup_mask = (
            pd.DataFrame({c: df[c] == df[c].shift(1) for c in ohlc}).all(axis=1)
            | pd.DataFrame({c: df[c] == df[c].shift(-1) for c in ohlc}).all(axis=1)
        )
        dup_df = df[dup_mask]

        dup_per_day = dup_df.groupby(dup_df["DateTime"].dt.date).size()
        dup_per_hour = dup_df.groupby(dup_df["DateTime"].dt.hour).size()

        fig, axes = plt.subplots(1, 2, figsize=(20, 5))

        axes[0].bar(dup_per_day.index, dup_per_day.values, color="purple")
        axes[0].set_title("Consecutive Duplicate OHLC per Day")
        axes[0].set_xlabel("Date")
        axes[0].set_ylabel("Count")
        axes[0].tick_params(axis="x", rotation=45)
        axes[0].grid(axis="y", linestyle="--", alpha=0.7)

        axes[1].bar(dup_per_hour.index, dup_per_hour.values, color="purple")
        axes[1].set_title("Consecutive Duplicate OHLC per Hour")
        axes[1].set_xlabel("Hour of Day")
        axes[1].set_ylabel("Count")
        axes[1].grid(axis="y", linestyle="--", alpha=0.7)

        plt.tight_layout()
        plt.show()

    @staticmethod
    def plot_missing_data(
        df: pd.DataFrame, weekday_threshold: int = 120
    ) -> None:
        """
        Visualize missing data patterns:
        1. Weekday vs non-weekday missing data per day.
        2. Missing data on weekdays only.
        3. Missing data per hour on weekdays.

        Parameters
        ----------
        df : pd.DataFrame
            Must have DateTime and indicator columns.
        weekday_threshold : int
            Max missing-minute count to classify a day as a weekday.
        """
        df = df.copy()
        df["DateTime"] = pd.to_datetime(df["DateTime"])

        missing_per_day = df.groupby(df["DateTime"].dt.date)["indicator"].sum()
        weekdays = missing_per_day[missing_per_day < weekday_threshold].index

        weekday_df = df[df["DateTime"].dt.date.isin(weekdays)]
        missing_per_hour = weekday_df.groupby(weekday_df["DateTime"].dt.hour)["indicator"].sum()

        # Plot 1: All days coloured by weekday/non-weekday
        fig, axes = plt.subplots(1, 3, figsize=(24, 5))

        colors = ["blue" if d in weekdays else "red" for d in missing_per_day.index]
        axes[0].bar(missing_per_day.index, missing_per_day.values, color=colors)
        axes[0].set_title("Missing Data: Weekday (blue) vs Non-Weekday (red)")
        axes[0].set_xlabel("Date")
        axes[0].set_ylabel("Missing Minutes")
        axes[0].tick_params(axis="x", rotation=45)
        axes[0].grid(axis="y", linestyle="--", alpha=0.7)

        # Plot 2: Weekday missing data only
        weekday_missing = missing_per_day[weekdays]
        axes[1].bar(weekday_missing.index, weekday_missing.values, color="blue")
        axes[1].set_title("Missing Data per Day (Weekdays Only)")
        axes[1].set_xlabel("Date")
        axes[1].set_ylabel("Missing Minutes")
        axes[1].tick_params(axis="x", rotation=45)
        axes[1].grid(axis="y", linestyle="--", alpha=0.7)

        # Plot 3: Missing per hour on weekdays
        missing_per_hour.plot(kind="bar", color="red", ax=axes[2])
        axes[2].set_title("Missing Data per Hour (Weekdays)")
        axes[2].set_xlabel("Hour of Day")
        axes[2].set_ylabel("Missing Minutes")
        axes[2].grid(axis="y", linestyle="--", alpha=0.7)

        plt.tight_layout()
        plt.show()

    @staticmethod
    def plot_missing_per_month(df: pd.DataFrame) -> None:
        """Bar chart of missing minutes per calendar month."""
        df = df.copy()
        df["DateTime"] = pd.to_datetime(df["DateTime"])
        missing_per_month = df.groupby(df["DateTime"].dt.month)["indicator"].sum()

        plt.figure(figsize=(12, 5))
        missing_per_month.plot(kind="bar", color="red")
        plt.title("Missing Data per Month")
        plt.xlabel("Month")
        plt.ylabel("Missing Minutes")
        plt.grid(axis="y", linestyle="--", alpha=0.7)
        plt.tight_layout()
        plt.show()


# =============================================================================
# 4. REALIZED VOLATILITY
# =============================================================================

class RealizedVolatility:
    """
    Compute realized volatility from intraday OHLC data.

    Pipeline:
        0. Prepare previous-close and log-returns.
        1. Filter groups with too many missing minutes.
        2. Compute per-bar variance (V) using chosen estimator.
        3. Sum V per group -> annualize -> realized volatility.
        4. Collapse each group to a single summary row.
        5. Plot results.
    """

    VALID_MEASURES = ("Close-to-Close", "Garman-Klass", "Rogers-Satchell")

    def __init__(
        self,
        timeframe: int = 120,
        minute_interval: int = 1,
        threshold: float = 0.1667,
        vol_measure: str = "Close-to-Close",
        pair_name: str = "FX",
    ):
        """
        Parameters
        ----------
        timeframe : int
            Volatility calculation window in minutes (must be multiple of 60).
        minute_interval : int
            Bar size in minutes.
        threshold : float
            Maximum fraction of missing bars allowed per group.
        vol_measure : str
            One of 'Close-to-Close', 'Garman-Klass', 'Rogers-Satchell'.
        pair_name : str
            Name of the currency pair for plot titles.
        """
        if timeframe % 60 != 0:
            raise ValueError("timeframe must be a multiple of 60")
        if minute_interval < 1:
            raise ValueError("minute_interval must be >= 1")
        if vol_measure not in self.VALID_MEASURES:
            raise ValueError(f"vol_measure must be one of {self.VALID_MEASURES}")

        self.timeframe = timeframe
        self.minute_interval = minute_interval
        self.threshold = threshold
        self.vol_measure = vol_measure
        self.pair_name = pair_name
        self.vol_title = f"RVol_{timeframe}min_{vol_measure}"

    def calculate(self, data: pd.DataFrame, plot: bool = True) -> pd.DataFrame:
        """
        Run the full realized volatility pipeline.

        Parameters
        ----------
        data : pd.DataFrame
            Cleaned data with DateTime, OHLCV, indicator columns.
        plot : bool
            Whether to generate plots.

        Returns
        -------
        pd.DataFrame
            One row per volatility group with OHLCV summary and RVol.
        """
        data = data.copy()

        # Step 0: Prepare previous close and log returns
        data["Prev_Close_global"] = data["Close"].shift(1)
        data["Prev_Close_global"] = data["Prev_Close_global"].fillna(data["Open"])
        data["Log_Returns_global"] = np.log(data["Close"] / data["Prev_Close_global"])

        # Step 1: Filter incomplete groups
        filtered = self._filter_incomplete_groups(data, plot=plot)

        # Step 2: Compute variance and aggregate
        rvol_raw = self._compute_rvol(filtered)

        # Step 3: Collapse to one row per group
        rvol_df = self._aggregate_by_group(rvol_raw)

        # Step 4: Add previous-period vol column
        rvol_df["Prev_vol"] = rvol_df[self.vol_title].shift(1)

        # Step 5: Plot
        if plot:
            self._plot_returns(rvol_df)
            self._plot_return_histogram(rvol_df)
            self._plot_realized_volatility(rvol_df)
            self._plot_rvol_histogram(rvol_df)

        return rvol_df

    def _filter_incomplete_groups(
        self, data: pd.DataFrame, plot: bool = True
    ) -> pd.DataFrame:
        """Filter out timeframe groups with too many missing bars."""
        ohlc = data.copy()

        if "DateTime" in ohlc.columns:
            ohlc["DateTime"] = pd.to_datetime(ohlc["DateTime"])
            ohlc = ohlc.set_index("DateTime")

        ohlc["group_id"] = ohlc.index.floor(f"{self.timeframe}min")

        missing_thresh = self.timeframe * self.threshold
        valid_returns_thresh = self.timeframe - missing_thresh

        log_counts = ohlc.groupby("group_id")["Log_Returns_global"].apply(
            lambda x: x.notna().sum()
        )

        passed = log_counts >= valid_returns_thresh

        if plot:
            plt.figure(figsize=(14, 5))
            plt.scatter(
                log_counts.index,
                log_counts.values,
                c=["green" if ok else "red" for ok in passed],
                edgecolor="k",
                s=30,
                alpha=0.7,
            )
            plt.axhline(
                y=valid_returns_thresh,
                color="black",
                linestyle="--",
                linewidth=2,
                label=f"Threshold = {valid_returns_thresh:.0f}",
            )
            plt.xlabel("Group Start Time")
            plt.ylabel("Available Log-Returns")
            plt.title(
                f"{self.pair_name} — Log-Return Counts per "
                f"{self.timeframe}-Minute Group (Pre-Filter)"
            )
            plt.legend()
            plt.tight_layout()
            plt.show()

        valid_groups = passed[passed].index
        filtered = ohlc[ohlc["group_id"].isin(valid_groups)].copy()

        weekday_mask = log_counts.index.to_series().dt.day_of_week < 5
        weekday_passed = passed[weekday_mask]
        pct_kept = weekday_passed.sum() / max(len(weekday_passed), 1) * 100

        print(f"  Total groups: {len(passed)}")
        print(f"  Weekday groups kept: {weekday_passed.sum()} / {len(weekday_passed)}")
        print(f"  Weekday data kept: {pct_kept:.1f}%")

        return filtered

    def _compute_variance(self, df: pd.DataFrame) -> pd.Series:
        """Compute per-bar variance V according to the chosen measure."""
        k = 2 * np.log(2) - 1

        if self.vol_measure == "Close-to-Close":
            return df["Log_Returns_global"] ** 2

        elif self.vol_measure == "Garman-Klass":
            return (
                0.5 * (np.log(df["High"] / df["Low"]) ** 2)
                - k * (np.log(df["Close"] / df["Open"]) ** 2)
            )

        elif self.vol_measure == "Rogers-Satchell":
            H, L, C = df["High"], df["Low"], df["Close"]
            P = df["Prev_Close_global"]
            return np.log(H / P) * np.log(H / C) + np.log(L / P) * np.log(L / C)

    def _compute_rvol(self, data: pd.DataFrame) -> pd.DataFrame:
        """Compute per-bar V, sum within groups, annualize.

        Also computes realized semivariances RS_neg and RS_pos from
        signed 1-min log returns (Patton & Sheppard 2015).
        Semivariances are always computed from Close-to-Close log
        returns regardless of self.vol_measure, since the sign
        decomposition is only defined for squared signed returns.
        """
        df = data.copy()
        df["V"] = self._compute_variance(df)

        # Semivariances — always from signed log returns
        r = df["Log_Returns_global"]
        df["V_neg"] = (r ** 2) * (r < 0).astype(float)
        df["V_pos"] = (r ** 2) * (r > 0).astype(float)

        grp_stats = df.groupby("group_id").agg(
            var_sum=("V", "sum"),
            var_neg_sum=("V_neg", "sum"),
            var_pos_sum=("V_pos", "sum"),
            bar_count=("V", "count"),
        )

        ann_sqrt = np.sqrt(365 * 24 * 60 / self.timeframe)

        annualized     = np.sqrt(grp_stats["var_sum"])     * ann_sqrt
        annualized_neg = np.sqrt(grp_stats["var_neg_sum"]) * ann_sqrt
        annualized_pos = np.sqrt(grp_stats["var_pos_sum"]) * ann_sqrt

        df[self.vol_title]                      = df["group_id"].map(annualized)     * 100
        df[f"{self.vol_title}_neg"]             = df["group_id"].map(annualized_neg) * 100
        df[f"{self.vol_title}_pos"]             = df["group_id"].map(annualized_pos) * 100
        df["n_bars"]                            = df["group_id"].map(grp_stats["bar_count"])

        return df

    def _aggregate_by_group(self, rvol_raw: pd.DataFrame) -> pd.DataFrame:
        """Collapse minute-level data to one row per volatility group."""
        rvol = rvol_raw.copy()
        if isinstance(rvol.index, pd.DatetimeIndex):
            rvol = rvol.reset_index().rename(columns={"index": "DateTime"})
        elif "DateTime" not in rvol.columns:
            rvol = rvol.reset_index()

        grouped = rvol.groupby("group_id")

        agg = grouped.agg(
            StartDateTime=("DateTime", "first"),
            EndDateTime=("DateTime", "last"),
            Open_first=("Open", "first"),
            High_max=("High", "max"),
            Low_min=("Low", "min"),
            Close_last=("Close", "last"),
            Volume_sum=("Volume", "sum"),
            indicator_sum=("indicator", "sum"),
            count=("n_bars", "first"),
        )

        # Use mode for vol_title and semivariance columns
        # (all rows in group share the same value after _compute_rvol)
        for col in (
            self.vol_title,
            f"{self.vol_title}_neg",
            f"{self.vol_title}_pos",
        ):
            mode_vals = grouped[col].apply(
                lambda x: x.mode().iloc[0] if not x.mode().empty else np.nan
            )
            agg[col] = mode_vals.values

        agg = agg.reset_index()

        # Compute inter-group log returns
        agg["Prev_Close_global"] = agg["Close_last"].shift(1)
        agg["Prev_Close_global"] = agg["Prev_Close_global"].fillna(agg["Open_first"])
        agg["Log_Returns_global"] = np.log(
            agg["Close_last"] / agg["Prev_Close_global"]
        )

        return agg

    # --- Plotting methods ---

    def _plot_returns(self, df: pd.DataFrame) -> None:
        time_col = "EndDateTime" if "EndDateTime" in df.columns else "StartDateTime"
        plt.figure(figsize=(15, 6))
        plt.scatter(df[time_col], df["Log_Returns_global"], s=10, alpha=0.6)
        plt.title(f"{self.pair_name} Log Returns Over Time")
        plt.xlabel("Time")
        plt.ylabel("Returns")
        plt.gca().yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.2%}"))
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

    def _plot_return_histogram(self, df: pd.DataFrame) -> None:
        log_returns = df["Log_Returns_global"].dropna() * 100
        mu, sigma = log_returns.mean(), log_returns.std()
        r_skew, r_kurt = skew(log_returns), kurtosis(log_returns)

        stats_text = (
            f"Mean:     {mu:.6f}\n"
            f"Std:      {sigma:.6f}\n"
            f"Min:      {log_returns.min():.6f}\n"
            f"Max:      {log_returns.max():.6f}\n"
            f"Skew:     {r_skew:.4f}\n"
            f"Kurtosis: {r_kurt:.4f}"
        )

        plt.figure(figsize=(12, 6))
        plt.hist(log_returns, bins=60, color="steelblue", edgecolor="black", alpha=0.7)
        plt.axvline(mu, color="green", linestyle="--", linewidth=2, label="Mean")
        plt.axvline(mu + sigma, color="red", linestyle="--", linewidth=1.5, label="+1 Std")
        plt.axvline(mu - sigma, color="red", linestyle="--", linewidth=1.5, label="-1 Std")
        plt.title(f"{self.pair_name} Log Returns Distribution")
        plt.xlabel("Returns (%)")
        plt.ylabel("Frequency")
        plt.legend()
        plt.text(
            0.02, 0.98, stats_text,
            transform=plt.gca().transAxes, fontsize=10, va="top",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.8),
        )
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

    def _plot_realized_volatility(self, df: pd.DataFrame) -> None:
        time_col = "EndDateTime" if "EndDateTime" in df.columns else "StartDateTime"
        log_vol = np.log(df[self.vol_title].replace(0, np.nan).dropna())

        plt.figure(figsize=(18, 8))
        plt.scatter(
            df.loc[log_vol.index, time_col],
            log_vol,
            alpha=0.5,
            s=10,
            color="b",
        )
        plt.xlabel("Time")
        plt.ylabel("log(Realized Volatility %)")
        plt.title(
            f"{self.pair_name} — {self.timeframe}-min Realized Volatility "
            f"({self.vol_measure})"
        )
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

    def _plot_rvol_histogram(self, df: pd.DataFrame, bins: int = 100) -> None:
        series = df[self.vol_title].replace([np.inf, -np.inf], np.nan).dropna()
        series = series[series > 0]
        if series.empty:
            print("No valid data for histogram.")
            return

        log_data = np.log(series)
        mu_log = log_data.mean()
        sigma_log = log_data.std()

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.hist(log_data, bins=bins, edgecolor="k", alpha=0.7)
        ax.axvline(mu_log, color="green", linestyle="--",
                   label=f"Mean = {np.exp(mu_log):.4f}")
        ax.axvline(mu_log + sigma_log, color="red", linestyle=":",
                   label=f"+1σ = {np.exp(mu_log + sigma_log):.4f}")
        ax.axvline(mu_log - sigma_log, color="red", linestyle="-.",
                   label=f"-1σ = {np.exp(mu_log - sigma_log):.4f}")

        stats_text = (
            f"Std: {np.exp(sigma_log):.4f}\n"
            f"Min: {series.min():.4f}\n"
            f"Max: {series.max():.4f}\n"
            f"Skew: {skew(log_data):.2f}\n"
            f"Kurt: {kurtosis(log_data):.2f}"
        )
        ax.text(
            0.02, 0.95, stats_text, transform=ax.transAxes,
            fontsize=10, va="top", ha="left",
            bbox=dict(facecolor="white", alpha=0.8, edgecolor="gray"),
        )

        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{np.exp(x):.3f}"))

        start_str = df["StartDateTime"].min().strftime("%m/%d/%Y")
        end_str = df["EndDateTime"].max().strftime("%m/%d/%Y")
        ax.set_title(
            f"{self.pair_name} — {self.timeframe}-min RVol Histogram\n"
            f"Date range: {start_str} to {end_str} | N = {len(series)}",
            fontsize=13,
        )
        ax.set_xlabel("Realized Volatility (%)")
        ax.set_ylabel("Count")
        ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1))
        plt.tight_layout(rect=(0, 0, 0.82, 1))
        plt.show()


# =============================================================================
# 5. VOLATILITY PREDICTOR
# =============================================================================

class VolatilityPredictor:
    """
    Predict volatility using a blend of:
      - Previous-period realized vol (alpha weight)
      - Exponentially decayed same-slot historical vol (1-alpha weight)

    Also provides parameter optimization and backtesting.
    """

    def __init__(
        self,
        vol_col: str = "RVol_120min_Close-to-Close",
        prev_vol_col: str = "Prev_vol",
        pair_name: str = "FX",
        timeframe: int = 120,
        minute_interval: int = 1,
    ):
        self.vol_col = vol_col
        self.prev_vol_col = prev_vol_col
        self.pair_name = pair_name
        self.timeframe = timeframe
        self.minute_interval = minute_interval

    def add_predicted_vol(
        self,
        df: pd.DataFrame,
        alpha: float = 0.3,
        decay: float = 0.9,
        max_days: int = 1,
    ) -> pd.DataFrame:
        """
        Add a 'Predicted_Vol' column blending previous-period vol
        with exponentially decayed same-time-slot historical vol.

        Predicted_Var = alpha * Prev_Vol^2 + (1-alpha) * Decayed_Slot_Vol^2
        Predicted_Vol = sqrt(Predicted_Var)

        Parameters
        ----------
        df : pd.DataFrame
            Must have StartDateTime, vol_col, and prev_vol_col columns.
        alpha : float
            Weight on previous-period vol (0 to 1).
        decay : float
            Exponential decay factor per day (0 to 1).
        max_days : int
            Maximum number of lookback days for same-slot vol.

        Returns
        -------
        pd.DataFrame
            With added Decayed_Slot_Vol, Pred_Var, Predicted_Vol columns.
        """
        df = df.copy()
        df = df.sort_index()

        df["Slot"] = df["StartDateTime"].dt.time
        df["Date"] = df["StartDateTime"].dt.date
        df["Prev_Vol"] = df[self.prev_vol_col]

        # Build lookup: (date, slot) -> vol
        slot_vol_map = df.set_index(["Date", "Slot"])[self.vol_col].to_dict()

        decayed_vols = []
        for _, row in df.iterrows():
            current_date = row["Date"]
            current_slot = row["Slot"]

            vol_sum = 0.0
            weight_sum = 0.0
            for n in range(1, max_days + 1):
                past_date = current_date - pd.Timedelta(days=n)
                key = (past_date, current_slot)
                if key in slot_vol_map:
                    w = decay ** (n - 1)
                    vol_sum += slot_vol_map[key] * w
                    weight_sum += w

            decayed_vols.append(vol_sum / weight_sum if weight_sum > 0 else np.nan)

        df["Decayed_Slot_Vol"] = decayed_vols
        df["Pred_Var"] = (
            alpha * df["Prev_Vol"] ** 2 + (1 - alpha) * df["Decayed_Slot_Vol"] ** 2
        )
        df["Predicted_Vol"] = np.sqrt(df["Pred_Var"])

        # Clean up helper columns
        df = df.drop(columns=["Slot", "Date"], errors="ignore")

        return df

    def _log_ratio_std_objective(
        self, params: np.ndarray, df: pd.DataFrame, max_days: int
    ) -> float:
        """Objective function: std of log(actual/predicted)."""
        alpha, decay = params
        if not (0 < alpha < 1) or not (0 < decay < 1):
            return np.inf

        try:
            df_temp = self.add_predicted_vol(df, alpha=alpha, decay=decay, max_days=max_days)
            actual = df_temp[self.vol_col]
            pred = df_temp["Predicted_Vol"]

            mask = (
                actual.notna() & pred.notna()
                & np.isfinite(actual) & np.isfinite(pred)
                & (pred > 0) & (actual > 0)
            )
            if mask.sum() < 2:
                return np.inf

            log_ratio = np.log(actual[mask] / pred[mask])
            s = float(log_ratio.std())
            return s if np.isfinite(s) else np.inf

        except Exception:
            return np.inf

    def optimize_params(
        self, df: pd.DataFrame, max_days: int = 1
    ) -> Tuple[float, float, float]:
        """
        Find optimal (alpha, decay) that minimize std of log(rVol/rVol_pred).

        Returns
        -------
        tuple of (alpha, decay, min_std)
        """
        result = minimize(
            self._log_ratio_std_objective,
            x0=np.array([0.3, 0.85]),
            args=(df, max_days),
            bounds=[(1e-4, 0.9999), (1e-4, 0.9999)],
            method="L-BFGS-B",
        )
        if result.success and np.isfinite(result.fun):
            alpha, decay = result.x
            return float(alpha), float(decay), float(result.fun)
        return np.nan, np.nan, np.nan

    def rolling_backtest(
        self,
        df: pd.DataFrame,
        months: int = 1,
        max_days: int = 1,
        anchor: str = "calendar",
    ) -> pd.DataFrame:
        """
        Walk-forward backtest: optimize on each N-month bucket, evaluate on the next.

        Parameters
        ----------
        df : pd.DataFrame
            Time-indexed RVol data.
        months : int
            Bucket size in calendar months.
        max_days : int
            Lookback days for decay.
        anchor : str
            'calendar' (Jan-aligned) or 'data_start'.

        Returns
        -------
        pd.DataFrame
            One row per train/test pair with optimized params and log-ratio stds.
        """
        df = df.copy()
        if not isinstance(df.index, pd.DatetimeIndex):
            if "EndDateTime" in df.columns:
                df = df.set_index("EndDateTime")
            elif "StartDateTime" in df.columns:
                df = df.set_index("StartDateTime")
            else:
                raise ValueError("Need DatetimeIndex or Start/EndDateTime column.")
        df = df.sort_index()

        # Build calendar-aligned buckets
        mnum = df.index.year * 12 + (df.index.month - 1)
        if anchor == "calendar":
            bucket_start_mnum = (mnum // months) * months
        elif anchor == "data_start":
            first_mnum = int(mnum.min())
            bucket_start_mnum = ((mnum - first_mnum) // months) * months + first_mnum
        else:
            raise ValueError("anchor must be 'calendar' or 'data_start'")

        bucket_year = (bucket_start_mnum // 12).astype(int)
        bucket_month = (bucket_start_mnum % 12 + 1).astype(int)
        bucket_start = pd.to_datetime({
            "year": bucket_year.values, "month": bucket_month.values, "day": 1
        })
        df["group_id"] = bucket_start.values

        group_ids = np.sort(df["group_id"].unique())

        results = []
        for i in range(len(group_ids) - 1):
            train_id, test_id = group_ids[i], group_ids[i + 1]
            train_data = df[df["group_id"] == train_id]
            test_data = df[df["group_id"] == test_id]

            alpha, decay, train_std = self.optimize_params(train_data, max_days)
            if not np.isfinite(alpha):
                continue

            try:
                test_copy = self.add_predicted_vol(
                    test_data, alpha=alpha, decay=decay, max_days=max_days
                )
                log_ratio = np.log(test_copy[self.vol_col] / test_copy["Predicted_Vol"])
                clean = log_ratio.replace([np.inf, -np.inf], np.nan).dropna()
                test_std = float(clean.std()) if len(clean) > 1 else np.nan
            except Exception:
                test_std = np.nan

            results.append({
                "Train_Group_ID": pd.Timestamp(train_id),
                "Test_Group_ID": pd.Timestamp(test_id),
                "months": months,
                "alpha": float(alpha),
                "decay": float(decay),
                "max_days": max_days,
                "Train_LogRatio_Std": float(train_std) if np.isfinite(train_std) else np.nan,
                "Test_LogRatio_Std": test_std,
            })

        return pd.DataFrame(results)

    def plot_prediction_analysis(
        self,
        df: pd.DataFrame,
        alpha: float = 1.0,
        decay: float = 0.9,
        max_days: int = 1,
    ) -> Dict:
        """
        Generate actual-vs-predicted scatter and log-ratio analysis.

        Returns
        -------
        dict
            Statistics of the log-ratio distribution.
        """
        df = df.copy()
        if "EndDateTime" in df.columns and df.index.name != "EndDateTime":
            df = df.set_index("EndDateTime")

        rvol_series = df[self.vol_col].replace([np.inf, -np.inf], np.nan).dropna()
        df = self.add_predicted_vol(df, alpha=alpha, decay=decay, max_days=max_days)

        actual = rvol_series.iloc[1:]
        pred = df["Predicted_Vol"].loc[actual.index]

        mask = actual.notna() & pred.notna() & np.isfinite(actual) & np.isfinite(pred)
        actual, pred = actual[mask], pred[mask]

        if len(actual) < 2:
            print("Not enough data for prediction analysis.")
            return {}

        r2 = r2_score(actual, pred)
        ln_r2 = r2_score(np.log(actual), np.log(pred))
        log_ratio = np.log(actual / pred)

        # Scatter plot (log scale)
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))

        log_actual, log_pred = np.log(actual), np.log(pred)
        axes[0].scatter(log_pred, log_actual, alpha=0.4, s=15)
        axes[0].set_xlabel("Predicted rVol (log)")
        axes[0].set_ylabel("Actual rVol (log)")
        axes[0].set_title(
            f"{self.pair_name} — Actual vs Predicted\n"
            f"ln(R²) = {ln_r2:.4f} | N = {len(actual)}"
        )
        axes[0].grid(True, alpha=0.3)

        # Format tick labels back to original scale
        for ax_item in [axes[0].xaxis, axes[0].yaxis]:
            ax_item.set_major_formatter(FuncFormatter(lambda x, _: f"{np.exp(x):.2f}"))

        # Log-ratio histogram
        stats = {
            "mean": log_ratio.mean(),
            "std": log_ratio.std(),
            "min": log_ratio.min(),
            "max": log_ratio.max(),
            "skew": log_ratio.skew(),
            "kurtosis": log_ratio.kurt(),
        }

        axes[1].hist(log_ratio, bins=50, color="steelblue", alpha=0.7, edgecolor="black")
        axes[1].set_title(
            f"Distribution of ln(rVol / rVol_pred)\nStd = {stats['std']:.4f}"
        )
        axes[1].set_xlabel("Log Ratio")
        axes[1].set_ylabel("Frequency")

        stats_text = "\n".join(f"{k}: {v:.4f}" for k, v in stats.items())
        axes[1].text(
            0.97, 0.95, stats_text, transform=axes[1].transAxes,
            ha="right", va="top", fontsize=10,
            bbox=dict(fc="white", ec="black", alpha=0.8),
        )
        axes[1].grid(alpha=0.4, linestyle="--")

        plt.tight_layout()
        plt.show()

        return stats

    def generate_stability_groups(
        self, df: pd.DataFrame, months: int = 1
    ) -> pd.DataFrame:
        """
        Aggregate volatility and log-ratio stability stats over N-month buckets.

        Parameters
        ----------
        df : pd.DataFrame
            RVol data with vol_col and prev_vol_col.
        months : int
            Bucket size in months.

        Returns
        -------
        pd.DataFrame
            One row per bucket with vol stats and log-ratio stats.
        """
        df = df.copy()
        if not isinstance(df.index, pd.DatetimeIndex):
            if "EndDateTime" in df.columns:
                df = df.set_index("EndDateTime")
            elif "StartDateTime" in df.columns:
                df = df.set_index("StartDateTime")
        df = df.sort_index()

        df["log_ratio"] = np.log(df[self.vol_col] / df[self.prev_vol_col])
        df = df.dropna(subset=[self.vol_col, "log_ratio"])

        mnum = df.index.year * 12 + (df.index.month - 1)
        bucket_start_mnum = (mnum // months) * months
        bucket_year = (bucket_start_mnum // 12).astype(int)
        bucket_month = (bucket_start_mnum % 12 + 1).astype(int)
        bucket_start = pd.to_datetime({
            "year": bucket_year.values, "month": bucket_month.values, "day": 1
        })
        bucket_end = bucket_start + pd.offsets.MonthEnd(months)

        df["bucket_start"] = bucket_start.values
        df["bucket_end"] = bucket_end.values
        df["bucket_id"] = pd.PeriodIndex(df["bucket_start"], freq="M")

        grouped = df.groupby(["bucket_start", "bucket_end", "bucket_id"])
        result = grouped.agg(
            StartDateTime=("StartDateTime", "first"),
            Vol_mean=(self.vol_col, "mean"),
            Vol_std=(self.vol_col, "std"),
            Vol_skew=(
                self.vol_col,
                lambda x: skew(x, bias=False) if len(x) > 1 else np.nan,
            ),
            Vol_kurtosis=(
                self.vol_col,
                lambda x: kurtosis(x, bias=False) if len(x) > 1 else np.nan,
            ),
            Log_ratio_Count=("log_ratio", lambda x: x.notna().sum()),
            Log_ratio_Mean=("log_ratio", "mean"),
            Log_ratio_Std=("log_ratio", "std"),
            Log_ratio_Skew=(
                "log_ratio",
                lambda x: skew(x, bias=False) if len(x) > 1 else np.nan,
            ),
            Log_ratio_Kurtosis=(
                "log_ratio",
                lambda x: kurtosis(x, bias=False) if len(x) > 1 else np.nan,
            ),
        ).reset_index()

        result = result.set_index("bucket_id").sort_index()
        return result

    @staticmethod
    def plot_stability_scatter(df_grouped: pd.DataFrame, threshold: int) -> None:
        """
        Scatter plot of log-ratio count per stability group.
        Green = sufficient data, Red = insufficient.
        """
        counts = df_grouped["Log_ratio_Count"]
        passed = counts >= threshold

        plt.figure(figsize=(12, 5))
        idx = counts.index
        if isinstance(idx, pd.PeriodIndex):
            x = idx.to_timestamp()
        else:
            x = idx
        plt.scatter(
            x, counts.values,
            c=["green" if ok else "red" for ok in passed],
            edgecolor="k", s=60,
        )
        plt.axhline(y=threshold, color="black", linestyle="--", linewidth=2,
                     label=f"Threshold = {threshold}")
        plt.xlabel("Stability Group")
        plt.ylabel("Log-ratio Count")
        plt.title("Volatility Count per Stability Group")
        plt.legend()
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()

    @staticmethod
    def plot_stability_statistics(
        df_grouped: pd.DataFrame, threshold: int
    ) -> None:
        """
        Plot mean, std, skewness, kurtosis of log-ratio for groups above threshold.
        """
        sufficient = df_grouped[df_grouped["Log_ratio_Count"] >= threshold].copy()
        if sufficient.empty:
            print("No groups meet the threshold.")
            return

        idx = sufficient.index
        x = idx.to_timestamp() if isinstance(idx, pd.PeriodIndex) else idx

        fig, axes = plt.subplots(4, 1, figsize=(12, 16), sharex=True)

        metrics = [
            ("Log_ratio_Mean", "Mean", "blue"),
            ("Log_ratio_Std", "Std Dev", "orange"),
            ("Log_ratio_Skew", "Skewness", "green"),
            ("Log_ratio_Kurtosis", "Kurtosis", "red"),
        ]
        for ax, (col, label, color) in zip(axes, metrics):
            ax.scatter(x, sufficient[col], s=30, color=color)
            ax.set_ylabel(label)
            ax.set_title(f"{label} of ln(rVol / rVol_p)")
            ax.grid(True, alpha=0.3)

        axes[-1].set_xlabel("Time Period")
        plt.suptitle(
            f"Log-Volatility Ratio Statistics (groups with >= {threshold} observations)",
            fontsize=14,
        )
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        plt.show()

    @staticmethod
    def plot_scatter_and_distribution(
        df: pd.DataFrame, column: str, time_col: str = "Train_Group_ID"
    ) -> None:
        """Scatter plot over time + histogram for a given column."""
        series = df[column].dropna()
        mean_val, std_val = series.mean(), series.std()

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        axes[0].scatter(df[time_col], df[column], alpha=0.7, color="dodgerblue")
        axes[0].axhline(mean_val, color="gray", linestyle="--",
                        label=f"Mean = {mean_val:.4f}")
        axes[0].set_title(f"{column} Over Time")
        axes[0].set_xlabel("Time")
        axes[0].set_ylabel(column)
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        axes[0].tick_params(axis="x", rotation=45)

        sns.histplot(series, bins=20, kde=True, ax=axes[1],
                     color="mediumseagreen", edgecolor="black")
        axes[1].set_title(f"{column} Distribution")
        stats_text = (
            f"Mean: {mean_val:.4f}\nStd: {std_val:.4f}\n"
            f"Min: {series.min():.4f}\nMax: {series.max():.4f}"
        )
        axes[1].text(
            0.95, 0.95, stats_text, transform=axes[1].transAxes,
            fontsize=10, va="top", ha="right",
            bbox=dict(facecolor="white", edgecolor="gray", alpha=0.7),
        )

        plt.tight_layout()
        plt.show()


# =============================================================================
# 6. CORRELATION ANALYSIS
# =============================================================================

class CorrelationAnalysis:
    """ACF, CCF, and PACF analysis for realized volatility time series."""

    @staticmethod
    def acf_manual(
        y: np.ndarray, max_lag: Optional[int] = None, unbiased: bool = False
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute sample autocorrelation r_k for k=0..max_lag.

        Parameters
        ----------
        y : array-like
            Time series values.
        max_lag : int or None
            Maximum lag. Defaults to N-1.
        unbiased : bool
            If True, use (N-k) denominator for covariance.

        Returns
        -------
        lags : np.ndarray
        r : np.ndarray of autocorrelations
        """
        y = np.asarray(y, dtype=float).ravel()
        N = y.size
        if N < 2:
            raise ValueError("Need at least 2 observations.")
        if max_lag is None or max_lag >= N:
            max_lag = N - 1

        ybar = y.mean()
        denom = np.sum((y - ybar) ** 2)

        if denom == 0:
            lags = np.arange(max_lag + 1)
            r = np.zeros(max_lag + 1)
            r[0] = 1.0
            return lags, r

        r = np.empty(max_lag + 1)
        r[0] = 1.0
        for k in range(1, max_lag + 1):
            num = np.sum((y[: N - k] - ybar) * (y[k:] - ybar))
            if unbiased:
                r[k] = (num / (N - k)) / (denom / N)
            else:
                r[k] = num / denom

        return np.arange(max_lag + 1), r

    @classmethod
    def plot_acf(
        cls,
        y: np.ndarray,
        max_lag: Optional[int] = None,
        unbiased: bool = False,
        title: str = "Autocorrelation vs Lag",
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute and plot ACF with confidence bands."""
        lags, r = cls.acf_manual(y, max_lag=max_lag, unbiased=unbiased)

        plt.figure(figsize=(12, 5))
        plt.stem(lags, r, basefmt=" ", linefmt="C0-", markerfmt="C0o")
        plt.axhline(0, linewidth=1)

        N = len(np.asarray(y).ravel())
        conf = 1.96 / np.sqrt(N)
        plt.axhline(conf, linestyle="--", linewidth=1, color="red", alpha=0.7)
        plt.axhline(-conf, linestyle="--", linewidth=1, color="red", alpha=0.7)

        plt.xlabel("Lag (k)")
        plt.ylabel("Autocorrelation r_k")
        plt.title(title)
        plt.tight_layout()
        plt.show()

        return lags, r

    @staticmethod
    def rolling_autocorr(
        df: pd.DataFrame,
        vol_col: str,
        start_date: pd.Timestamp,
        end_date: pd.Timestamp,
        max_lags: int = 100,
    ) -> List[Dict]:
        """
        Compute rolling autocorrelation using shifted windows.

        For each timestamp, computes ACF by correlating Y_1 (current window)
        with shifted copies Y_2 for each lag.

        Parameters
        ----------
        df : pd.DataFrame
            Must have vol_col as a column, DatetimeIndex sorted.
        vol_col : str
            Column name for the volatility series.
        start_date, end_date : pd.Timestamp
            Date range for computation.
        max_lags : int
            Maximum number of lags.

        Returns
        -------
        list of dict
            Each dict has 'date' and 'autocorr' (list of ACF values).
        """
        results = []
        # Ensure start/end are Timestamps compatible with DatetimeIndex
        current_date = pd.Timestamp(start_date)
        end = pd.Timestamp(end_date)

        if current_date not in df.index:
            idx_pos = df.index.searchsorted(current_date)
            if idx_pos >= len(df):
                return results
            current_date = df.index[idx_pos]

        while current_date < end:
            try:
                start_idx = df.index.get_loc(current_date)
                if start_idx - max_lags < 0 or start_idx + max_lags >= len(df):
                    if start_idx + 1 < len(df):
                        current_date = df.index[start_idx + 1]
                    else:
                        break
                    continue

                y_1 = df[vol_col].iloc[start_idx - max_lags: start_idx].values
                if len(y_1) == 0 or np.isnan(y_1).any():
                    current_date = df.index[start_idx + 1] if start_idx + 1 < len(df) else end
                    continue

                y_1_bar = y_1.mean()
                y_1_centered = y_1 - y_1_bar
                denom = (y_1_centered ** 2).sum()

                if denom == 0:
                    current_date = df.index[start_idx + 1] if start_idx + 1 < len(df) else end
                    continue

                period_acf = []
                for k in range(max_lags + 1):
                    y_2 = df[vol_col].iloc[
                        start_idx - k - max_lags: start_idx - k
                    ].values
                    if len(y_2) != len(y_1) or np.isnan(y_2).any():
                        period_acf.append(np.nan)
                        continue
                    y_2_bar = y_2.mean()
                    num = (y_1_centered * (y_2 - y_2_bar)).sum()
                    period_acf.append(num / denom)

                results.append({"date": current_date, "autocorr": period_acf})

                next_idx = start_idx + 1
                if next_idx >= len(df):
                    break
                current_date = df.index[next_idx]

            except (KeyError, IndexError):
                break

        return results

    @staticmethod
    def build_acf_dataframe(
        acf_results: List[Dict], max_lags: int = 100
    ) -> pd.DataFrame:
        """Convert list of ACF dicts to DataFrame (rows=dates, cols=lags)."""
        values = [r["autocorr"] for r in acf_results]
        dates = [r["date"] for r in acf_results]
        return pd.DataFrame(
            values,
            index=dates,
            columns=[f"lag_{k}" for k in range(max_lags + 1)],
        )

    @staticmethod
    def plot_mean_acf(acf_df: pd.DataFrame, title: str = "Mean ACF") -> None:
        """Plot mean ACF with +/- 1 std confidence band."""
        lags = range(len(acf_df.columns))
        mean_acf = acf_df.mean(axis=0).values
        std_acf = acf_df.std(axis=0).values

        plt.figure(figsize=(14, 6))
        plt.fill_between(lags, mean_acf - std_acf, mean_acf + std_acf,
                         alpha=0.3, color="blue", label="+/- 1 Std")
        plt.plot(lags, mean_acf, color="darkblue", linewidth=2, label="Mean ACF")
        plt.axhline(0, color="red", linestyle="--", alpha=0.5)
        plt.xlabel("Lag")
        plt.ylabel("Autocorrelation")
        plt.title(title)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

    @staticmethod
    def plot_rolling_acf(
        acf_df: pd.DataFrame, lag: int, title: Optional[str] = None
    ) -> None:
        """Plot how autocorrelation at a specific lag changes over time."""
        lag_col = f"lag_{lag}"
        if lag_col not in acf_df.columns:
            print(f"Lag {lag} not in ACF DataFrame.")
            return

        series = acf_df[lag_col]
        mean_val = series.mean()
        std_val = series.std()

        plt.figure(figsize=(14, 6))
        plt.plot(acf_df.index, series, linewidth=1.5, color="darkblue",
                 alpha=0.7, label="Rolling ACF")
        plt.axhline(mean_val, color="red", linestyle="--", linewidth=1,
                     label=f"Mean = {mean_val:.4f}")
        plt.axhspan(mean_val - std_val, mean_val + std_val, alpha=0.15,
                     color="green", label=f"+/- 1 Std (σ={std_val:.4f})")
        plt.axhline(0, color="red", linestyle="--", alpha=0.5, linewidth=1)
        plt.xlabel("Date")
        plt.ylabel(f"ACF at Lag {lag}")
        plt.title(title or f"Rolling ACF: Lag {lag} Over Time")
        plt.legend(loc="best")
        plt.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()

    @staticmethod
    def crosscorr(
        series_1: pd.Series,
        series_2: pd.Series,
        start_date,
        end_date,
        max_lags: int = 100,
    ) -> List[Dict]:
        """
        Compute cross-correlation between two time series using shifted windows.

        Parameters
        ----------
        series_1, series_2 : pd.Series
            Two series with compatible indices.
        start_date, end_date : date-like
            Range for computation.
        max_lags : int
            Maximum lag.

        Returns
        -------
        list of dict
            Each dict has 'date' and 'autocorr' (list of CCF values).
        """
        results = []
        # Ensure start/end are compatible with the index dtype
        current_date = pd.Timestamp(start_date) if not isinstance(start_date, pd.Timestamp) else start_date
        end_date = pd.Timestamp(end_date) if not isinstance(end_date, pd.Timestamp) else end_date

        if current_date not in series_1.index:
            idx_pos = series_1.index.searchsorted(current_date)
            if idx_pos >= len(series_1):
                return results
            current_date = series_1.index[idx_pos]

        while current_date < end_date:
            try:
                start_idx = series_1.index.get_loc(current_date)
                if start_idx - 2 * max_lags <= 0:
                    break

                y_1 = series_1.iloc[start_idx - max_lags: start_idx].values
                if len(y_1) == 0:
                    current_date = series_1.index[start_idx + 1] if start_idx + 1 < len(series_1) else end_date
                    continue

                period_ccf = []
                for k in range(max_lags + 1):
                    y_2 = series_2.iloc[start_idx - k - max_lags: start_idx - k].values
                    if len(y_2) != len(y_1):
                        period_ccf.append(np.nan)
                        continue
                    corr = pd.Series(y_1).corr(pd.Series(y_2))
                    period_ccf.append(corr)

                results.append({"date": current_date, "autocorr": period_ccf})

                next_idx = start_idx + 1
                if next_idx >= len(series_1):
                    break
                current_date = series_1.index[next_idx]

            except (KeyError, IndexError):
                break

        return results

    @staticmethod
    def filter_by_hour(
        df: pd.DataFrame, target_hour: str, time_col: str = "StartDateTime"
    ) -> pd.DataFrame:
        """
        Filter DataFrame by hour of day.

        Parameters
        ----------
        df : pd.DataFrame
        target_hour : str
            e.g., '08:00', '14:00'.
        time_col : str
            Column to filter on.

        Returns
        -------
        pd.DataFrame
        """
        df = df.copy()
        df[time_col] = pd.to_datetime(df[time_col])

        if ":" in str(target_hour):
            hour, minute = map(int, str(target_hour).split(":"))
        else:
            hour, minute = int(target_hour), 0

        mask = (df[time_col].dt.hour == hour) & (df[time_col].dt.minute == minute)
        return df[mask]

    @staticmethod
    def build_time_of_day_ccf_matrix(
        rvol_df: pd.DataFrame,
        vol_col: str,
        hours: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """
        Build a matrix of RVol values indexed by date, with columns for each 2-hour slot.

        Parameters
        ----------
        rvol_df : pd.DataFrame
            Must have StartDateTime and vol_col.
        vol_col : str
            Volatility column name.
        hours : list of str
            Time slots (default: every 2 hours from 00:00 to 22:00).

        Returns
        -------
        pd.DataFrame
            Indexed by Date, columns are time labels.
        """
        if hours is None:
            hours = [f"{h:02d}:00" for h in range(0, 24, 2)]

        ccf_frames = {}
        for hour in hours:
            filtered = CorrelationAnalysis.filter_by_hour(rvol_df, hour)
            filtered = filtered.copy()
            filtered["Date"] = pd.to_datetime(filtered["StartDateTime"]).dt.date
            filtered = filtered.set_index("Date")
            ccf_frames[hour] = filtered[vol_col]

        return pd.DataFrame(ccf_frames)

    @staticmethod
    def grouped_correlator(
        df: pd.DataFrame, group_size: str = "3ME", max_lags: int = 24
    ) -> pd.DataFrame:
        """
        Compute ACF, CCF, PACF for each time-of-day pair within rolling groups.

        Parameters
        ----------
        df : pd.DataFrame
            CCF matrix (Date index, time-slot columns).
        group_size : str
            Pandas grouper frequency (e.g., '3ME' for 3-month end).
        max_lags : int
            Maximum lags for ACF/CCF/PACF.

        Returns
        -------
        pd.DataFrame
            Correlation statistics per group and time-period pair.
        """
        from statsmodels.tsa.stattools import acf, ccf, pacf

        df = df.copy()
        df.index = pd.to_datetime(df.index)
        df["group_id"] = df.groupby(pd.Grouper(freq=group_size)).ngroup()

        time_periods = [c for c in df.columns if c != "group_id"]
        all_results = []

        for i, current_period in enumerate(time_periods):
            prev_period = time_periods[i - 1]
            Y_1 = df[current_period].dropna()
            Y_2 = df[prev_period].dropna()

            for gid in df["group_id"].unique():
                group_mask = df["group_id"] == gid
                group_dates = df[group_mask].index

                if len(group_dates) == 0:
                    continue

                y_1 = Y_1[group_dates.min(): group_dates.max()]
                y_2 = Y_2[group_dates.min(): group_dates.max()]

                if len(y_1) < max_lags + 1 or len(y_2) < max_lags + 1:
                    continue

                try:
                    acf_vals = acf(y_1, nlags=max_lags)
                    ccf_vals = ccf(y_1, y_2, adjusted=False)
                    pacf_nlags = min(max_lags, len(y_1) // 2 - 1)
                    pacf_vals = pacf(y_1, nlags=pacf_nlags) if pacf_nlags > 0 else []

                    result = {
                        "Y_1_period": current_period,
                        "Y_2_period": prev_period,
                        "group_id": gid,
                        "group_start": group_dates.min(),
                        "group_end": group_dates.max(),
                        "n_obs": len(y_1),
                    }

                    for lag in range(max_lags + 1):
                        result[f"acf_lag{lag}"] = acf_vals[lag] if lag < len(acf_vals) else np.nan
                        result[f"ccf_lag{lag}"] = ccf_vals[lag] if lag < len(ccf_vals) else np.nan
                        result[f"pacf_lag{lag}"] = (
                            pacf_vals[lag] if lag < len(pacf_vals) else np.nan
                        )

                    all_results.append(result)

                except Exception as e:
                    print(f"Error at group {gid}, period {current_period}: {e}")

        return pd.DataFrame(all_results)

    @staticmethod
    def plot_period_stats(
        grouped_corr: pd.DataFrame,
        exclude_periods: Optional[List[str]] = None,
        ylim: Tuple[float, float] = (-0.2, 1.0),
    ) -> None:
        """
        Plot mean ACF(lag-1) and CCF(lag-0) per 2-hour time period with
        +/- 1 std error bars, overall mean lines, and a separator.

        Parameters
        ----------
        grouped_corr : pd.DataFrame
            Output of ``grouped_correlator`` (must contain columns
            Y_1_period, acf_lag1, ccf_lag0).
        exclude_periods : list of str, optional
            Time periods to exclude from the plot (e.g. ['00:00', '02:00']).
        ylim : tuple of float
            Y-axis limits (default (-0.2, 1.0)).
        """
        # Aggregate
        period_stats = grouped_corr.groupby("Y_1_period").agg({
            "acf_lag1": ["mean", "std"],
            "ccf_lag0": ["mean", "std"],
        })

        # Filter
        if exclude_periods:
            period_stats = period_stats[
                ~period_stats.index.isin(exclude_periods)
            ]

        time_periods = period_stats.index.tolist()
        acf_means = period_stats[("acf_lag1", "mean")].values
        acf_stds = period_stats[("acf_lag1", "std")].values
        ccf_means = period_stats[("ccf_lag0", "mean")].values
        ccf_stds = period_stats[("ccf_lag0", "std")].values

        overall_acf_mean = acf_means.mean()
        overall_ccf_mean = ccf_means.mean()

        n = len(time_periods)
        acf_pos = np.arange(n)
        ccf_pos = np.arange(n, 2 * n)

        fig, ax = plt.subplots(figsize=(16, 8))

        # ACF error bars
        ax.errorbar(
            acf_pos, acf_means, yerr=acf_stds,
            fmt="o", markersize=8, capsize=5, capthick=2,
            color="blue", ecolor="blue", alpha=0.7,
            label="ACF Lag 1 (prev day) +/-1σ", zorder=3,
        )

        # CCF error bars
        ax.errorbar(
            ccf_pos, ccf_means, yerr=ccf_stds,
            fmt="o", markersize=8, capsize=5, capthick=2,
            color="red", ecolor="red", alpha=0.7,
            label="CCF Lag 0 (prev period) +/-1σ", zorder=3,
        )

        # Overall mean lines
        ax.axhline(
            overall_acf_mean, color="blue", linestyle="--", linewidth=2,
            alpha=0.6, label=f"Overall ACF Mean: {overall_acf_mean:.3f}",
        )
        ax.axhline(
            overall_ccf_mean, color="red", linestyle="--", linewidth=2,
            alpha=0.6, label=f"Overall CCF Mean: {overall_ccf_mean:.3f}",
        )

        # Separator
        ax.axvline(n - 0.5, color="gray", linestyle="-", linewidth=1.5, alpha=0.5)

        # X-axis
        x_labels = [str(p) for p in time_periods] * 2
        ax.set_xticks(list(acf_pos) + list(ccf_pos))
        ax.set_xticklabels(x_labels, rotation=45, ha="right", fontsize=9)

        ax.set_ylim(ylim)
        ax.grid(True, alpha=0.3, linestyle=":", zorder=0)
        ax.set_xlabel("2H Period", fontsize=12, fontweight="bold")
        ax.set_ylabel("Autocorrelation Value", fontsize=12, fontweight="bold")
        ax.set_title(
            "Mean Grouped ACF and CCF (Error bars show +/-1 Standard Deviation)",
            fontsize=14, fontweight="bold", pad=20,
        )
        ax.legend(loc="upper right", fontsize=10, framealpha=0.9)

        plt.tight_layout()
        plt.show()


# =============================================================================
# 7. SPIKE ANALYSIS
# =============================================================================

class SpikeAnalysis:
    """Detect and analyze volatility spikes."""

    @staticmethod
    def detect_spikes(
        df: pd.DataFrame,
        vol_col: str,
        std_threshold: float = 2.0,
    ) -> pd.DataFrame:
        """
        Detect volatility spikes defined as percentage changes
        exceeding mean + std_threshold * std of log-changes.

        Parameters
        ----------
        df : pd.DataFrame
            Must have vol_col column.
        vol_col : str
            Volatility column name.
        std_threshold : float
            Number of standard deviations for spike threshold.

        Returns
        -------
        pd.DataFrame
            Original data with 'perc_change' and 'is_spike' columns added.
        """
        df = df.copy().reset_index(drop=True)

        vol = df[vol_col].values
        log_change = np.log(vol[1:] / vol[:-1])
        log_change = np.concatenate([[np.nan], log_change])

        log_mean = np.nanmean(log_change)
        log_std = np.nanstd(log_change)
        log_threshold = log_mean + std_threshold * log_std

        # Convert to percentage threshold
        perc_threshold = (np.exp(log_threshold) - 1) * 100

        df["perc_change"] = df[vol_col].pct_change() * 100
        df["is_spike"] = df["perc_change"] > perc_threshold

        n_spikes = df["is_spike"].sum()
        print(f"  Spike threshold: {perc_threshold:.2f}% increase")
        print(f"  Spikes detected: {n_spikes} / {len(df)} rows")

        return df

    @staticmethod
    def plot_spikes(
        df: pd.DataFrame,
        vol_col: str,
        time_col: str = "StartDateTime",
    ) -> None:
        """Plot volatility time series with spikes highlighted."""
        spikes = df[df["is_spike"]]

        plt.figure(figsize=(16, 6))
        plt.plot(df[time_col], df[vol_col], label="Volatility",
                 color="blue", alpha=0.6, linewidth=0.8)
        plt.scatter(spikes[time_col], spikes[vol_col],
                    color="red", label="Spikes", zorder=5, s=20)
        plt.title("Volatility with Spikes Highlighted")
        plt.xlabel("Date")
        plt.ylabel("Realized Volatility")
        plt.legend()
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.tight_layout()
        plt.show()

    @staticmethod
    def plot_log_vol_change_histogram(
        df: pd.DataFrame, vol_col: str
    ) -> None:
        """Histogram of log(Vol_t / Vol_{t-1}) with statistical markers."""
        vol = df[vol_col].dropna().values
        log_change = np.log(vol[1:] / vol[:-1])
        log_change = log_change[np.isfinite(log_change)]

        mu, sigma = np.mean(log_change), np.std(log_change)

        plt.figure(figsize=(10, 6))
        plt.hist(log_change, bins=50, color="steelblue", edgecolor="black", alpha=0.7)
        plt.axvline(mu, color="green", linestyle="--", linewidth=2,
                     label=f"Mean = {mu:.4f}")
        plt.axvline(mu + sigma, color="red", linestyle=":", linewidth=2,
                     label=f"+1σ = {mu + sigma:.4f}")
        plt.axvline(mu - sigma, color="red", linestyle=":", linewidth=2,
                     label=f"-1σ = {mu - sigma:.4f}")
        plt.axvline(mu + 2 * sigma, color="darkred", linestyle=":", linewidth=1.5,
                     label=f"+2σ = {mu + 2 * sigma:.4f}")
        plt.axvline(mu - 2 * sigma, color="darkred", linestyle=":", linewidth=1.5,
                     label=f"-2σ = {mu - 2 * sigma:.4f}")

        plt.xlabel("log(Vol_t / Vol_{t-1})")
        plt.ylabel("Frequency")
        plt.title("Distribution of Log Changes in Volatility")
        plt.legend()
        plt.grid(alpha=0.3, linestyle="--")
        plt.tight_layout()
        plt.show()

        print(f"Mean: {mu:.4f}, Std: {sigma:.4f}, "
              f"Min: {np.min(log_change):.4f}, Max: {np.max(log_change):.4f}")

    @staticmethod
    def get_vols_after_spikes(
        df: pd.DataFrame,
        vol_col: str,
        std_threshold: float = 2.0,
        n_forward: int = 5,
    ) -> pd.DataFrame:
        """
        Extract the next N volatility values after each spike.

        Returns
        -------
        pd.DataFrame
            Each row is a spike; columns are Vol_t+1, Vol_t+2, ..., Vol_t+N.
        """
        df = df.copy().reset_index(drop=True)
        df["vol_change"] = df[vol_col].pct_change() * 100

        mean_change = df["vol_change"].mean()
        std_change = df["vol_change"].std()
        threshold = mean_change + std_threshold * std_change

        spike_indices = df.index[df["vol_change"] > threshold].tolist()

        post_vols = []
        valid_indices = []
        for idx in spike_indices:
            if idx + n_forward < len(df):
                vals = df.loc[idx + 1: idx + n_forward, vol_col].values
                post_vols.append(vals)
                valid_indices.append(idx)

        columns = [f"Vol_t+{i + 1}" for i in range(n_forward)]
        result = pd.DataFrame(post_vols, columns=columns, index=valid_indices)
        result.index.name = "Spike_Index"

        return result

    @staticmethod
    def plot_spike_vol_paths(
        spike_df: pd.DataFrame, title: str = "Volatility Paths After Spikes"
    ) -> None:
        """Plot individual volatility paths after each spike."""
        plt.figure(figsize=(14, 6))
        for _, row in spike_df.iterrows():
            plt.plot(row.values, alpha=0.5, linewidth=0.8)

        plt.title(title, fontsize=14)
        plt.xlabel("Steps After Spike (t+1 to t+N)")
        plt.ylabel("Volatility")
        plt.grid(True, linestyle="--", alpha=0.4)
        plt.tight_layout()
        plt.show()

    @staticmethod
    def daily_peak_rvol_mode(
        df: pd.DataFrame,
        vol_col: str = "RVol_120min_Close-to-Close",
        time_col: str = "EndDateTime",
        granularity: str = "overall",
    ) -> None:
        """
        Find the time-of-day of peak RVol each day, plot histogram.

        Parameters
        ----------
        df : pd.DataFrame
        vol_col : str
            Volatility column.
        time_col : str
            Datetime column.
        granularity : str
            'overall', 'monthly', or 'yearly'.
        """
        df = df.copy()
        if df.index.name == time_col:
            df = df.reset_index()
        df[time_col] = pd.to_datetime(df[time_col])
        df["date"] = df[time_col].dt.date

        daily_peaks = (
            df.loc[df.groupby("date")[vol_col].idxmax(), time_col].dt.time
        )

        hours = np.array([t.hour + t.minute / 60 for t in daily_peaks])

        dt_series = df[time_col].sort_values().diff().dropna()
        median_delta_hours = dt_series.dt.total_seconds().median() / 3600.0
        bin_width = max(round(median_delta_hours), 1)
        bins = np.arange(0, 25, bin_width)

        if granularity == "monthly":
            df["month"] = df[time_col].dt.month
            unique_months = sorted(df["month"].unique())
            nrows = (len(unique_months) + 2) // 3
            fig, axes = plt.subplots(nrows, 3, figsize=(15, nrows * 3))
            axes = axes.flatten()
            for i, m in enumerate(unique_months):
                month_dates = df.loc[df["month"] == m, "date"].unique()
                month_df = df[df["date"].isin(month_dates)]
                peaks = month_df.loc[
                    month_df.groupby("date")[vol_col].idxmax(), time_col
                ].dt.time
                h = [t.hour + t.minute / 60 for t in peaks]
                axes[i].hist(h, bins=bins, edgecolor="black", alpha=0.7)
                axes[i].set_title(f"Month {m}")
                axes[i].set_xlim(0, 24)
            plt.tight_layout()
            plt.show()

        elif granularity == "yearly":
            df["year"] = df[time_col].dt.year
            unique_years = sorted(df["year"].unique())
            nrows = (len(unique_years) + 2) // 3
            fig, axes = plt.subplots(nrows, 3, figsize=(15, nrows * 3))
            axes = axes.flatten()
            for i, y in enumerate(unique_years):
                year_dates = df.loc[df["year"] == y, "date"].unique()
                year_df = df[df["date"].isin(year_dates)]
                peaks = year_df.loc[
                    year_df.groupby("date")[vol_col].idxmax(), time_col
                ].dt.time
                h = [t.hour + t.minute / 60 for t in peaks]
                axes[i].hist(h, bins=bins, edgecolor="black", alpha=0.7)
                axes[i].set_title(f"Year {y}")
                axes[i].set_xlim(0, 24)
            plt.tight_layout()
            plt.show()

        else:
            plt.figure(figsize=(12, 6))
            plt.hist(hours, bins=bins, edgecolor="black", alpha=0.7)
            plt.title("Histogram of Daily Peak RVol Times (All Data)")
            plt.xlabel("Hour of Day")
            plt.ylabel("Frequency")
            plt.xticks(bins)
            plt.xlim(0, 24)
            plt.grid(True, linestyle="--", alpha=0.5)
            plt.tight_layout()
            plt.show()


# =============================================================================
# 8. LASSO VOLATILITY MODEL
# =============================================================================

class LassoVolatilityModel:
    """
    Lasso regression for volatility forecasting using exponentially weighted
    lag features from log returns and squared log returns.
    """

    def __init__(
        self,
        lambda_grid: Optional[np.ndarray] = None,
        test_size: float = 0.3,
    ):
        """
        Parameters
        ----------
        lambda_grid : np.ndarray, optional
            Grid of decay parameters for feature construction.
        test_size : float
            Fraction of data reserved for testing.
        """
        if lambda_grid is None:
            self.lambda_grid = np.array([
                0.001, 0.002, 0.005,
                0.01, 0.02, 0.03, 0.05, 0.07,
                0.1, 0.15, 0.2, 0.3, 0.5, 0.7,
                1.0, 2.0, 3.0, 5.0, 10.0,
            ])
        else:
            self.lambda_grid = lambda_grid

        self.test_size = test_size
        self.scaler = StandardScaler()
        self.lasso = None
        self.lasso_cv = None
        self.results = {}

    def compute_features(
        self,
        log_returns: pd.Series,
        squared_log_returns: pd.Series,
        max_lag: int = 200,
    ) -> pd.DataFrame:
        """
        Construct exponentially weighted sum features.

        For each lambda in the grid:
          R1_t = exp(-lambda) * R1_{t-1} + r_t
          R2_t = exp(-lambda) * R2_{t-1} + r_t^2

        Parameters
        ----------
        log_returns : pd.Series
            Log return series.
        squared_log_returns : pd.Series
            Squared log return series.
        max_lag : int
            Number of initial rows to drop (warm-up period).

        Returns
        -------
        pd.DataFrame
            Feature matrix with 2 * len(lambda_grid) columns.
        """
        n = len(log_returns)
        n_lambda = len(self.lambda_grid)

        result_1 = np.zeros((n, n_lambda))
        result_2 = np.zeros((n, n_lambda))

        result_1[0, :] = log_returns.iloc[0]
        result_2[0, :] = squared_log_returns.iloc[0]

        decay = np.exp(-self.lambda_grid)

        for t in range(1, n):
            result_1[t, :] = decay * result_1[t - 1, :] + log_returns.iloc[t]
            result_2[t, :] = decay * result_2[t - 1, :] + squared_log_returns.iloc[t]

        features = pd.DataFrame(index=log_returns.index)
        for i, lam in enumerate(self.lambda_grid):
            features[f"R1_lambda_{lam}"] = result_1[:, i]
        for i, lam in enumerate(self.lambda_grid):
            features[f"R2_lambda_{lam}"] = np.sqrt(result_2[:, i])

        # Drop warm-up period
        features = features.iloc[max_lag:]

        return features

    def fit(
        self,
        features: pd.DataFrame,
        target: pd.Series,
        lasso_alpha: float = 0.1,
    ) -> Dict:
        """
        Train Lasso and LassoCV models.

        Parameters
        ----------
        features : pd.DataFrame
            Feature matrix.
        target : pd.Series
            Target volatility values (aligned with features).
        lasso_alpha : float
            Regularization strength for basic Lasso.

        Returns
        -------
        dict
            Training and test metrics.
        """
        # Align
        common_idx = features.index.intersection(target.index)
        X = features.loc[common_idx]
        y = target.loc[common_idx]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.test_size, shuffle=False
        )

        # Scale
        X_train_scaled = pd.DataFrame(
            self.scaler.fit_transform(X_train),
            index=X_train.index,
            columns=X_train.columns,
        )
        X_test_scaled = pd.DataFrame(
            self.scaler.transform(X_test),
            index=X_test.index,
            columns=X_test.columns,
        )

        # Lasso
        self.lasso = Lasso(alpha=lasso_alpha)
        self.lasso.fit(X_train_scaled, y_train)
        y_pred = pd.Series(
            self.lasso.predict(X_test_scaled),
            index=y_test.index,
            name="Lasso_Prediction",
        )
        y_train_pred = self.lasso.predict(X_train_scaled)

        # LassoCV
        self.lasso_cv = LassoCV(cv=5)
        self.lasso_cv.fit(X_train_scaled, y_train)
        y_pred_cv = pd.Series(
            self.lasso_cv.predict(X_test_scaled),
            index=y_test.index,
            name="LassoCV_Prediction",
        )
        y_train_pred_cv = self.lasso_cv.predict(X_train_scaled)

        self.results = {
            "y_train": y_train,
            "y_test": y_test,
            "y_pred": y_pred,
            "y_pred_cv": y_pred_cv,
            "lasso_r2_train": r2_score(y_train, y_train_pred),
            "lasso_r2_test": r2_score(y_test, y_pred),
            "lasso_mse": mean_squared_error(y_test, y_pred),
            "lassocv_r2_train": r2_score(y_train, y_train_pred_cv),
            "lassocv_r2_test": r2_score(y_test, y_pred_cv),
            "lassocv_mse": mean_squared_error(y_test, y_pred_cv),
            "lassocv_alpha": self.lasso_cv.alpha_,
        }

        print(f"Lasso    — Train R²: {self.results['lasso_r2_train']:.4f}, "
              f"Test R²: {self.results['lasso_r2_test']:.4f}, "
              f"MSE: {self.results['lasso_mse']:.6e}")
        print(f"LassoCV  — Train R²: {self.results['lassocv_r2_train']:.4f}, "
              f"Test R²: {self.results['lassocv_r2_test']:.4f}, "
              f"MSE: {self.results['lassocv_mse']:.6e}, "
              f"Best α: {self.results['lassocv_alpha']:.6f}")

        return self.results

    def plot_results(self, n_display: int = 500) -> None:
        """
        Generate comprehensive visualization:
        1. Time series comparison (first n_display points)
        2. Actual vs Predicted scatter (Lasso)
        3. Actual vs Predicted scatter (LassoCV)
        4. Residuals over time
        """
        if not self.results:
            print("No results to plot. Call fit() first.")
            return

        y_test = self.results["y_test"]
        y_pred = self.results["y_pred"]
        y_pred_cv = self.results["y_pred_cv"]
        r2 = self.results["lasso_r2_test"]
        r2_cv = self.results["lassocv_r2_test"]

        fig = plt.figure(figsize=(18, 14))

        # Plot 1: Time series
        ax1 = plt.subplot2grid((3, 2), (0, 0), colspan=2, fig=fig)
        n = min(n_display, len(y_test))
        ax1.plot(range(n), y_test.values[:n], label="Actual", alpha=0.7,
                 linewidth=1.5, color="black")
        ax1.plot(range(n), y_pred.values[:n], color="r",
                 label="Lasso Predicted", alpha=0.7, linewidth=1.0)
        ax1.set_xlabel("Time Index")
        ax1.set_ylabel("Volatility")
        ax1.set_title(f"Time Series Comparison (first {n} points)", fontsize=14)
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Plot 2: Lasso scatter
        ax2 = plt.subplot2grid((3, 2), (1, 0), fig=fig)
        ax2.scatter(y_test, y_pred, alpha=0.4, s=15, color="blue")
        ax2.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()],
                 "r--", lw=2, label="Perfect prediction")
        ax2.set_xlabel("Actual")
        ax2.set_ylabel("Predicted")
        ax2.set_title(f"Lasso: R² = {r2:.4f}", fontsize=13)
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # Plot 3: LassoCV scatter
        ax3 = plt.subplot2grid((3, 2), (1, 1), fig=fig)
        ax3.scatter(y_test, y_pred_cv, alpha=0.4, s=15, color="green")
        ax3.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()],
                 "r--", lw=2, label="Perfect prediction")
        ax3.set_xlabel("Actual")
        ax3.set_ylabel("Predicted")
        ax3.set_title(f"LassoCV: R² = {r2_cv:.4f}", fontsize=13)
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        # Plot 4: Residuals
        ax4 = plt.subplot2grid((3, 2), (2, 0), colspan=2, fig=fig)
        residuals = y_test - y_pred
        residuals_cv = y_test - y_pred_cv
        ax4.scatter(range(len(y_test)), residuals, alpha=0.3, s=8,
                    label="Lasso", color="blue")
        ax4.scatter(range(len(y_test)), residuals_cv, alpha=0.3, s=8,
                    label="LassoCV", color="green")
        ax4.axhline(0, color="red", linestyle="--", alpha=0.5, linewidth=2)
        ax4.set_xlabel("Time Index")
        ax4.set_ylabel("Residuals")
        ax4.set_title("Residuals Over Time", fontsize=13)
        ax4.legend()
        ax4.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()


# =============================================================================
# 9. SAMPLE DATA GENERATOR (for testing)
# =============================================================================

class SampleDataGenerator:
    """Generate synthetic OHLC data for testing the pipeline."""

    @staticmethod
    def generate(
        start_datetime: str = "2020-01-01 00:00:00",
        periods: int = 300000,
        freq: str = "1min",
        initial_price: float = 1.12,
        volatility: float = 0.0001,
        seed: int = 42,
    ) -> pd.DataFrame:
        """
        Generate synthetic minute-level OHLC data.

        Parameters
        ----------
        start_datetime : str
            Starting timestamp.
        periods : int
            Number of bars.
        freq : str
            Bar frequency.
        initial_price : float
            Starting price.
        volatility : float
            Per-bar volatility.
        seed : int
            Random seed.

        Returns
        -------
        pd.DataFrame
        """
        rng = np.random.default_rng(seed)

        timestamps = pd.date_range(start=start_datetime, periods=periods, freq=freq)
        returns = rng.normal(0, volatility, periods)
        prices = initial_price * np.exp(np.cumsum(returns))

        high_noise = np.abs(rng.normal(0, volatility * 0.5, periods))
        low_noise = np.abs(rng.normal(0, volatility * 0.5, periods))

        df = pd.DataFrame({
            "DateTime": timestamps,
            "Open": prices,
            "High": prices + high_noise,
            "Low": prices - low_noise,
            "Close": prices * np.exp(rng.normal(0, volatility * 0.1, periods)),
            "Volume": rng.integers(100, 10000, periods),
            "indicator": 0,
        })

        return df


# =============================================================================
# 11. LOG-VARIANCE TRANSFORMATIONS
# =============================================================================

class LogVarianceTransformer:
    """
    Convert realized volatility series to and from log-variance space.

    Provides two static utility methods:
        - to_log_variance:   vol (%)   ->  log-variance
        - from_log_variance: log-variance -> vol (%)

    Used by HAR-family models that fit in log-variance space.
    """

    EPSILON = 1e-9

    @staticmethod
    def to_log_variance(
        series: pd.Series, epsilon: float = 1e-9
    ) -> pd.Series:
        """
        Convert a volatility series (%) to log-variance.

        log_var = log((vol/100)^2 + epsilon) = log(vol^2 * 1e-4 + epsilon)

        Parameters
        ----------
        series : pd.Series
            Volatility in percentage terms (e.g., 8.5 means 8.5%).
        epsilon : float
            Small constant to prevent log(0).

        Returns
        -------
        pd.Series
        """
        variance = (series / 100.0) ** 2
        return np.log(variance + epsilon)

    @staticmethod
    def from_log_variance(log_var_series: pd.Series) -> pd.Series:
        """
        Inverse transform: log-variance back to volatility (%).

        vol = sqrt(exp(log_var)) * 100

        Parameters
        ----------
        log_var_series : pd.Series

        Returns
        -------
        pd.Series
            Volatility in percentage terms.
        """
        return np.sqrt(np.exp(log_var_series)) * 100.0


# ============================================================
# 14. HAR-RV MODEL (Pure Realized Volatility — No IV)
# ============================================================

class HAR_RV_Model:
    """
    Heterogeneous Autoregressive Realized Volatility (HAR-RV) model
    in log-variance space with rolling single-period walk-forward backtest.

    Model (no intercept):
        log(RV^2_{t,t+2h}) = a2*log(RV^2_{t-2h}) + a3*log(RV^2_{t-24h})
                              + a4*log(RV^2_{t-1w}) + epsilon

    This is a pure RV model — no implied volatility, no VRP.
    Uses three autoregressive lags at different horizons to capture
    short-term persistence (2h), daily periodicity (24h), and
    weekly memory (1 week).

    Reference:
        Corsi (2009) — "A simple approximate long-memory model of
        realized volatility."
    """

    EPSILON = 1e-9

    @staticmethod
    def safe_log(x, epsilon=1e-9):
        """
        Compute log(max(x, 0) + epsilon) element-wise.

        Parameters
        ----------
        x : pd.Series, np.ndarray, or scalar
            Input values.
        epsilon : float
            Small constant to prevent log(0).

        Returns
        -------
        Same type as input.
        """
        if isinstance(x, pd.Series):
            return np.log(x.clip(lower=0) + epsilon)
        return np.log(np.maximum(np.asarray(x, dtype=float), 0) + epsilon)

    def walk_forward_backtest(
        self,
        rvol_df: pd.DataFrame,
        vol_col: str,
        time_col: str = "StartDateTime",
        timeframe: int = 120,
        min_train_periods: int = 2,
        period: str = "Q",
        verbose: bool = True,
    ) -> Dict:
        """
        Rolling single-period walk-forward backtest for the HAR-RV model.

        Train on period N, test on period N+1, then roll forward.
        No implied volatility or seasonality weights involved.

        Parameters
        ----------
        rvol_df : pd.DataFrame
            Realized volatility DataFrame with *vol_col* and *time_col*.
        vol_col : str
            Column name for realized volatility.
        time_col : str
            Datetime column.
        timeframe : int
            Minutes per volatility bucket (e.g. 120 for 2-hour).
        min_train_periods : int
            Minimum number of complete periods before the first test.
        period : str
            Pandas period alias: ``"M"`` (monthly) or ``"Q"`` (quarterly).
        verbose : bool
            Print progress information.

        Returns
        -------
        dict
            Keys: ``predictions``, ``coefficients``, ``train_errors``,
            ``test_errors``, ``months``.
        """
        import statsmodels.api as sm
        from sklearn.metrics import r2_score

        slots_per_day = (24 * 60) // timeframe

        # ---- Prepare RV data ----
        df = rvol_df.copy()
        df[time_col] = pd.to_datetime(df[time_col])
        df = df.sort_values(time_col).reset_index(drop=True)
        df["_year_month"] = df[time_col].dt.to_period(period)

        # ---- Compute log(RV^2) and lag features on full dataset ----
        df["log_rv2"] = self.safe_log(df[vol_col] ** 2)
        df["log_rv2_lag1"] = df["log_rv2"].shift(1)               # t - 2h
        df["log_rv2_lag12"] = df["log_rv2"].shift(slots_per_day)   # t - 24h
        df["target"] = df["log_rv2"]                               # log(RV^2_{t,t+2h})

        # Weekly lag — timestamp-safe: same time-of-day, 7 calendar
        # days ago.  Uses exact datetime lookup so weekends/holidays
        # naturally become NaN (dropped later by dropna).
        rv2_by_dt = dict(zip(df[time_col], df["log_rv2"]))
        df["log_rv2_lag_week"] = (
            df[time_col] - pd.Timedelta(days=7)
        ).map(rv2_by_dt)

        # ---- Walk-forward loop ----
        months = sorted(df["_year_month"].unique())

        if verbose:
            period_label = {"M": "monthly", "Q": "quarterly"}.get(
                period, period
            )
            print(f"  HAR-RV Walk-forward setup:")
            print(f"    Periods available: {len(months)} ({period_label})")
            print(f"    Min train periods: {min_train_periods}")
            print(f"    Slots per day: {slots_per_day}")

        all_predictions = []
        all_coefficients = []
        all_train_errors = []
        all_test_errors = []
        all_months = []

        for m_idx in range(min_train_periods, len(months)):
            test_month = months[m_idx]
            train_month = months[m_idx - 1]

            # Rolling single-period: train on previous period,
            # test on the next period
            train_mask = df["_year_month"] == train_month
            test_mask = df["_year_month"] == test_month

            train_data = df[train_mask].copy()
            test_data = df[test_mask].copy()

            if len(train_data) < 50 or len(test_data) < 10:
                continue

            # Feature and target columns — pure RV lags only
            feature_cols = [
                "log_rv2_lag1",       # α₂: lag 2h
                "log_rv2_lag12",      # α₃: lag 24h
                "log_rv2_lag_week",   # α₄: lag 1 week (timestamp-safe)
            ]
            target_col = "target"

            # Drop NaN rows
            train_clean = train_data.dropna(
                subset=feature_cols + [target_col]
            )
            test_clean = test_data.dropna(
                subset=feature_cols + [target_col]
            )

            if len(train_clean) < 30 or len(test_clean) < 5:
                continue

            # OLS fit — NO intercept, NO StandardScaler
            X_train = train_clean[feature_cols]
            y_train = train_clean[target_col]
            X_test = test_clean[feature_cols]
            y_test = test_clean[target_col]

            try:
                model = sm.OLS(y_train, X_train).fit()
            except Exception as e:
                if verbose:
                    print(f"    OLS error at {test_month}: {e}")
                continue

            y_train_pred = model.predict(X_train)
            y_test_pred = model.predict(X_test)

            # Store coefficients
            coef_dict = {
                "month": str(test_month),
                "alpha_2": model.params.get("log_rv2_lag1", np.nan),
                "alpha_3": model.params.get("log_rv2_lag12", np.nan),
                "alpha_4": model.params.get("log_rv2_lag_week", np.nan),
                "r2_train": r2_score(y_train, y_train_pred),
                "r2_test": r2_score(y_test, y_test_pred),
                "n_train": len(train_clean),
                "n_test": len(test_clean),
            }
            all_coefficients.append(coef_dict)

            # Log-ratio std: std( log(actual_vol / predicted_vol) )
            # Convert log-variance back to vol: vol = sqrt(exp(log_var))
            for y_actual, y_pred, err_list in [
                (y_train, y_train_pred, all_train_errors),
                (y_test, y_test_pred, all_test_errors),
            ]:
                actual_vol = np.sqrt(np.exp(y_actual))
                pred_vol = np.sqrt(np.exp(y_pred))
                log_ratio = np.log(actual_vol / pred_vol)
                clean = log_ratio.replace(
                    [np.inf, -np.inf], np.nan
                ).dropna()
                err_list.append(
                    float(clean.std()) if len(clean) > 1 else np.nan
                )

            # Store per-observation predictions
            for i in range(len(test_clean)):
                all_predictions.append({
                    "datetime": test_clean[time_col].iloc[i],
                    "month": str(test_month),
                    "actual_log_var": float(y_test.iloc[i]),
                    "predicted_log_var": float(y_test_pred.iloc[i]),
                    "residual": float(
                        y_test.iloc[i] - y_test_pred.iloc[i]
                    ),
                })

            all_months.append(str(test_month))

        # ---- Compile results ----
        predictions_df = pd.DataFrame(all_predictions)
        if not predictions_df.empty:
            predictions_df = (
                predictions_df.set_index("datetime").sort_index()
            )

        coefficients_df = pd.DataFrame(all_coefficients)

        if verbose:
            n_pred = len(predictions_df)
            overall_r2 = (
                r2_score(
                    predictions_df["actual_log_var"],
                    predictions_df["predicted_log_var"],
                )
                if n_pred > 0
                else np.nan
            )
            print(f"\n  Walk-forward complete:")
            print(f"    Test months: {len(all_months)}")
            print(f"    Total predictions: {n_pred}")
            print(f"    Overall R²: {overall_r2:.4f}")
            print(
                f"    Mean train LogRatio Std: "
                f"{np.nanmean(all_train_errors):.4f}"
            )
            print(
                f"    Mean test LogRatio Std: "
                f"{np.nanmean(all_test_errors):.4f}"
            )

        return {
            "predictions": predictions_df,
            "coefficients": coefficients_df,
            "train_errors": all_train_errors,
            "test_errors": all_test_errors,
            "months": all_months,
        }

    @staticmethod
    def plot_results(results: Dict, pair_name: str = "") -> None:
        """
        Generate three evaluation plots:
            1. Coefficients (a2, a3, a4) over time
            2. Training LogRatio Std over time
            3. Test LogRatio Std over time

        Parameters
        ----------
        results : dict
            Output from walk_forward_backtest().
        pair_name : str
            Currency pair name for plot titles.
        """
        coefficients = results["coefficients"]
        months = results["months"]
        train_errors = results["train_errors"]
        test_errors = results["test_errors"]

        if not months:
            print("No results to plot.")
            return

        fig, axes = plt.subplots(3, 1, figsize=(14, 12))
        x = np.arange(len(months))

        # ---- Plot 1: Rolling Coefficients (no intercept) ----
        ax = axes[0]
        ax.plot(x, coefficients["alpha_2"],
                label=r"$\alpha_2$ (lag 2h)",
                marker=".", markersize=3, linewidth=1)
        ax.plot(x, coefficients["alpha_3"],
                label=r"$\alpha_3$ (lag 24h)",
                marker=".", markersize=3, linewidth=1)
        ax.plot(x, coefficients["alpha_4"],
                label=r"$\alpha_4$ (lag 1w)",
                marker=".", markersize=3, linewidth=1)
        ax.axhline(0, color="black", linestyle="--", alpha=0.3)
        ax.set_ylabel("Coefficient Value")
        ax.set_title(
            f"{pair_name} HAR-RV — Rolling Coefficients "
            f"(Rolling Single-Period, No Intercept)"
        )
        ax.legend(loc="best", fontsize=9)
        ax.grid(True, alpha=0.3)

        # ---- Plot 2: Train LogRatio Std ----
        ax = axes[1]
        ax.plot(x, train_errors, color="steelblue",
                marker=".", markersize=3, linewidth=1)
        ax.axhline(
            np.nanmean(train_errors), color="red", linestyle="--",
            alpha=0.6,
            label=f"Mean = {np.nanmean(train_errors):.4f}",
        )
        ax.set_ylabel("LogRatio Std (Train)")
        ax.set_title(
            "Training Error — Std of log(Actual Vol / Predicted Vol)"
        )
        ax.legend(loc="best", fontsize=9)
        ax.grid(True, alpha=0.3)

        # ---- Plot 3: Test LogRatio Std ----
        ax = axes[2]
        ax.plot(x, test_errors, color="darkorange",
                marker=".", markersize=3, linewidth=1)
        ax.axhline(
            np.nanmean(test_errors), color="red", linestyle="--",
            alpha=0.6,
            label=f"Mean = {np.nanmean(test_errors):.4f}",
        )
        ax.set_ylabel("LogRatio Std (Test)")
        ax.set_title(
            "Test Error — Std of log(Actual Vol / Predicted Vol)"
        )
        ax.legend(loc="best", fontsize=9)
        ax.grid(True, alpha=0.3)

        # X-axis labels — show only years
        seen_years = set()
        tick_pos, tick_lab = [], []
        for idx, m in enumerate(months):
            year = str(m)[:4]
            if year not in seen_years:
                seen_years.add(year)
                tick_pos.append(idx)
                tick_lab.append(year)
        for a in axes:
            a.set_xticks(tick_pos)
            a.set_xticklabels(tick_lab, rotation=0, fontsize=9)
        axes[2].set_xlabel("Year")

        plt.tight_layout()
        plt.show()

    @staticmethod
    def plot_scatter_and_distribution(
        df: pd.DataFrame, column: str, time_col: str = "Train_Group_ID"
    ) -> None:
        """
        Scatter plot over time + histogram for a given column.

        Produces a 2-panel figure:
            Left:  scatter of *column* vs *time_col* with mean line.
            Right: histogram + KDE with summary statistics box.

        Parameters
        ----------
        df : pd.DataFrame
            DataFrame containing the data (e.g., backtest coefficients).
        column : str
            Column to plot.
        time_col : str
            Column used as the x-axis (time / bucket identifier).
        """
        series = df[column].dropna()
        mean_val, std_val = series.mean(), series.std()

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Use numeric x-axis so ticks can be controlled
        x_vals = np.arange(len(df))
        axes[0].scatter(x_vals, df[column], alpha=0.7,
                        color="dodgerblue")
        axes[0].axhline(mean_val, color="gray", linestyle="--",
                        label=f"Mean = {mean_val:.4f}")
        axes[0].set_title(f"{column} Over Time")
        axes[0].set_xlabel("Year")
        axes[0].set_ylabel(column)
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # Show only year labels (at the first occurrence of each year)
        labels = df[time_col].astype(str).values
        seen_years = set()
        tick_pos, tick_lab = [], []
        for idx, lbl in enumerate(labels):
            year = lbl[:4]
            if year not in seen_years:
                seen_years.add(year)
                tick_pos.append(idx)
                tick_lab.append(year)
        axes[0].set_xticks(tick_pos)
        axes[0].set_xticklabels(tick_lab, rotation=0, fontsize=9)

        sns.histplot(series, bins=20, kde=True, ax=axes[1],
                     color="mediumseagreen", edgecolor="black")
        axes[1].set_title(f"{column} Distribution")
        stats_text = (
            f"Mean: {mean_val:.4f}\nStd: {std_val:.4f}\n"
            f"Min: {series.min():.4f}\nMax: {series.max():.4f}"
        )
        axes[1].text(
            0.95, 0.95, stats_text, transform=axes[1].transAxes,
            fontsize=10, va="top", ha="right",
            bbox=dict(facecolor="white", edgecolor="gray", alpha=0.7),
        )

        plt.tight_layout()
        plt.show()


# =============================================================================
# HAR-RS MODEL (Signed-Semivariance HAR)
# =============================================================================

class HAR_RS_Model:
    """
    Signed-semivariance Heterogeneous Autoregressive (HAR-RS) model
    in log-variance space with rolling single-period walk-forward
    backtest.

    Model (no intercept):
        log(RV²_{t,t+2h}) = a2_neg * log(RS⁻²_{t-2h})
                          + a2_pos * log(RS⁺²_{t-2h})
                          + a3     * log(RV²_{t-24h}) + epsilon

    Replaces the first 2h lag of plain HAR with downside and upside
    realized semivariances computed from signed 1-min log returns.
    Captures the asymmetric persistence documented by Patton & Sheppard
    (2015): variance arising from negative-return minutes predicts
    future volatility more strongly than variance from positive-return
    minutes.

    Walk-forward methodology, error metric, and output structure all
    match HAR_RV_Model exactly — so results from both models can be
    compared directly without any transformation

    Key design decisions:
        - epsilon = 1e-9 guard against log(0) via safe_log().
        - Rolling single-period: train on month/quarter N, test on N+1.
        - OLS without intercept (matches HAR_RV_Model convention).
        - Semivariances must come from Close-to-Close 1-min returns;
          the sign decomposition is not defined for Garman-Klass or
          Rogers-Satchell.

    Reference:
        Patton, A. J. & Sheppard, K. (2015). "Good Volatility, Bad
        Volatility: Signed Jumps and the Persistence of Volatility."
        Review of Economics and Statistics 97(3), 683-697.
    """

    EPSILON = 1e-9

    @staticmethod
    def safe_log(x, epsilon=1e-9):
        """
        Compute log(max(x, 0) + epsilon) element-wise.

        Parameters
        ----------
        x : pd.Series, np.ndarray, or scalar
        epsilon : float
            Small constant to prevent log(0).

        Returns
        -------
        Same type as input.
        """
        if isinstance(x, pd.Series):
            return np.log(x.clip(lower=0) + epsilon)
        return np.log(np.maximum(np.asarray(x, dtype=float), 0) + epsilon)

    def walk_forward_backtest(
        self,
        rvol_df: pd.DataFrame,
        vol_col: str,
        rs_neg_col: Optional[str] = None,
        rs_pos_col: Optional[str] = None,
        time_col: str = "StartDateTime",
        timeframe: int = 120,
        min_train_periods: int = 2,
        period: str = "Q",
        verbose: bool = True,
    ) -> Dict:
        """
        Rolling single-period walk-forward backtest for HAR-RS.

        Train on period N, test on period N+1, then roll forward.
        No implied volatility or seasonality weights involved.

        Parameters
        ----------
        rvol_df : pd.DataFrame
            Realized volatility DataFrame with vol_col, the two
            semivariance columns, and time_col.
        vol_col : str
            Column name for total realized volatility (annualized %).
        rs_neg_col : str, optional
            Column name for downside semivol. Defaults to
            ``f"{vol_col}_neg"``.
        rs_pos_col : str, optional
            Column name for upside semivol. Defaults to
            ``f"{vol_col}_pos"``.
        time_col : str
            Datetime column.
        timeframe : int
            Minutes per volatility bucket (e.g. 120 for 2-hour).
        min_train_periods : int
            Minimum number of complete periods before the first test.
        period : str
            Pandas period alias: ``"M"`` (monthly) or ``"Q"`` (quarterly).
        verbose : bool
            Print progress information.

        Returns
        -------
        dict
            Keys: ``predictions``, ``coefficients``, ``train_errors``,
            ``test_errors``, ``months``. Structure matches HAR_RV_Model
            exactly.
        """
        import statsmodels.api as sm
        from sklearn.metrics import r2_score

        if rs_neg_col is None:
            rs_neg_col = f"{vol_col}_neg"
        if rs_pos_col is None:
            rs_pos_col = f"{vol_col}_pos"

        for col in (vol_col, rs_neg_col, rs_pos_col):
            if col not in rvol_df.columns:
                raise ValueError(
                    f"Required column '{col}' not found in rvol_df. "
                    f"Make sure RealizedVolatility.calculate() produces "
                    f"semivariance columns."
                )

        slots_per_day = (24 * 60) // timeframe

        # ---- Prepare data ----
        df = rvol_df.copy()
        df[time_col] = pd.to_datetime(df[time_col])
        df = df.sort_values(time_col).reset_index(drop=True)
        df["_year_month"] = df[time_col].dt.to_period(period)

        # ---- Compute log(vol²) columns and lag features ----
        df["log_rv2"]     = self.safe_log(df[vol_col]    ** 2)
        df["log_rs_neg2"] = self.safe_log(df[rs_neg_col] ** 2)
        df["log_rs_pos2"] = self.safe_log(df[rs_pos_col] ** 2)

        df["log_rs_neg2_lag1"] = df["log_rs_neg2"].shift(1)          # t - 2h, downside
        df["log_rs_pos2_lag1"] = df["log_rs_pos2"].shift(1)          # t - 2h, upside
        df["log_rv2_lag12"]    = df["log_rv2"].shift(slots_per_day)  # t - 24h
        df["target"]           = df["log_rv2"]                        # log(RV²_{t,t+2h})

        # ---- Walk-forward loop ----
        months = sorted(df["_year_month"].unique())

        if verbose:
            period_label = {"M": "monthly", "Q": "quarterly"}.get(period, period)
            print(f"  HAR-RS Walk-forward setup:")
            print(f"    Periods available: {len(months)} ({period_label})")
            print(f"    Min train periods: {min_train_periods}")
            print(f"    Slots per day: {slots_per_day}")
            print(f"    Features: log_rs_neg2_lag1, log_rs_pos2_lag1, log_rv2_lag12")

        all_predictions  = []
        all_coefficients = []
        all_train_errors = []
        all_test_errors  = []
        all_months       = []

        feature_cols = [
            "log_rs_neg2_lag1",   # alpha_2_neg: downside semivar, lag 2h
            "log_rs_pos2_lag1",   # alpha_2_pos: upside semivar, lag 2h
            "log_rv2_lag12",      # alpha_3:     total RV, lag 24h
        ]
        target_col = "target"

        for m_idx in range(min_train_periods, len(months)):
            test_month  = months[m_idx]
            train_month = months[m_idx - 1]

            train_data = df[df["_year_month"] == train_month].copy()
            test_data  = df[df["_year_month"] == test_month].copy()

            if len(train_data) < 50 or len(test_data) < 10:
                continue

            train_clean = train_data.dropna(subset=feature_cols + [target_col])
            test_clean  = test_data.dropna(subset=feature_cols + [target_col])

            if len(train_clean) < 30 or len(test_clean) < 5:
                continue

            X_train = train_clean[feature_cols]
            y_train = train_clean[target_col]
            X_test  = test_clean[feature_cols]
            y_test  = test_clean[target_col]

            try:
                model = sm.OLS(y_train, X_train).fit()
            except Exception as e:
                if verbose:
                    print(f"    OLS error at {test_month}: {e}")
                continue

            y_train_pred = model.predict(X_train)
            y_test_pred  = model.predict(X_test)

            coef_dict = {
                "month":      str(test_month),
                "alpha_2_neg": model.params.get("log_rs_neg2_lag1", np.nan),
                "alpha_2_pos": model.params.get("log_rs_pos2_lag1", np.nan),
                "alpha_3":     model.params.get("log_rv2_lag12",    np.nan),
                "r2_train": r2_score(y_train, y_train_pred),
                "r2_test":  r2_score(y_test,  y_test_pred),
                "n_train": len(train_clean),
                "n_test":  len(test_clean),
            }
            all_coefficients.append(coef_dict)

            # Log-ratio std: std( log(actual_vol / predicted_vol) )
            for y_actual, y_pred, err_list in [
                (y_train, y_train_pred, all_train_errors),
                (y_test,  y_test_pred,  all_test_errors),
            ]:
                actual_vol = np.sqrt(np.exp(y_actual))
                pred_vol   = np.sqrt(np.exp(y_pred))
                log_ratio  = np.log(actual_vol / pred_vol)
                clean = log_ratio.replace([np.inf, -np.inf], np.nan).dropna()
                err_list.append(float(clean.std()) if len(clean) > 1 else np.nan)

            for i in range(len(test_clean)):
                all_predictions.append({
                    "datetime":          test_clean[time_col].iloc[i],
                    "month":             str(test_month),
                    "actual_log_var":    float(y_test.iloc[i]),
                    "predicted_log_var": float(y_test_pred.iloc[i]),
                    "residual":          float(y_test.iloc[i] - y_test_pred.iloc[i]),
                })

            all_months.append(str(test_month))

        # ---- Compile results ----
        predictions_df = pd.DataFrame(all_predictions)
        if not predictions_df.empty:
            predictions_df = predictions_df.set_index("datetime").sort_index()

        coefficients_df = pd.DataFrame(all_coefficients)

        if verbose:
            n_pred = len(predictions_df)
            overall_r2 = (
                r2_score(
                    predictions_df["actual_log_var"],
                    predictions_df["predicted_log_var"],
                )
                if n_pred > 0
                else np.nan
            )
            print(f"\n  Walk-forward complete:")
            print(f"    Test months: {len(all_months)}")
            print(f"    Total predictions: {n_pred}")
            print(f"    Overall R²: {overall_r2:.4f}")
            print(f"    Mean train LogRatio Std: {np.nanmean(all_train_errors):.4f}")
            print(f"    Mean test LogRatio Std:  {np.nanmean(all_test_errors):.4f}")

        return {
            "predictions":   predictions_df,
            "coefficients":  coefficients_df,
            "train_errors":  all_train_errors,
            "test_errors":   all_test_errors,
            "months":        all_months,
        }

    @staticmethod
    def plot_results(results: Dict, pair_name: str = "") -> None:
        """
        Generate three evaluation plots, identical layout to
        HAR_RV_Model.plot_results():
            1. Coefficients (alpha_2_neg, alpha_2_pos, alpha_3) over time
            2. Training LogRatio Std over time
            3. Test LogRatio Std over time

        Parameters
        ----------
        results : dict
            Output from walk_forward_backtest().
        pair_name : str
            Currency pair name for plot titles.
        """
        coefficients = results["coefficients"]
        months       = results["months"]
        train_errors = results["train_errors"]
        test_errors  = results["test_errors"]

        if not months:
            print("No results to plot.")
            return

        fig, axes = plt.subplots(3, 1, figsize=(14, 12))
        x = np.arange(len(months))

        # ---- Plot 1: Rolling Coefficients ----
        # Explicit colors so up/down asymmetry is visually obvious.
        ax = axes[0]
        ax.plot(x, coefficients["alpha_2_neg"],
                label=r"$\alpha_2^-$ (RS$^-$, lag 2h)",
                marker=".", markersize=3, linewidth=1, color="crimson")
        ax.plot(x, coefficients["alpha_2_pos"],
                label=r"$\alpha_2^+$ (RS$^+$, lag 2h)",
                marker=".", markersize=3, linewidth=1, color="seagreen")
        ax.plot(x, coefficients["alpha_3"],
                label=r"$\alpha_3$ (lag 24h)",
                marker=".", markersize=3, linewidth=1, color="steelblue")
        ax.axhline(0, color="black", linestyle="--", alpha=0.3)
        ax.set_ylabel("Coefficient Value")
        ax.set_title(
            f"{pair_name} HAR-RS \u2014 Rolling Coefficients "
            f"(Rolling Single-Period, No Intercept)"
        )
        ax.legend(loc="best", fontsize=9)
        ax.grid(True, alpha=0.3)

        # ---- Plot 2: Train LogRatio Std ----
        ax = axes[1]
        ax.plot(x, train_errors, color="steelblue",
                marker=".", markersize=3, linewidth=1)
        ax.axhline(
            np.nanmean(train_errors), color="red", linestyle="--", alpha=0.6,
            label=f"Mean = {np.nanmean(train_errors):.4f}",
        )
        ax.set_ylabel("LogRatio Std (Train)")
        ax.set_title("Training Error \u2014 Std of log(Actual Vol / Predicted Vol)")
        ax.legend(loc="best", fontsize=9)
        ax.grid(True, alpha=0.3)

        # ---- Plot 3: Test LogRatio Std ----
        ax = axes[2]
        ax.plot(x, test_errors, color="darkorange",
                marker=".", markersize=3, linewidth=1)
        ax.axhline(
            np.nanmean(test_errors), color="red", linestyle="--", alpha=0.6,
            label=f"Mean = {np.nanmean(test_errors):.4f}",
        )
        ax.set_ylabel("LogRatio Std (Test)")
        ax.set_title("Test Error \u2014 Std of log(Actual Vol / Predicted Vol)")
        ax.legend(loc="best", fontsize=9)
        ax.grid(True, alpha=0.3)

        # X-axis: year-only ticks
        seen_years = set()
        tick_pos, tick_lab = [], []
        for idx, m in enumerate(months):
            year = str(m)[:4]
            if year not in seen_years:
                seen_years.add(year)
                tick_pos.append(idx)
                tick_lab.append(year)
        for a in axes:
            a.set_xticks(tick_pos)
            a.set_xticklabels(tick_lab, rotation=0, fontsize=9)
        axes[2].set_xlabel("Year")

        plt.tight_layout()
        plt.show()

    @staticmethod
    def plot_scatter_and_distribution(
        df: pd.DataFrame, column: str, time_col: str = "Train_Group_ID"
    ) -> None:
        """
        Scatter plot over time + histogram for a given column.

        Identical to HAR_RV_Model.plot_scatter_and_distribution() —
        see that method's docstring for parameter details.

        Parameters
        ----------
        df : pd.DataFrame
            DataFrame containing the data (e.g., backtest coefficients).
        column : str
            Column to plot (e.g., ``'alpha_2_neg'``, ``'alpha_3'``).
        time_col : str
            Column used as the x-axis (time / bucket identifier).
        """
        series = df[column].dropna()
        mean_val, std_val = series.mean(), series.std()

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        x_vals = np.arange(len(df))
        axes[0].scatter(x_vals, df[column], alpha=0.7, color="dodgerblue")
        axes[0].axhline(mean_val, color="gray", linestyle="--",
                        label=f"Mean = {mean_val:.4f}")
        axes[0].set_title(f"{column} Over Time")
        axes[0].set_xlabel("Year")
        axes[0].set_ylabel(column)
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        labels = df[time_col].astype(str).values
        seen_years = set()
        tick_pos, tick_lab = [], []
        for idx, lbl in enumerate(labels):
            year = lbl[:4]
            if year not in seen_years:
                seen_years.add(year)
                tick_pos.append(idx)
                tick_lab.append(year)
        axes[0].set_xticks(tick_pos)
        axes[0].set_xticklabels(tick_lab, rotation=0, fontsize=9)

        sns.histplot(series, bins=20, kde=True, ax=axes[1],
                     color="mediumseagreen", edgecolor="black")
        axes[1].set_title(f"{column} Distribution")
        stats_text = (
            f"Mean: {mean_val:.4f}\nStd: {std_val:.4f}\n"
            f"Min: {series.min():.4f}\nMax: {series.max():.4f}"
        )
        axes[1].text(
            0.95, 0.95, stats_text, transform=axes[1].transAxes,
            fontsize=10, va="top", ha="right",
            bbox=dict(facecolor="white", edgecolor="gray", alpha=0.7),
        )

        plt.tight_layout()
        plt.show()
