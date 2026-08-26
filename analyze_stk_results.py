"""
STK Walker-constellation analysis.

Reads AGI STK 12 CSV exports from ./data, produces engineering figures in
./plots, and writes machine-readable summaries to ./results.

Run from the repository root:

    python analyze_stk_results.py
"""

from __future__ import annotations

import json
import re
import warnings
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import PolyCollection
from matplotlib.patches import Patch

# Headless-safe backend for batch execution.
mpl.use("Agg")

# ---------------------------------------------------------------------------
# Scenario constants
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
PLOTS_DIR = ROOT / "plots"
RESULTS_DIR = ROOT / "results"

SCENARIO_START = pd.Timestamp("2026-08-25 17:00:00", tz="UTC")
SCENARIO_END = pd.Timestamp("2026-08-26 17:00:00", tz="UTC")
SCENARIO_DURATION_SEC = (SCENARIO_END - SCENARIO_START).total_seconds()
SCENARIO_DURATION_HR = SCENARIO_DURATION_SEC / 3600.0

# Walker 24/4/1 naming from the scenario table:
#   Plane 1: Satellite111–116
#   Plane 2: Satellite121–126
#   Plane 3: Satellite131–136
#   Plane 4: Satellite141–146
# Tens digit = orbital plane, ones digit = slot. The leading "1" is fixed.
EXPECTED_SATELLITES = [f"Satellite1{plane}{slot}" for plane in range(1, 5) for slot in range(1, 7)]

DURATION_TOL_SEC = 0.05
SCENARIO_BOUND_TOL_SEC = 1.0
UNION_TOL_SEC = 1.0
PLOT_DPI = 300

PLANE_COLORS = {
    1: "#0072B2",
    2: "#E69F00",
    3: "#009E73",
    4: "#CC79A7",
}

_STK_MONTHS = {
    "Jan": 1,
    "Feb": 2,
    "Mar": 3,
    "Apr": 4,
    "May": 5,
    "Jun": 6,
    "Jul": 7,
    "Aug": 8,
    "Sep": 9,
    "Oct": 10,
    "Nov": 11,
    "Dec": 12,
}


# ---------------------------------------------------------------------------
# Plot styling
# ---------------------------------------------------------------------------

def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": PLOT_DPI,
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linewidth": 0.7,
            "axes.axisbelow": True,
            "legend.frameon": False,
            "savefig.bbox": "tight",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def ensure_output_dirs() -> tuple[Path, Path]:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    return PLOTS_DIR, RESULTS_DIR


def save_figure(fig: plt.Figure, stem: str) -> list[Path]:
    paths = []
    for ext in ("png", "pdf"):
        path = PLOTS_DIR / f"{stem}.{ext}"
        fig.savefig(path, dpi=PLOT_DPI)
        paths.append(path)
    plt.close(fig)
    return paths


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------

def find_header_row(path: Path, required_substrings: list[str]) -> int:
    """Return the 0-based line index of the first CSV header matching tokens."""
    required = [s.lower() for s in required_substrings]
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for index, line in enumerate(handle):
            lower = line.lower()
            if all(token in lower for token in required):
                return index
    raise ValueError(f"Could not locate a header row containing {required_substrings} in {path}")


def normalize_column_name(name: object) -> str:
    text = str(name).strip().strip('"')
    text = re.sub(r"\s+", " ", text)
    return text.lower()


def canonical_column_map(columns: list[str]) -> dict[str, str]:
    """Map messy STK headers onto internal names while keeping originals."""
    mapping: dict[str, str] = {}
    for original in columns:
        norm = normalize_column_name(original)
        if "latitude" in norm:
            mapping[original] = "latitude_deg"
        elif "longitude" in norm:
            mapping[original] = "longitude_deg"
        elif "fom" in norm:
            mapping[original] = "fom_value_sec"
        elif "strand" in norm:
            mapping[original] = "strand_name"
        elif "start time" in norm or norm == "start time":
            mapping[original] = "start_time"
        elif "stop time" in norm or norm == "stop time":
            mapping[original] = "stop_time"
        elif "duration" in norm:
            mapping[original] = "duration_sec"
        elif norm == "access":
            mapping[original] = "access_id"
        else:
            mapping[original] = re.sub(r"[^a-z0-9]+", "_", norm).strip("_")
    return mapping


def parse_stk_timestamp(value: object) -> pd.Timestamp:
    """Parse STK UTCG strings such as '25 Aug 2026 18:06:14.441' independently of locale."""
    if pd.isna(value):
        return pd.NaT
    if isinstance(value, pd.Timestamp):
        ts = value
        return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")

    text = str(value).strip().strip('"')
    parts = text.split()
    if len(parts) < 4:
        raise ValueError(f"Unrecognized STK timestamp: {value!r}")

    day = int(parts[0])
    month_token = parts[1][:3]
    if month_token not in _STK_MONTHS:
        raise ValueError(f"Unrecognized STK month in timestamp: {value!r}")
    month = _STK_MONTHS[month_token]
    year = int(parts[2])
    time_token = parts[3]
    hour_s, minute_s, second_s = time_token.split(":")
    if "." in second_s:
        whole, frac = second_s.split(".", 1)
        micro = int(frac.ljust(6, "0")[:6])
        second = int(whole)
    else:
        second = int(second_s)
        micro = 0
    return pd.Timestamp(
        year=year,
        month=month,
        day=day,
        hour=int(hour_s),
        minute=int(minute_s),
        second=second,
        microsecond=micro,
        tz="UTC",
    )


def wrap_longitude(lon: np.ndarray | pd.Series) -> np.ndarray:
    """Convert STK 0–360 longitudes to the [-180, 180) plotting convention."""
    arr = np.asarray(lon, dtype=float)
    return ((arr + 180.0) % 360.0) - 180.0


def elapsed_hours(timestamps: pd.Series) -> pd.Series:
    return (timestamps - SCENARIO_START).dt.total_seconds() / 3600.0


def extract_satellite_metadata(strand_or_name: str) -> tuple[str, int, int]:
    """Return (satellite, plane, slot) from a strand string or satellite name."""
    match = re.search(r"(Satellite\d+)", str(strand_or_name))
    if not match:
        raise ValueError(f"Could not extract a satellite name from {strand_or_name!r}")
    satellite = match.group(1)
    digits = re.search(r"(\d+)$", satellite)
    if digits is None or len(digits.group(1)) < 3:
        raise ValueError(f"Unexpected satellite identifier: {satellite!r}")
    code = digits.group(1)
    # Explicit Walker table: Satellite1{plane}{slot}
    plane = int(code[-2])
    slot = int(code[-1])
    if plane not in (1, 2, 3, 4) or slot not in (1, 2, 3, 4, 5, 6):
        warnings.warn(f"Unexpected plane/slot in {satellite}: plane={plane}, slot={slot}")
    return satellite, plane, slot


# ---------------------------------------------------------------------------
# Interval utilities
# ---------------------------------------------------------------------------

def as_datetime64_ns(values) -> np.ndarray:
    """Return timezone-naive UTC datetime64[ns] for interval arithmetic."""
    if len(values) == 0:
        return np.array([], dtype="datetime64[ns]")
    series = pd.to_datetime(pd.Series(values), utc=True)
    return series.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy(dtype="datetime64[ns]")


def utc_naive_timestamp(ts: pd.Timestamp) -> pd.Timestamp:
    if ts.tzinfo is not None:
        return ts.tz_convert("UTC").tz_localize(None)
    return ts


def merge_intervals(
    starts: np.ndarray,
    stops: np.ndarray,
    tolerance_sec: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Merge overlapping or contiguous intervals. Inputs are datetime64[ns]."""
    starts = as_datetime64_ns(starts)
    stops = as_datetime64_ns(stops)
    if len(starts) == 0:
        return starts, stops
    order = np.argsort(starts)
    starts = starts[order]
    stops = stops[order]

    merged_starts = [starts[0]]
    merged_stops = [stops[0]]
    tol = np.timedelta64(int(round(tolerance_sec * 1e9)), "ns")
    for start, stop in zip(starts[1:], stops[1:]):
        if start <= merged_stops[-1] + tol:
            if stop > merged_stops[-1]:
                merged_stops[-1] = stop
        else:
            merged_starts.append(start)
            merged_stops.append(stop)
    return np.array(merged_starts), np.array(merged_stops)


def interval_durations_sec(starts: np.ndarray, stops: np.ndarray) -> np.ndarray:
    return (stops - starts) / np.timedelta64(1, "s")


def compute_contact_gaps(
    starts: np.ndarray,
    stops: np.ndarray,
    scenario_start: pd.Timestamp = SCENARIO_START,
    scenario_end: pd.Timestamp = SCENARIO_END,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (gap_start, gap_stop) arrays for positive no-contact intervals."""
    start64 = np.datetime64(utc_naive_timestamp(scenario_start).to_datetime64())
    end64 = np.datetime64(utc_naive_timestamp(scenario_end).to_datetime64())
    starts = as_datetime64_ns(starts)
    stops = as_datetime64_ns(stops)
    gap_starts: list[np.datetime64] = []
    gap_stops: list[np.datetime64] = []

    if len(starts) == 0:
        return np.array([start64]), np.array([end64])

    if starts[0] > start64:
        gap_starts.append(start64)
        gap_stops.append(starts[0])
    for prev_stop, next_start in zip(stops[:-1], starts[1:]):
        if next_start > prev_stop:
            gap_starts.append(prev_stop)
            gap_stops.append(next_start)
    if stops[-1] < end64:
        gap_starts.append(stops[-1])
        gap_stops.append(end64)

    if not gap_starts:
        return np.array([], dtype="datetime64[ns]"), np.array([], dtype="datetime64[ns]")
    return np.array(gap_starts), np.array(gap_stops)


def weighted_quantile(values: np.ndarray, weights: np.ndarray, quantiles: np.ndarray) -> np.ndarray:
    """Area-weighted quantile of ``values`` (weights need not sum to 1)."""
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    quantiles = np.asarray(quantiles, dtype=float)
    if np.any((quantiles < 0) | (quantiles > 1)):
        raise ValueError("quantiles must lie in [0, 1]")
    order = np.argsort(values)
    values = values[order]
    weights = weights[order]
    cdf = np.cumsum(weights)
    total = cdf[-1]
    if total <= 0:
        raise ValueError("weights must sum to a positive value")
    cdf = cdf / total
    return np.interp(quantiles, cdf, values)


def weighted_cdf(values: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(values)
    sorted_values = np.asarray(values, dtype=float)[order]
    sorted_weights = np.asarray(weights, dtype=float)[order]
    cdf = np.cumsum(sorted_weights)
    cdf = cdf / cdf[-1]
    return sorted_values, cdf


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def load_and_clean_fom(path: Path) -> pd.DataFrame:
    header_row = find_header_row(path, ["latitude", "longitude"])
    # skip_blank_lines=False: header_row is a physical file line, including STK blank rows.
    df = pd.read_csv(path, header=header_row, encoding="utf-8-sig", skip_blank_lines=False)
    original_columns = list(df.columns)
    df = df.rename(columns=canonical_column_map(original_columns))
    df = df.dropna(how="all")

    print("\n[FOM] file:", path.name)
    print("[FOM] original columns:", original_columns)
    print("[FOM] internal columns:", list(df.columns))
    print("[FOM] rows x cols:", df.shape)
    print("[FOM] header row index:", header_row)
    print("[FOM] source units: seconds (column 'FOM Value (sec)'); converted to minutes for analysis.")

    df["latitude_deg"] = pd.to_numeric(df["latitude_deg"], errors="coerce")
    df["longitude_deg"] = pd.to_numeric(df["longitude_deg"], errors="coerce")
    df["fom_value_sec"] = pd.to_numeric(df["fom_value_sec"], errors="coerce")
    df = df.dropna(subset=["latitude_deg", "longitude_deg", "fom_value_sec"]).copy()

    df["fom_value_min"] = df["fom_value_sec"] / 60.0
    df["longitude_stk_deg"] = df["longitude_deg"]
    df["longitude_plot_deg"] = wrap_longitude(df["longitude_stk_deg"].to_numpy())
    df["area_weight"] = np.cos(np.deg2rad(df["latitude_deg"].to_numpy()))
    return df.reset_index(drop=True)


def _finalize_access_frame(df: pd.DataFrame, label: str) -> pd.DataFrame:
    df["start_time"] = df["start_time"].map(parse_stk_timestamp)
    df["stop_time"] = df["stop_time"].map(parse_stk_timestamp)
    df["duration_sec"] = pd.to_numeric(df["duration_sec"], errors="coerce")
    df["duration_min"] = df["duration_sec"] / 60.0
    df["start_elapsed_hr"] = elapsed_hours(df["start_time"])
    df["stop_elapsed_hr"] = elapsed_hours(df["stop_time"])
    df["computed_duration_sec"] = (df["stop_time"] - df["start_time"]).dt.total_seconds()
    print(f"[{label}] rows x cols:", df.shape)
    print(f"[{label}] time span: {df['start_time'].min()} -> {df['stop_time'].max()}")
    return df.reset_index(drop=True)


def load_complete_chain(path: Path) -> pd.DataFrame:
    header_row = find_header_row(path, ["start time", "stop time"])
    df = pd.read_csv(path, header=header_row, encoding="utf-8-sig", skip_blank_lines=False)
    original_columns = list(df.columns)
    df = df.rename(columns=canonical_column_map(original_columns))
    df = df.dropna(how="all")
    print("\n[Complete Chain] file:", path.name)
    print("[Complete Chain] original columns:", original_columns)
    print("[Complete Chain] internal columns:", list(df.columns))
    print("[Complete Chain] header row index:", header_row)
    return _finalize_access_frame(df, "Complete Chain")


def load_individual_strands(path: Path) -> pd.DataFrame:
    header_row = find_header_row(path, ["strand name", "start time"])
    df = pd.read_csv(path, header=header_row, encoding="utf-8-sig", skip_blank_lines=False)
    original_columns = list(df.columns)
    df = df.rename(columns=canonical_column_map(original_columns))
    df = df.dropna(how="all")
    print("\n[Individual Strands] file:", path.name)
    print("[Individual Strands] original columns:", original_columns)
    print("[Individual Strands] internal columns:", list(df.columns))
    print("[Individual Strands] header row index:", header_row)

    meta = df["strand_name"].map(extract_satellite_metadata)
    df["satellite"] = meta.map(lambda item: item[0])
    df["plane"] = meta.map(lambda item: item[1]).astype(int)
    df["slot"] = meta.map(lambda item: item[2]).astype(int)
    df["satellite"] = pd.Categorical(df["satellite"], categories=EXPECTED_SATELLITES, ordered=True)
    return _finalize_access_frame(df, "Individual Strands")


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def _compare_interval_sets(
    name_a: str,
    starts_a: np.ndarray,
    stops_a: np.ndarray,
    name_b: str,
    starts_b: np.ndarray,
    stops_b: np.ndarray,
    tolerance_sec: float,
) -> dict:
    dur_a = float(np.sum(interval_durations_sec(starts_a, stops_a))) if len(starts_a) else 0.0
    dur_b = float(np.sum(interval_durations_sec(starts_b, stops_b))) if len(starts_b) else 0.0
    report = {
        "n_a": int(len(starts_a)),
        "n_b": int(len(starts_b)),
        "duration_a_sec": dur_a,
        "duration_b_sec": dur_b,
        "duration_delta_sec": abs(dur_a - dur_b),
        "count_match": len(starts_a) == len(starts_b),
        "max_boundary_delta_sec": None,
        "consistent": True,
        "warnings": [],
    }
    if abs(dur_a - dur_b) > tolerance_sec:
        report["consistent"] = False
        report["warnings"].append(
            f"Union duration differs: {name_a}={dur_a:.3f}s vs {name_b}={dur_b:.3f}s "
            f"(delta={abs(dur_a - dur_b):.3f}s)"
        )
    if len(starts_a) != len(starts_b):
        report["consistent"] = False
        report["warnings"].append(
            f"Merged interval counts differ: {name_a}={len(starts_a)} vs {name_b}={len(starts_b)}"
        )
        return report

    if len(starts_a) == 0:
        return report

    start_delta = np.abs(interval_durations_sec(starts_a, starts_b))
    stop_delta = np.abs(interval_durations_sec(stops_a, stops_b))
    max_delta = float(np.max(np.concatenate([start_delta, stop_delta])))
    report["max_boundary_delta_sec"] = max_delta
    if max_delta > tolerance_sec:
        report["consistent"] = False
        report["warnings"].append(
            f"Interval boundaries differ by up to {max_delta:.3f}s between {name_a} and {name_b}"
        )
    return report


def validate_datasets(fom: pd.DataFrame, chain: pd.DataFrame, strands: pd.DataFrame) -> dict:
    print("\n========== DATA VALIDATION ==========")
    report: dict = {"ok": True, "messages": []}

    lat_min = float(fom["latitude_deg"].min())
    lat_max = float(fom["latitude_deg"].max())
    print(f"[Check 1] FOM latitude range: {lat_min:.3f} to {lat_max:.3f} deg")
    if lat_min < -72 or lat_max > 72:
        report["ok"] = False
        report["messages"].append(f"FOM latitudes outside expected ~[-70, 70]: {lat_min}, {lat_max}")
    else:
        print("         within expected coverage band of approximately -70 to +70 deg.")

    present = set(strands["satellite"].astype(str).unique())
    expected = set(EXPECTED_SATELLITES)
    missing = sorted(expected - present)
    extra = sorted(present - expected)
    print(f"[Check 2] Individual-strand satellites: {len(present)} unique names")
    if missing:
        print(f"         satellites with ZERO accesses (retained in aggregates): {missing}")
        report["messages"].append(f"Zero-access satellites: {missing}")
    if extra:
        report["ok"] = False
        report["messages"].append(f"Unexpected satellite names: {extra}")
        print(f"         WARNING unexpected names: {extra}")
    if not missing and not extra:
        print("         all 24 expected Walker satellites are represented.")

    chain_delta = (chain["computed_duration_sec"] - chain["duration_sec"]).abs()
    strand_delta = (strands["computed_duration_sec"] - strands["duration_sec"]).abs()
    print(
        f"[Check 3] Duration vs stop-start: complete-chain max |delta|={chain_delta.max():.4f}s, "
        f"strands max |delta|={strand_delta.max():.4f}s"
    )
    if chain_delta.max() > DURATION_TOL_SEC or strand_delta.max() > DURATION_TOL_SEC:
        report["ok"] = False
        report["messages"].append("Access duration does not match stop-start within tolerance.")
    else:
        print(f"         all durations match within {DURATION_TOL_SEC}s.")

    strand_start_ok = strands["start_time"] >= SCENARIO_START - pd.Timedelta(seconds=SCENARIO_BOUND_TOL_SEC)
    strand_stop_ok = strands["stop_time"] <= SCENARIO_END + pd.Timedelta(seconds=SCENARIO_BOUND_TOL_SEC)
    n_outside = int((~strand_start_ok | ~strand_stop_ok).sum())
    print(f"[Check 4] Individual strand intervals outside the 24-hour scenario: {n_outside}")
    if n_outside:
        report["ok"] = False
        report["messages"].append(f"{n_outside} strand interval(s) fall outside the scenario window.")

    merged_strand_starts, merged_strand_stops = merge_intervals(
        strands["start_time"].to_numpy(),
        strands["stop_time"].to_numpy(),
        tolerance_sec=0.01,
    )
    merged_chain_starts, merged_chain_stops = merge_intervals(
        chain["start_time"].to_numpy(),
        chain["stop_time"].to_numpy(),
        tolerance_sec=0.01,
    )
    union_cmp = _compare_interval_sets(
        "union(individual strands)",
        merged_strand_starts,
        merged_strand_stops,
        "complete chain",
        merged_chain_starts,
        merged_chain_stops,
        UNION_TOL_SEC,
    )
    report["union_comparison"] = union_cmp
    print("[Check 5] Union of individual strands vs complete-chain access:")
    print(f"         merged strand intervals: {union_cmp['n_a']}, duration={union_cmp['duration_a_sec']:.3f}s")
    print(f"         merged chain intervals:  {union_cmp['n_b']}, duration={union_cmp['duration_b_sec']:.3f}s")
    print(f"         duration delta: {union_cmp['duration_delta_sec']:.4f}s")
    if union_cmp["max_boundary_delta_sec"] is not None:
        print(f"         max boundary delta: {union_cmp['max_boundary_delta_sec']:.4f}s")
    if union_cmp["consistent"]:
        print("         consistent within tolerance.")
    else:
        report["ok"] = False
        for warning in union_cmp["warnings"]:
            print(f"         WARNING: {warning}")
            report["messages"].append(warning)

    sum_individual = float(strands["duration_sec"].sum())
    union_duration = union_cmp["duration_b_sec"]
    print("[Check 6] Sum of individual contact times vs constellation union availability:")
    print(f"         sum(individual durations) = {sum_individual:.3f}s ({sum_individual / 60.0:.3f} min)")
    print(f"         union constellation contact = {union_duration:.3f}s ({union_duration / 60.0:.3f} min)")
    if sum_individual > union_duration + UNION_TOL_SEC:
        overlap_sec = sum_individual - union_duration
        print(
            f"         expected: individual sum exceeds union by {overlap_sec:.3f}s "
            f"because multiple satellites can be in view simultaneously."
        )
        report["simultaneous_overlap_sec"] = overlap_sec
    else:
        report["simultaneous_overlap_sec"] = max(0.0, sum_individual - union_duration)

    if report["ok"]:
        print("Validation: all checks passed.")
    else:
        print("Validation: one or more checks reported issues (see warnings above).")
    return report


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def aggregate_satellite_stats(strands: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        strands.groupby("satellite", observed=False)
        .agg(
            n_passes=("duration_sec", "count"),
            total_contact_sec=("duration_sec", "sum"),
            mean_pass_sec=("duration_sec", "mean"),
            median_pass_sec=("duration_sec", "median"),
            max_pass_sec=("duration_sec", "max"),
        )
        .reindex(EXPECTED_SATELLITES)
    )
    grouped["n_passes"] = grouped["n_passes"].fillna(0).astype(int)
    for col in ("total_contact_sec", "mean_pass_sec", "median_pass_sec", "max_pass_sec"):
        grouped[col] = grouped[col].fillna(0.0)
    grouped = grouped.reset_index().rename(columns={"index": "satellite"})
    if "satellite" not in grouped.columns:
        grouped = grouped.rename(columns={grouped.columns[0]: "satellite"})
    grouped["satellite"] = pd.Categorical(grouped["satellite"], categories=EXPECTED_SATELLITES, ordered=True)
    meta = grouped["satellite"].astype(str).map(extract_satellite_metadata)
    grouped["plane"] = meta.map(lambda item: item[1]).astype(int)
    grouped["slot"] = meta.map(lambda item: item[2]).astype(int)
    grouped["total_contact_min"] = grouped["total_contact_sec"] / 60.0
    grouped["mean_pass_min"] = grouped["mean_pass_sec"] / 60.0
    grouped["median_pass_min"] = grouped["median_pass_sec"] / 60.0
    grouped["max_pass_min"] = grouped["max_pass_sec"] / 60.0
    return grouped.sort_values("satellite").reset_index(drop=True)


def chain_contact_metrics(chain: pd.DataFrame) -> dict:
    starts, stops = merge_intervals(
        chain["start_time"].to_numpy(),
        chain["stop_time"].to_numpy(),
        tolerance_sec=0.01,
    )
    durations = interval_durations_sec(starts, stops) if len(starts) else np.array([])
    gap_starts, gap_stops = compute_contact_gaps(starts, stops)
    gaps = interval_durations_sec(gap_starts, gap_stops) if len(gap_starts) else np.array([])
    union_sec = float(durations.sum()) if len(durations) else 0.0
    return {
        "merged_starts": starts,
        "merged_stops": stops,
        "durations_sec": durations,
        "gap_starts": gap_starts,
        "gap_stops": gap_stops,
        "gaps_sec": gaps,
        "n_intervals": int(len(starts)),
        "union_sec": union_sec,
        "union_min": union_sec / 60.0,
        "union_hr": union_sec / 3600.0,
        "availability_fraction": union_sec / SCENARIO_DURATION_SEC,
    }


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------

def _grid_cell_vertices(fom: pd.DataFrame) -> tuple[list[np.ndarray], np.ndarray]:
    """Build longitude/latitude rectangles for the (possibly irregular) STK grid."""
    unique_lats = np.sort(fom["latitude_deg"].unique())
    dlat = float(np.median(np.diff(unique_lats))) if len(unique_lats) > 1 else 6.0

    dlon_by_lat: dict[float, float] = {}
    for lat, grp in fom.groupby(fom["latitude_deg"].round(6)):
        lons = np.sort(grp["longitude_plot_deg"].to_numpy())
        if len(lons) >= 2:
            diffs = np.diff(lons)
            wrap = (lons[0] + 360.0) - lons[-1]
            candidates = np.concatenate([diffs, [wrap]]) if wrap > 1e-6 else diffs
            dlon_by_lat[float(lat)] = float(np.median(candidates))
        else:
            dlon_by_lat[float(lat)] = 6.0

    verts: list[np.ndarray] = []
    values: list[float] = []
    for row in fom.itertuples(index=False):
        lat = float(row.latitude_deg)
        lon = float(row.longitude_plot_deg)
        dlon = dlon_by_lat.get(round(lat, 6), 6.0)
        # groupby key is the rounded latitude; fall back to nearest dict key
        if dlon == 6.0 and round(lat, 6) not in dlon_by_lat:
            nearest = min(dlon_by_lat, key=lambda key: abs(key - round(lat, 6)))
            dlon = dlon_by_lat[nearest]
        left, right = lon - dlon / 2.0, lon + dlon / 2.0
        bottom, top = lat - dlat / 2.0, lat + dlat / 2.0
        rects = []
        if left < -180.0:
            rects = [(-180.0, right, bottom, top), (left + 360.0, 180.0, bottom, top)]
        elif right > 180.0:
            rects = [(-180.0, right - 360.0, bottom, top), (left, 180.0, bottom, top)]
        else:
            rects = [(left, right, bottom, top)]
        for x0, x1, y0, y1 in rects:
            verts.append(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float))
            values.append(float(row.fom_value_min))
    return verts, np.asarray(values, dtype=float)


def _satellite_colors(planes: pd.Series) -> list[str]:
    return [PLANE_COLORS[int(plane)] for plane in planes]


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def plot_global_revisit_map(fom: pd.DataFrame) -> list[Path]:
    verts, values = _grid_cell_vertices(fom)
    fig, ax = plt.subplots(figsize=(12.5, 5.6), constrained_layout=True)
    cmap = plt.get_cmap("viridis")
    collection = PolyCollection(
        verts,
        array=values,
        cmap=cmap,
        edgecolors="none",
        linewidths=0.0,
    )
    ax.add_collection(collection)
    ax.set_xlim(-180.0, 180.0)
    ax.set_ylim(-70.0, 70.0)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Longitude [deg]")
    ax.set_ylabel("Latitude [deg]")
    ax.set_title("Average Revisit Time Across Coverage Region")
    ax.set_xticks(np.arange(-180, 181, 60))
    ax.set_yticks(np.arange(-70, 71, 20))
    cbar = fig.colorbar(collection, ax=ax, pad=0.015, fraction=0.03)
    cbar.set_label("Average revisit time [min]")
    ax.grid(True, color="0.85", linewidth=0.4)
    return save_figure(fig, "01_global_revisit_time_map")


def plot_revisit_vs_latitude(fom: pd.DataFrame) -> list[Path]:
    stats = (
        fom.groupby("latitude_deg", sort=True)["fom_value_min"]
        .agg(
            median="median",
            p25=lambda s: np.percentile(s, 25),
            p75=lambda s: np.percentile(s, 75),
            mean="mean",
        )
        .reset_index()
        .sort_values("latitude_deg")
    )
    fig, ax = plt.subplots(figsize=(9.5, 5.6), constrained_layout=True)
    ax.fill_between(
        stats["latitude_deg"],
        stats["p25"],
        stats["p75"],
        color="#0072B2",
        alpha=0.22,
        label="25th–75th percentile",
        linewidth=0,
    )
    ax.plot(stats["latitude_deg"], stats["median"], color="#0072B2", lw=2.0, label="Median")
    ax.plot(stats["latitude_deg"], stats["mean"], color="#D55E00", lw=1.4, ls="--", label="Mean")
    ax.axvline(0.0, color="0.35", lw=0.9, ls=":")
    ax.set_xlabel("Latitude [deg]")
    ax.set_ylabel("Average revisit time [min]")
    ax.set_title("Revisit Performance as a Function of Latitude")
    ax.legend(loc="best")
    return save_figure(fig, "02_revisit_vs_latitude")


def plot_revisit_cdf(fom: pd.DataFrame) -> tuple[list[Path], dict]:
    values = fom["fom_value_min"].to_numpy()
    weights = fom["area_weight"].to_numpy()
    x, cdf = weighted_cdf(values, weights)
    quantiles = np.array([0.50, 0.80, 0.90, 0.95])
    qvals = weighted_quantile(values, weights, quantiles)
    metrics = {f"area_weighted_p{int(q * 100)}": float(v) for q, v in zip(quantiles, qvals)}
    thresholds = [10.0, 20.0, 30.0, 60.0]
    vmax = float(np.max(values))
    xmin, xmax = 0.0, max(vmax * 1.05, 5.0)

    fig, ax = plt.subplots(figsize=(9.0, 5.6), constrained_layout=True)
    ax.plot(x, cdf * 100.0, color="#0072B2", lw=2.0, drawstyle="steps-post")
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(0.0, 100.0)
    vmin = float(np.min(values))
    for t in thresholds:
        # Draw only thresholds at or near the observed revisit-time range.
        if (0.8 * vmin) <= t <= xmax:
            ax.axvline(t, color="0.45", lw=0.8, ls="--")
            ax.text(t, 102.0, f"{int(t)} min", ha="center", va="bottom", fontsize=8, color="0.35", clip_on=False)
    ax.set_xlabel("Average revisit time requirement [min]")
    ax.set_ylabel("Covered surface area meeting requirement [%]")
    ax.set_title("Fraction of Coverage Region Meeting a Revisit-Time Requirement")
    for q, v in zip(quantiles, qvals):
        ax.axhline(q * 100.0, color="0.85", lw=0.5, ls=":")
        ax.plot([v], [q * 100.0], "o", color="#D55E00", ms=4.5)
    return save_figure(fig, "03_revisit_time_area_weighted_cdf"), metrics


def plot_complete_access_timeline(chain: pd.DataFrame, metrics: dict) -> list[Path]:
    fig, ax = plt.subplots(figsize=(12.5, 2.6), constrained_layout=True)
    spans = [
        (float(start), float(stop - start))
        for start, stop in zip(chain["start_elapsed_hr"], chain["stop_elapsed_hr"])
    ]
    ax.broken_barh(spans, (0.18, 0.64), facecolors="#0072B2", edgecolors="none")
    ax.set_xlim(0.0, 24.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_yticks([0.5])
    ax.set_yticklabels(["Goldstone ↔ constellation"])
    ax.set_xlabel("Elapsed scenario time [hr]")
    ax.set_title("Goldstone Contact Availability — Walker Constellation")
    ax.set_xticks(np.arange(0, 25, 2))
    ax.grid(True, axis="x")
    ax.grid(False, axis="y")
    avail_pct = 100.0 * metrics["availability_fraction"]
    ax.text(
        0.99,
        1.12,
        f"{metrics['n_intervals']} intervals  |  {metrics['union_hr']:.2f} hr contact  |  {avail_pct:.1f}% availability",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=9,
        color="0.25",
    )
    return save_figure(fig, "04_goldstone_constellation_access_timeline")


def plot_gap_cdf(metrics: dict) -> tuple[list[Path], dict]:
    gaps_min = metrics["gaps_sec"] / 60.0 if len(metrics["gaps_sec"]) else np.array([])
    gap_stats = {
        "n_gaps": int(len(gaps_min)),
        "median_gap_min": float(np.median(gaps_min)) if len(gaps_min) else None,
        "mean_gap_min": float(np.mean(gaps_min)) if len(gaps_min) else None,
        "max_gap_min": float(np.max(gaps_min)) if len(gaps_min) else None,
        "p90_gap_min": float(np.percentile(gaps_min, 90)) if len(gaps_min) else None,
    }
    fig, ax = plt.subplots(figsize=(8.8, 5.6), constrained_layout=True)
    if len(gaps_min) == 0:
        ax.text(0.5, 0.5, "No positive no-contact gaps", ha="center", va="center")
    else:
        x = np.sort(gaps_min)
        y = 100.0 * np.arange(1, len(x) + 1) / len(x)
        ax.plot(x, y, color="#0072B2", lw=2.0, drawstyle="steps-post")
        annotations = [
            (gap_stats["median_gap_min"], "median", "#D55E00", "--"),
            (gap_stats["mean_gap_min"], "mean", "#009E73", "-."),
            (gap_stats["p90_gap_min"], "P90", "#CC79A7", ":"),
            (gap_stats["max_gap_min"], "max", "0.35", "--"),
        ]
        for value, label, color, ls in annotations:
            ax.axvline(value, color=color, lw=1.1, ls=ls, label=f"{label} = {value:.1f} min")
        ax.legend(loc="lower right")
    ax.set_ylim(0.0, 100.0)
    ax.set_xlabel("No-contact gap duration [min]")
    ax.set_ylabel("Cumulative fraction of gaps [%]")
    ax.set_title("Distribution of Goldstone No-Contact Intervals")
    return save_figure(fig, "05_no_contact_gap_cdf"), gap_stats


def plot_satellite_access_timeline(strands: pd.DataFrame) -> list[Path]:
    y_index = {name: i for i, name in enumerate(EXPECTED_SATELLITES)}
    fig, ax = plt.subplots(figsize=(13.0, 8.4), constrained_layout=True)
    for plane, color in PLANE_COLORS.items():
        subset = strands[strands["plane"] == plane]
        spans_by_sat: dict[str, list[tuple[float, float]]] = {}
        for row in subset.itertuples(index=False):
            spans_by_sat.setdefault(str(row.satellite), []).append(
                (float(row.start_elapsed_hr), float(row.stop_elapsed_hr - row.start_elapsed_hr))
            )
        for sat, spans in spans_by_sat.items():
            ax.broken_barh(spans, (y_index[sat] - 0.36, 0.72), facecolors=color, edgecolors="none")
    for boundary in (5.5, 11.5, 17.5):
        ax.axhline(boundary, color="0.55", lw=0.8, ls="-")
    ax.set_xlim(0.0, 24.0)
    # Listed satellite order reads top-to-bottom (Satellite111 at the top).
    ax.set_ylim(len(EXPECTED_SATELLITES) - 0.2, -0.8)
    ax.set_yticks(range(len(EXPECTED_SATELLITES)))
    ax.set_yticklabels(EXPECTED_SATELLITES)
    ax.set_xlabel("Elapsed scenario time [hr]")
    ax.set_ylabel("Walker satellite")
    ax.set_title("Goldstone Access Timeline by Satellite")
    ax.set_xticks(np.arange(0, 25, 2))
    ax.grid(True, axis="x")
    ax.grid(False, axis="y")
    legend_handles = [Patch(facecolor=PLANE_COLORS[p], label=f"Plane {p}") for p in range(1, 5)]
    ax.legend(handles=legend_handles, loc="upper right", ncol=4, bbox_to_anchor=(1.0, 1.08))
    return save_figure(fig, "06_per_satellite_access_timeline")


def plot_contact_time_per_satellite(sat_stats: pd.DataFrame) -> list[Path]:
    fig, ax = plt.subplots(figsize=(12.2, 5.8), constrained_layout=True)
    x = np.arange(len(sat_stats))
    colors = _satellite_colors(sat_stats["plane"])
    ax.bar(x, sat_stats["total_contact_min"], color=colors, width=0.78, edgecolor="none")
    mean_val = float(sat_stats["total_contact_min"].mean())
    ax.axhline(mean_val, color="0.2", lw=1.2, ls="--", label=f"Mean = {mean_val:.1f} min")
    ax.set_xticks(x)
    ax.set_xticklabels(sat_stats["satellite"].astype(str), rotation=60, ha="right")
    ax.set_ylabel("Total contact time [min]")
    ax.set_xlabel("Satellite")
    ax.set_title("Total Goldstone Contact Time per Satellite")
    legend_handles = [Patch(facecolor=PLANE_COLORS[p], label=f"Plane {p}") for p in range(1, 5)]
    legend_handles.append(plt.Line2D([0], [0], color="0.2", ls="--", label=f"Mean = {mean_val:.1f} min"))
    ax.legend(handles=legend_handles, loc="upper right", ncol=2)
    return save_figure(fig, "07_total_contact_time_per_satellite")


def plot_walker_heatmap(sat_stats: pd.DataFrame) -> list[Path]:
    matrix = np.zeros((4, 6), dtype=float)
    for row in sat_stats.itertuples(index=False):
        matrix[int(row.plane) - 1, int(row.slot) - 1] = float(row.total_contact_min)
    fig, ax = plt.subplots(figsize=(8.6, 5.2), constrained_layout=True)
    image = ax.imshow(matrix, cmap="viridis", origin="upper", aspect="equal")
    ax.set_xticks(range(6))
    ax.set_xticklabels([str(i) for i in range(1, 7)])
    ax.set_yticks(range(4))
    ax.set_yticklabels([str(i) for i in range(1, 5)])
    ax.set_xlabel("Slot in orbital plane")
    ax.set_ylabel("Orbital plane")
    ax.set_title("Ground Contact Distribution Across Walker Geometry")
    ax.grid(False)
    for plane in range(4):
        for slot in range(6):
            val = matrix[plane, slot]
            ax.text(
                slot,
                plane,
                f"{val:.1f}",
                ha="center",
                va="center",
                color="white" if val > matrix.mean() else "black",
                fontsize=9,
            )
    cbar = fig.colorbar(image, ax=ax, pad=0.02, fraction=0.046)
    cbar.set_label("Total contact time [min]")
    return save_figure(fig, "08_walker_contact_time_heatmap")


def plot_pass_count(sat_stats: pd.DataFrame) -> list[Path]:
    fig, ax = plt.subplots(figsize=(12.2, 5.6), constrained_layout=True)
    x = np.arange(len(sat_stats))
    colors = _satellite_colors(sat_stats["plane"])
    ax.bar(x, sat_stats["n_passes"], color=colors, width=0.78, edgecolor="none")
    ax.set_xticks(x)
    ax.set_xticklabels(sat_stats["satellite"].astype(str), rotation=60, ha="right")
    ax.set_ylabel("Number of access events")
    ax.set_xlabel("Satellite")
    ax.set_title("Number of Goldstone Access Events per Satellite")
    legend_handles = [Patch(facecolor=PLANE_COLORS[p], label=f"Plane {p}") for p in range(1, 5)]
    ax.legend(handles=legend_handles, loc="upper right", ncol=4)
    ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(integer=True))
    ax.set_axisbelow(True)
    return save_figure(fig, "09_pass_count_per_satellite")


def plot_pass_duration_histogram(strands: pd.DataFrame) -> list[Path]:
    durations = strands["duration_min"].to_numpy()
    n = len(durations)
    n_bins = int(np.clip(round(np.sqrt(n)), 10, 20))
    mean_val = float(np.mean(durations))
    median_val = float(np.median(durations))
    fig, ax = plt.subplots(figsize=(8.8, 5.6), constrained_layout=True)
    ax.hist(durations, bins=n_bins, color="#0072B2", edgecolor="white", linewidth=0.6)
    ax.axvline(mean_val, color="#D55E00", lw=1.4, ls="--", label=f"Mean = {mean_val:.2f} min")
    ax.axvline(median_val, color="#009E73", lw=1.4, ls="-.", label=f"Median = {median_val:.2f} min")
    ax.set_xlabel("Pass duration [min]")
    ax.set_ylabel("Number of passes")
    ax.set_title("Distribution of Individual Satellite Pass Durations")
    ax.legend(loc="best")
    return save_figure(fig, "10_pass_duration_histogram")


def plot_revisit_vs_longitude(fom: pd.DataFrame) -> list[Path]:
    rows = []
    for lon, grp in fom.groupby("longitude_plot_deg", sort=True):
        w = grp["area_weight"].to_numpy()
        r = grp["fom_value_min"].to_numpy()
        rows.append((float(lon), float(np.sum(r * w) / np.sum(w))))
    stats = pd.DataFrame(rows, columns=["longitude_deg", "weighted_mean_min"]).sort_values("longitude_deg")
    fig, ax = plt.subplots(figsize=(10.5, 5.4), constrained_layout=True)
    ax.plot(stats["longitude_deg"], stats["weighted_mean_min"], color="#0072B2", lw=1.8)
    ax.set_xlim(-180.0, 180.0)
    ax.set_xlabel("Longitude [deg]")
    ax.set_ylabel("Area-weighted mean revisit time [min]")
    ax.set_title("Longitude Dependence of Revisit Performance")
    ax.set_xticks(np.arange(-180, 181, 60))
    return save_figure(fig, "11_revisit_vs_longitude")


# ---------------------------------------------------------------------------
# Summary statistics
# ---------------------------------------------------------------------------

def compute_summary_statistics(
    fom: pd.DataFrame,
    chain: pd.DataFrame,
    strands: pd.DataFrame,
    sat_stats: pd.DataFrame,
    chain_metrics: dict,
    cdf_metrics: dict,
    gap_stats: dict,
    validation: dict,
) -> dict:
    values = fom["fom_value_min"].to_numpy()
    weights = fom["area_weight"].to_numpy()
    weighted_mean = float(np.sum(values * weights) / np.sum(weights))
    def area_fraction_le(threshold_min: float) -> float:
        return float(np.sum(weights[values <= threshold_min]) / np.sum(weights))

    durations = chain_metrics["durations_sec"]
    plane_contact = sat_stats.groupby("plane")["total_contact_min"].sum().to_dict()
    plane_passes = sat_stats.groupby("plane")["n_passes"].sum().to_dict()
    mean_contact = float(sat_stats["total_contact_min"].mean())
    std_contact = float(sat_stats["total_contact_min"].std(ddof=1))
    cv = std_contact / mean_contact if mean_contact else float("nan")
    imax = sat_stats["total_contact_min"].idxmax()
    imin = sat_stats["total_contact_min"].idxmin()

    summary = {
        "scenario": {
            "start_utc": str(SCENARIO_START),
            "end_utc": str(SCENARIO_END),
            "duration_hr": SCENARIO_DURATION_HR,
        },
        "coverage_fom": {
            "n_grid_points": int(len(fom)),
            "latitude_min_deg": float(fom["latitude_deg"].min()),
            "latitude_max_deg": float(fom["latitude_deg"].max()),
            "revisit_min_min": float(np.min(values)),
            "revisit_max_min": float(np.max(values)),
            "revisit_median_unweighted_min": float(np.median(values)),
            "revisit_area_weighted_mean_min": weighted_mean,
            "revisit_area_weighted_p50_min": cdf_metrics["area_weighted_p50"],
            "revisit_area_weighted_p80_min": cdf_metrics["area_weighted_p80"],
            "revisit_area_weighted_p90_min": cdf_metrics["area_weighted_p90"],
            "revisit_area_weighted_p95_min": cdf_metrics["area_weighted_p95"],
            "area_fraction_revisit_le_10min": area_fraction_le(10.0),
            "area_fraction_revisit_le_20min": area_fraction_le(20.0),
            "area_fraction_revisit_le_30min": area_fraction_le(30.0),
            "area_fraction_revisit_le_60min": area_fraction_le(60.0),
        },
        "complete_chain": {
            "n_contact_intervals_raw": int(len(chain)),
            "n_contact_intervals_merged": chain_metrics["n_intervals"],
            "union_contact_min": chain_metrics["union_min"],
            "union_contact_hr": chain_metrics["union_hr"],
            "availability_fraction": chain_metrics["availability_fraction"],
            "mean_interval_min": float(np.mean(durations) / 60.0) if len(durations) else None,
            "median_interval_min": float(np.median(durations) / 60.0) if len(durations) else None,
            "max_interval_min": float(np.max(durations) / 60.0) if len(durations) else None,
            "n_no_contact_gaps": gap_stats["n_gaps"],
            "mean_gap_min": gap_stats["mean_gap_min"],
            "median_gap_min": gap_stats["median_gap_min"],
            "max_gap_min": gap_stats["max_gap_min"],
            "p90_gap_min": gap_stats["p90_gap_min"],
        },
        "individual_satellites": [
            {
                "satellite": str(row.satellite),
                "plane": int(row.plane),
                "slot": int(row.slot),
                "n_passes": int(row.n_passes),
                "total_contact_min": float(row.total_contact_min),
                "mean_pass_min": float(row.mean_pass_min),
                "median_pass_min": float(row.median_pass_min),
                "max_pass_min": float(row.max_pass_min),
            }
            for row in sat_stats.itertuples(index=False)
        ],
        "constellation_balance": {
            "mean_total_contact_min": mean_contact,
            "std_total_contact_min": std_contact,
            "coefficient_of_variation": cv,
            "max_satellite": str(sat_stats.loc[imax, "satellite"]),
            "max_total_contact_min": float(sat_stats.loc[imax, "total_contact_min"]),
            "min_satellite": str(sat_stats.loc[imin, "satellite"]),
            "min_total_contact_min": float(sat_stats.loc[imin, "total_contact_min"]),
            "total_contact_min_by_plane": {str(k): float(v) for k, v in plane_contact.items()},
            "pass_count_by_plane": {str(k): int(v) for k, v in plane_passes.items()},
            "sum_individual_contact_min": float(sat_stats["total_contact_min"].sum()),
            "union_constellation_contact_min": chain_metrics["union_min"],
            "simultaneous_overlap_min": float(validation.get("simultaneous_overlap_sec", 0.0)) / 60.0,
        },
        "validation": {
            "ok": validation["ok"],
            "messages": validation["messages"],
            "union_comparison": {
                k: v
                for k, v in validation.get("union_comparison", {}).items()
                if k not in ("warnings",)
            },
        },
    }
    return summary


def save_summary(summary: dict, fom: pd.DataFrame, chain: pd.DataFrame, strands: pd.DataFrame, sat_stats: pd.DataFrame) -> list[Path]:
    written: list[Path] = []

    json_path = RESULTS_DIR / "summary_statistics.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    written.append(json_path)

    flat_rows = []

    def flatten(prefix: str, obj):
        if isinstance(obj, dict):
            for key, value in obj.items():
                flatten(f"{prefix}.{key}" if prefix else key, value)
        elif isinstance(obj, list):
            return
        else:
            flat_rows.append({"metric": prefix, "value": obj})

    flatten("", {k: v for k, v in summary.items() if k != "individual_satellites"})
    overview_path = RESULTS_DIR / "summary_statistics.csv"
    pd.DataFrame(flat_rows).to_csv(overview_path, index=False)
    written.append(overview_path)

    sat_path = RESULTS_DIR / "per_satellite_statistics.csv"
    sat_stats.to_csv(sat_path, index=False)
    written.append(sat_path)

    fom_path = RESULTS_DIR / "fom_grid_clean.csv"
    fom.to_csv(fom_path, index=False)
    written.append(fom_path)

    chain_path = RESULTS_DIR / "complete_chain_access_clean.csv"
    chain.to_csv(chain_path, index=False)
    written.append(chain_path)

    strand_path = RESULTS_DIR / "individual_strand_access_clean.csv"
    strands.to_csv(strand_path, index=False)
    written.append(strand_path)
    return written


def print_human_summary(summary: dict) -> None:
    fom = summary["coverage_fom"]
    chain = summary["complete_chain"]
    bal = summary["constellation_balance"]
    print("\n========== ENGINEERING SUMMARY ==========")
    print("Coverage / average revisit time (FOM):")
    print(f"  grid points                 : {fom['n_grid_points']}")
    print(f"  min / max                   : {fom['revisit_min_min']:.2f} / {fom['revisit_max_min']:.2f} min")
    print(f"  unweighted median           : {fom['revisit_median_unweighted_min']:.2f} min")
    print(f"  area-weighted mean          : {fom['revisit_area_weighted_mean_min']:.2f} min")
    print(f"  area-weighted P50/P80/P90/P95: "
          f"{fom['revisit_area_weighted_p50_min']:.2f} / {fom['revisit_area_weighted_p80_min']:.2f} / "
          f"{fom['revisit_area_weighted_p90_min']:.2f} / {fom['revisit_area_weighted_p95_min']:.2f} min")
    print(
        "  area fraction R <= 10/20/30/60 min: "
        f"{100 * fom['area_fraction_revisit_le_10min']:.1f}% / "
        f"{100 * fom['area_fraction_revisit_le_20min']:.1f}% / "
        f"{100 * fom['area_fraction_revisit_le_30min']:.1f}% / "
        f"{100 * fom['area_fraction_revisit_le_60min']:.1f}%"
    )
    print("Goldstone complete-chain access:")
    print(f"  merged contact intervals    : {chain['n_contact_intervals_merged']}")
    print(f"  union contact time          : {chain['union_contact_min']:.2f} min ({chain['union_contact_hr']:.3f} hr)")
    print(f"  24-hr availability          : {100 * chain['availability_fraction']:.2f}%")
    print(
        f"  interval mean/median/max    : {chain['mean_interval_min']:.2f} / "
        f"{chain['median_interval_min']:.2f} / {chain['max_interval_min']:.2f} min"
    )
    print(
        f"  no-contact gaps n/mean/med/max/P90: {chain['n_no_contact_gaps']} / "
        f"{chain['mean_gap_min']:.2f} / {chain['median_gap_min']:.2f} / "
        f"{chain['max_gap_min']:.2f} / {chain['p90_gap_min']:.2f} min"
    )
    print("Constellation balance (per-satellite Goldstone contact):")
    print(f"  mean +/- std (CV)           : {bal['mean_total_contact_min']:.2f} +/- {bal['std_total_contact_min']:.2f} min "
          f"(CV={bal['coefficient_of_variation']:.3f})")
    print(f"  max                         : {bal['max_satellite']} ({bal['max_total_contact_min']:.2f} min)")
    print(f"  min                         : {bal['min_satellite']} ({bal['min_total_contact_min']:.2f} min)")
    print(f"  contact by plane [min]      : {bal['total_contact_min_by_plane']}")
    print(f"  sum(individual) vs union    : {bal['sum_individual_contact_min']:.2f} vs "
          f"{bal['union_constellation_contact_min']:.2f} min "
          f"(simultaneous overlap {bal['simultaneous_overlap_min']:.2f} min)")
    print("==========================================")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    configure_matplotlib()
    plots_dir, results_dir = ensure_output_dirs()
    print(f"Repository root : {ROOT}")
    print(f"Data directory  : {DATA_DIR}")
    print(f"Plots directory : {plots_dir}")
    print(f"Results directory: {results_dir}")
    print(f"Scenario        : {SCENARIO_START} -> {SCENARIO_END} ({SCENARIO_DURATION_HR:.0f} hr)")

    fom = load_and_clean_fom(DATA_DIR / "FigureOfMerit1_Value_By_Grid_Point.csv")
    chain = load_complete_chain(DATA_DIR / "Chain1_Complete_Chain_Access.csv")
    strands = load_individual_strands(DATA_DIR / "Chain1_Individual_Strand_Access.csv")

    validation = validate_datasets(fom, chain, strands)
    sat_stats = aggregate_satellite_stats(strands)
    chain_metrics = chain_contact_metrics(chain)

    generated: list[Path] = []
    generated += plot_global_revisit_map(fom)
    generated += plot_revisit_vs_latitude(fom)
    cdf_paths, cdf_metrics = plot_revisit_cdf(fom)
    generated += cdf_paths
    generated += plot_complete_access_timeline(chain, chain_metrics)
    gap_paths, gap_stats = plot_gap_cdf(chain_metrics)
    generated += gap_paths
    generated += plot_satellite_access_timeline(strands)
    generated += plot_contact_time_per_satellite(sat_stats)
    generated += plot_walker_heatmap(sat_stats)
    generated += plot_pass_count(sat_stats)
    generated += plot_pass_duration_histogram(strands)
    generated += plot_revisit_vs_longitude(fom)

    summary = compute_summary_statistics(
        fom, chain, strands, sat_stats, chain_metrics, cdf_metrics, gap_stats, validation
    )
    result_files = save_summary(summary, fom, chain, strands, sat_stats)
    print_human_summary(summary)

    print("\nGenerated figures:")
    for path in generated:
        print(f"  {path.relative_to(ROOT)}")
    print("Generated results:")
    for path in result_files:
        print(f"  {path.relative_to(ROOT)}")
    print("\nDone.")


if __name__ == "__main__":
    main()
