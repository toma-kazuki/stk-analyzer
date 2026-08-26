# stk-analyzer

Python analysis of AGI STK 12 exports for a Walker 24/4/1 Earth-observation constellation and Goldstone (DSS 26) ground-station access.

Run `analyze_stk_results.py` from the repository root to regenerate every figure and summary table.

## Repository layout

| Path | Contents |
| --- | --- |
| `data/` | Original STK CSV exports (not modified by the script) |
| `analyze_stk_results.py` | End-to-end analysis and plotting workflow |
| `plots/` | 11 engineering figures (PNG at 300 dpi and PDF) |
| `results/` | Summary statistics and cleaned working CSVs |
| `requirements.txt` | Python dependencies |

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe analyze_stk_results.py
```

On macOS or Linux:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python analyze_stk_results.py
```

Outputs go to `plots/` and `results/`. Original files in `data/` are never modified.

## Input data

Three STK 12 CSV exports in `data/`:

| File | Role |
| --- | --- |
| `FigureOfMerit1_Value_By_Grid_Point.csv` | Average revisit time at each coverage-grid point |
| `Chain1_Complete_Chain_Access.csv` | Constellation-level Goldstone access (at least one satellite) |
| `Chain1_Individual_Strand_Access.csv` | Per-satellite Goldstone access strands |

Scenario: 25 Aug 2026 17:00:00 UTC to 26 Aug 2026 17:00:00 UTC (24 h). Coverage grid: 6 deg resolution, latitudes approximately −70° to +70°. Figure of Merit: Average Revisit Time (end gaps included). Ground station: DSS 26 Goldstone, +10° minimum elevation.

## Analysis performed

`analyze_stk_results.py` loads the three CSVs, normalizes STK headers, converts FOM values from seconds to minutes, wraps longitudes to [−180, 180), and derives satellite / plane / slot from strand names.

It then:

- area-weights spatial statistics by `cos(latitude)` (the lat/lon grid is not equal-area)
- merges overlapping access intervals before computing constellation availability and gaps
- validates duration consistency, scenario bounds, and that the union of individual strands matches complete-chain access
- produces 11 engineering figures (PNG at 300 dpi and PDF) plus summary tables

## Generated figures

| File | Content |
| --- | --- |
| `plots/01_global_revisit_time_map.png` | Geographic map of average revisit time |
| `plots/02_revisit_vs_latitude.png` | Median / IQR / mean revisit vs latitude |
| `plots/03_revisit_time_area_weighted_cdf.png` | Area-weighted CDF of revisit time |
| `plots/04_goldstone_constellation_access_timeline.png` | 24 h Goldstone ↔ constellation contacts |
| `plots/05_no_contact_gap_cdf.png` | ECDF of no-contact gaps |
| `plots/06_per_satellite_access_timeline.png` | 24-row Gantt of per-satellite access |
| `plots/07_total_contact_time_per_satellite.png` | Total Goldstone contact time by satellite |
| `plots/08_walker_contact_time_heatmap.png` | 4×6 plane/slot contact-time heatmap |
| `plots/09_pass_count_per_satellite.png` | Number of Goldstone passes per satellite |
| `plots/10_pass_duration_histogram.png` | Histogram of individual pass durations |
| `plots/11_revisit_vs_longitude.png` | Area-weighted mean revisit vs longitude |

Matching PDF files are written next to each PNG. Summary products:

- `results/summary_statistics.json` — nested engineering summary
- `results/summary_statistics.csv` — flattened metrics
- `results/per_satellite_statistics.csv` — 24-satellite table
- `results/fom_grid_clean.csv`, `complete_chain_access_clean.csv`, `individual_strand_access_clean.csv` — cleaned working copies

## Important observations

**Earth observation (revisit).** Polar latitudes are served much better than the equator, as expected for a ~98° SSO Walker constellation. Average revisit time ranges from **56.6 min** (high latitude) to **179.1 min** (low latitude). The unweighted median is **130.0 min**; the area-weighted mean is **131.2 min**. About **1.7%** of the cosine-weighted coverage area meets a 60 min revisit requirement; none of the grid meets 10/20/30 min. Area-weighted P50 is **143.0 min**. P80–P95 cluster near **159.1 min** because a large block of low-latitude grid cells share nearly the same STK revisit value (a discrete number of revisits in a 24 h window).

**Goldstone constellation access.** There are **59** complete-chain contact intervals totaling **472.1 min (7.87 h)**, or **32.8%** of the 24 h scenario. Contacts arrive in four clusters separated by long outages, consistent with Goldstone’s mid-latitude SSO visibility windows. Mean / median / max interval durations are **8.00 / 7.32 / 13.69 min**.

**No-contact gaps.** After merging contiguous contacts there are **60** positive gaps (including scenario-edge gaps). The median gap is only **5.0 min** (short intra-pass dropouts), but the mean is **16.1 min** and the maximum is **167.8 min** because a few multi-hour windows dominate the tail. P90 is **12.5 min**.

**Per-satellite contribution.** All 24 Walker members appear in the strand file. Mean total Goldstone contact time is **22.03 ± 2.61 min** (CV = **0.118**), so contribution is fairly even. Maximum: **Satellite116 (26.10 min)**; minimum: **Satellite124 (16.68 min)**, with Satellite113 nearly tied. Plane totals are nearly identical (~131–133 min each). Individual-strand durations sum to **528.7 min**, which exceeds the constellation union of **472.1 min** by **56.6 min** of simultaneous multi-satellite visibility. That difference is expected and is not a double-counting error in availability.

**Longitude diagnostic.** Figure 11 is computed exactly as specified (cosine-weighted mean at each unique longitude). The STK 6 deg grid is **not** a complete lat×lon product: longitude sampling is coarser at high latitude. Apparent sawtooth variation with longitude is largely that sampling artifact, not a strong constellation asymmetry. Latitude dependence (Figure 2) is the physically dominant spatial pattern.

## Parsing assumptions

- FOM header is `"Latitude (deg)","Longitude (deg)","FOM Value (sec)"` after a metadata preamble. Units are seconds and are converted to minutes.
- STK blank rows are preserved when locating the header (`skip_blank_lines=False`); pandas’ default blank-line skipping would otherwise misalign the header.
- Longitudes in the FOM file use the 0–360° STK convention and are wrapped to [−180, 180) for maps.
- STK timestamps such as `25 Aug 2026 18:06:14.441` are parsed with a locale-independent month table and treated as UTC.
- Walker IDs follow the scenario table `Satellite1{plane}{slot}` (for example Satellite121 = plane 2, slot 1).
- Access duration is taken from the STK `Duration (sec)` column; `stop − start` is used only as a consistency check (maximum residual 0.001 s).
- Overlapping or touching intervals are merged with a 0.01 s tolerance before availability and gap calculations.
- The coverage grid is irregular in longitude, so Figure 1 draws latitude-dependent rectangular cells rather than interpolating a regular heatmap.

## Data consistency

All explicit validation checks passed:

1. FOM latitudes span **−67.083° to +67.083°**, inside the stated −70° to +70° coverage band (cell centers on a 6 deg grid).
2. All **24** expected Walker satellites are present in the individual-strand data.
3. Reported durations match `stop − start` within **0.001 s**.
4. Every strand interval lies inside the 24 h scenario.
5. Union of individual strands equals complete-chain access exactly: **59** merged intervals, **28328.749 s**, **0.000 s** boundary mismatch.
6. Sum of per-satellite contact times exceeds union availability, as expected when more than one satellite is in view.

No CSV parsing discrepancies required dropping or inventing records.
