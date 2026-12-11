# Phase 4.4 — Fuel Discrepancy Investigation

**Project:** KPNB Maritime Optimization — LNC 2027  
**Phase:** 4.4  
**Audit Status:** Completed — Unresolved Benchmark Discrepancy  
**Implementation Status:** No production code changes required

---

## 1. Audit Objective

This investigation aims to identify the source of the discrepancy between the calculated annual fuel consumption and the official baseline benchmark reported in the LNC 2027 study case.

The investigation focuses on:

1. Raw vessel fuel-rate data.
2. Processed vessel specification data.
3. Baseline route configuration.
4. Fuel calculation implementation.
5. Reproducibility of annual fuel consumption.

The investigation is conducted without modifying source data, processed data, operational parameters, or production calculation logic.

## 2. Source Data Verification

### 2.1 Raw Vessel Specification

The raw workbook `data/raw/vessel_data.xlsx` was inspected, particularly the `Vessel_Specification` sheet.

The workbook contains nine vessel-class and speed combinations:

| Vessel Type | Speed (kn) | Sea Fuel (ton/day) | Berth Fuel (ton/day) |
|---|---:|---:|---:|
| S | 9 | 2.28 | 1.20 |
| S | 10 | 3.00 | 1.20 |
| S | 11 | 3.84 | 1.20 |
| M | 10.5 | 4.24 | 2.20 |
| M | 12 | 6.00 | 2.20 |
| M | 13 | 7.39 | 2.20 |
| L | 11 | 7.53 | 3.50 |
| L | 12.5 | 10.50 | 3.50 |
| L | 14 | 14.10 | 3.50 |

All nine combinations match the corresponding records in `data/processed/vessel_specification_clean.csv`.

**Result:** PASS — 9/9 vessel-speed combinations match the raw source.

### 2.2 Processed Data Loader

The `src/data/processed_loader.py` implementation was inspected.

The `_load_vessels()` function reads the following fields directly:

- `sea_fuel_ton_per_day`
- `berth_fuel_ton_per_day`

No additional scaling, unit conversion, or fuel-rate transformation was identified in the loader.

**Result:** PASS — No unintended fuel-rate transformation identified.

## 3. Baseline Route Verification

The baseline configuration was retrieved using `load_processed_snapshot()`.

| Parameter | R1 | R7 |
|---|---:|---:|
| Vessel Type | L | M |
| Capacity | 500 TEU | 250 TEU |
| Speed | 14 kn | 12 kn |
| Frequency | 1 RT/week | 1 RT/week |
| Round Trip Days | 26 | 23 |
| Vessels Required | 4 | 4 |
| One-Way Transit Days | 14.2 | 12.4 |

The selected fuel rates are:

- R1: L-class at 14 knots — 14.10 tons/day at sea and 3.50 tons/day at berth.
- R7: M-class at 12 knots — 6.00 tons/day at sea and 2.20 tons/day at berth.

Both combinations are explicitly available in the source vessel specification.

**Result:** PASS — Baseline vessel class, speed, and frequency are consistent with the processed configuration.

## 4. Fuel Calculation Method

The implementation in `src/calculations/fuel_calculator.py` uses:

\[
F_{RT} =
\left(\frac{H_s}{24}\times R_s\right)
+
\left(\frac{H_b}{24}\times R_b\right)
\]

Where:

- \(F_{RT}\) = fuel consumption per round trip (tons).
- \(H_s\) = sailing hours.
- \(H_b\) = handling or berth hours.
- \(R_s\) = sea fuel rate (tons/day).
- \(R_b\) = berth fuel rate (tons/day).

Annual fuel consumption is calculated as:

\[
F_{annual} =
F_{RT}\times f\times W
\]

Where:

- \(f\) = round trips per week.
- \(W\) = operating weeks per year (52).

The implementation uses exact vessel-class and speed matching. No interpolation, extrapolation, or additional speed-fuel exponent is applied to the supplied fuel-rate table.

## 5. Independent Baseline Recalculation

The previously verified calculation results are:

| Component | R1 | R7 |
|---|---:|---:|
| Sea Fuel (tons/RT) | 203.035714 | 82.708333 |
| Berth Fuel (tons/RT) | 41.580357 | 20.166667 |
| Total Fuel (tons/RT) | 244.616071 | 102.875000 |
| Frequency (RT/week) | 1 | 1 |
| Annual Fuel (tons/year) | 12,720.035714 | 5,349.500000 |

Total annual fuel:

\[
F_{annual} =
(244.616071 + 102.875)\times52
\]

\[
F_{annual} = 18,069.535714\text{ tons/year}
\]

## 6. Benchmark Comparison

The official baseline benchmark in `financial_data.xlsx`, sheet `Baseline_KPI`, reports:

- Annual fuel consumption: 18,068 tons.
- Annual CO2 emissions: 56,264 tons.

The calculated annual fuel consumption is 18,069.535714 tons.

\[
\Delta F = 18,069.535714 - 18,068
\]

\[
\Delta F = 1.535714\text{ tons/year}
\]

The calculated result is approximately 0.0085% higher than the reported benchmark.

The benchmark CO2 value is consistent with the benchmark fuel figure when using the stated emission factor:

\[
18,068\times3.114 = 56,263.752
\]

This rounds to 56,264 tons of CO2.

However, the available source material does not provide sufficient unrounded calculation details to reproduce the exact annual fuel benchmark independently.

## 7. Investigation Findings

| Investigation Area | Result |
|---|---|
| Raw vessel fuel-rate data | PASS |
| Processed vessel fuel-rate data | PASS |
| Raw-to-processed consistency | PASS |
| Baseline vessel and speed selection | PASS |
| Baseline route frequency | PASS |
| Fuel calculation implementation review | No implementation error identified |
| Exact benchmark reproduction | UNRESOLVED |

No evidence was found indicating that the discrepancy originates from an incorrect fuel-rate value, unintended data transformation, or incorrect baseline vessel-speed selection.

The remaining discrepancy may relate to unavailable source precision, benchmark calculation details, or an undocumented methodological assumption. Its precise cause cannot be established from the available evidence.

## 8. Final Audit Decision

**Final Status: UNRESOLVED — NO IMPLEMENTATION ERROR IDENTIFIED**

The current fuel calculation implementation is retained.

No changes are authorized to:

- Raw vessel data.
- Processed vessel fuel-rate data.
- Baseline route configuration.
- Fuel calculation formulas.
- Fuel-rate parameters.
- Operating-week assumptions.

The 1.535714-ton annual discrepancy must remain transparently documented rather than being eliminated through unsupported parameter adjustments.

## 9. Recommended Follow-up

1. Retain the current fuel calculation implementation.
2. Preserve the baseline discrepancy as an explicit audit finding.
3. Continue subsequent KPI and optimization work using the verified calculation outputs.
4. Reopen the investigation only if additional source evidence becomes available.

---

**Audit conclusion:** The implemented fuel calculation is reproducible from the currently verified source data and baseline configuration. Exact agreement with the official benchmark remains unresolved.