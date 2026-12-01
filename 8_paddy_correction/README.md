# Paddy-field correction: results and comparison

**What this folder is:** a new, separate run that removes rice-paddy water from the July 2026 flood map, then redoes the "who is cut off" analysis. **No original project file was changed.** Everything here reads the originals and writes only inside `8_paddy_correction/`.

---

## The short answer

| | Before fix | After paddy fix | Change |
|---|---|---|---|
| New flood area, 3 districts (≥3 of 5 models) | 348.1 km² | **278.4 km²** | **−20%** |
| ↳ Jorhat | 185.2 km² | 138.1 km² | −25% |
| ↳ Sivasagar | 128.4 km² | 109.1 km² | −15% |
| ↳ Charaideo | 34.5 km² | 31.2 km² | −10% |
| **People cut off (main rule)** | **314,899** | **311,707** | **−1.0%** |
| People cut off, all 5 models agree | 167,805 | 156,784 | −6.6% |
| People cut off, any model | 507,722 | 512,278 | +0.9% |

1. **The paddy problem was real but partial.** About 1 in 5 km² of our "flood" was land that is normally water in late July (paddy or seasonal wetland). Jorhat had the most.
2. **The headline number barely moves** (315k → 312k). The fix reconnects 150 squares (about 15,000 people). But 454 squares that were counted as "flooded" become "dry", so 25,553 more people enter the count, and many of them are still cut off by flooded roads nearby.
3. **The ASDMA ranking is still reversed.** After the fix, Jorhat still has the most flood (138 km²), while ASDMA reports Jorhat with the least crop damage (≈9 km²) and Charaideo with the most (116 km²). Paddy explains part of the mismatch, not all of it. The rest is likely timing: 29 July is after the peak, and Charaideo's flash floods had drained by then.

![Flood before and after](figures/1_flood_before_vs_after_paddy_fix.png)
![Titabor close-up](figures/2_closeup_titabor_jorhat.png)
![District comparison](figures/3_district_comparison.png)

---

## What was done, step by step (plain language)

**The idea.** Rice fields are flooded on purpose at the same time every year (sali transplanting runs mid-July to mid-August around Jorhat). A real flood is unusual. So: if a place was water in late July in most past years, it's normal seasonal water, not this flood.

| Step | What | Script |
|---|---|---|
| 1 | Downloaded radar images of the **same satellite path** (orbit 4) for past years: 2022 (7 → 19 Jul), 2023 (14 → 26 Jul) and 2025 (15 → 27 Jul). There was no July image in 2024. Also downloaded 17 and 29 Jul 2026 again from the same source. | `01_fetch_past_radar.py` |
| 2a | **Lined up the pixels.** The free source (Microsoft Planetary Computer) was shifted from your Earth Engine images by up to 7 pixels (70 m), differently in different places. I measured the shift across the scene and warped every image onto your exact grid. | `shiftmap.py` |
| 2b | **Matched the brightness.** The free source processes radar slightly differently (≈1.3–1.6 dB darker). Each band was converted to look like your Earth Engine data, using the 2026 dates that exist in both. | `02_calibrate.py` |
| 3 | Ran **your 5 trained models**, unchanged, on every date, on the laptop GPU (RTX 4060), with exactly the step 6 settings (512 tiles, 0.35 threshold, same preprocessing). | `03_predict.py` |
| 4 | **Paddy mask:** a pixel is "normally water in late July" if ≥3 of 5 models say water on the late-July date in **at least 2 of the 3 past years**. Those pixels are removed from every model's 2026 flood map. | `04_paddy_mask.py` |
| 5 | **Redid the routing** with the team's own verified rerun code (copied, not edited). It first reproduces the original results exactly, then applies the corrected map. | `05_rerun_routing.py` |
| 6 | Figures | `06_figures.py` |

### Why "2 of 3 years" and not "every year" or "any year"
- **Any 1 year** would remove too much. 2023 had a real flood in Sivasagar and Jorhat in mid-July ([Telangana Today](https://telanganatoday.com/assam-floods-nearly-18000-affected-in-sivasagar), [ASDMA](https://asdma.assam.gov.in/sites/default/files/swf_utility_folder/departments/asdma_revenue_uneecopscloud_com_oid_70/this_comm/15-07-2023.pdf)), so one bad year would erase genuinely flood-prone places.
- **All 3 years** is too strict, because farmers don't flood the same field every single year.
- I also tested the stricter "became water in the same 12-day window" rule. It removed only 16.6 km², because fields are flooded on different dates each year. It's kept as a sensitivity row.

### Checks that the method is trustworthy
| Check | Result |
|---|---|
| Original routing reproduced before the fix? | Yes, exactly: all 10,481 normal routes, all road flags and all "mostly dry" squares match |
| Does the free-source copy of 2026 give the same map as your original? | Water on 29 July: **IoU 0.86**. New flood area 355 vs 348 km² (IoU 0.63; change maps amplify small differences). |
| Pixel alignment after warping | Correlation with your images rose from 0.61 to 0.76 (hills differ most; the plains match well) |
| Past-year coverage of the 3 districts | 100% for all three years |

---

## Full comparison tables

### Flood area by district (km²)
From `outputs/compare_flood_area_by_district.csv`:

| Version | District | All 5 | ≥3 of 5 | ≥1 of 5 |
|---|---|---|---|---|
| Original | 3 districts | 177.8 | 348.1 | 670.1 |
| **Paddy fix (main: ≥2 of 3 yrs)** | **3 districts** | **137.3** | **278.4** | **540.3** |
| Paddy fix (all 3 yrs) | 3 districts | 163.4 | 326.4 | 631.1 |
| Paddy fix (any 1 yr) | 3 districts | 86.9 | 182.7 | 370.2 |
| Strict (same 12-day window) | 3 districts | 168.4 | 331.7 | 640.6 |

ASDMA crop area submerged on 29 July: Jorhat 8.6, Sivasagar 66.6, Charaideo 116.0 km².

### People cut off (all three road rules)
From `outputs/compare_people_cutoff.csv`, all 3 districts:

| Road closed if flooded > | Measure | Before | After (same squares) | After (dry squares updated) |
|---|---|---|---|---|
| 10% | Majority road map | 436,700 | 426,006 | 440,546 |
| **20%** | **Majority road map (main)** | **314,899** | **299,608** | **311,707** |
| 20% | All 5 models | 167,805 | 151,514 | 156,784 |
| 20% | ≥3 of 5 models | 348,640 | 306,301 | 318,400 |
| 20% | Any model | 507,722 | 496,107 | 512,278 |
| 40% | Majority road map | 178,844 | 167,951 | 175,702 |

- **"Same squares"** keeps the original list of counted people and only changes the roads. It shows the pure effect of reopening roads: −4.9%.
- **"Dry squares updated"** also recounts which squares are mostly dry. Population counted goes from 1,367,333 to 1,392,886. This is the fair final number.

By district (20%, main rule): Charaideo 88,351 → 86,594 · Jorhat 122,656 → 123,204 · Sivasagar 103,892 → 101,909.

---

## Honest caveats
1. **Only 3 past years**, and 2022's dates are 10 days earlier in the season (no 31 July 2022 scene in the free archive).
2. **A different processing source** for past years. It was aligned and calibrated, and checked against 2026 (IoU 0.86 for water), but it's not identical to Earth Engine. For a final report, the cleanest version is to export the past-year images from Earth Engine with your existing step 5 notebook and rerun these scripts.
3. **Flood-prone places that flood most years** could also be removed. "2 of 3 years" limits this, but it can't fully separate "always floods" from "always paddy".
4. **Facility list:** one health sub-centre (*Salikihat SHC*) could not be confirmed from the original run. It affects at most 1,468 people's status (logged in `log_05_routing.txt`).
5. The **ASDMA mismatch is not solved**. The next most useful fix is timing, e.g. adding the 23 July 2026 orbit-143 image, closer to the peak.

---

## Files in this folder

| Path | What |
|---|---|
| `outputs/flood_bits_paddyfix.tif` | **Corrected** new-flood map, one bit per model (same format as the original `flood_bits.tif`) |
| `outputs/flood_count_paddyfix.tif` | Corrected number of models saying flood (0–5) |
| `outputs/paddy_years.tif` | Band 1: number of past years (0–3) that were water in late July. Band 2: years with new water mid → late July |
| `outputs/compare_flood_area_by_district.csv` | Flood area, before vs after, all rule variants |
| `outputs/compare_people_cutoff.csv` | People cut off, before vs after, all thresholds and districts |
| `outputs/unit_status_paddyfix.npz` | Per-square cut-off status after the fix (for maps) |
| `outputs/paddy_summary.json`, `calibration.json`, `shift_summary.json` | Checks and settings |
| `outputs/pred/` | The 5 models' water maps for every downloaded date |
| `outputs/shift_fields/` | Measured pixel offsets per date |
| `outputs/log_*.txt` | Logs of every step |
| `inputs_past_radar/` | Downloaded radar (8 dates, ≈420 MB each; source: Microsoft Planetary Computer, Sentinel-1 RTC) |
| `scripts/` | All code, numbered in run order |
| `figures/` | The three comparison figures above |

**To rerun:** run scripts `01` → `shiftmap` → `02` → `03` (needs a GPU with PyTorch CUDA) → `04` → `05` → `06`, from this folder.
