> **Note:** this is the file-by-file guide from our working folder. Files over 20 MB (the `4_input_data/` images, trained models, large rasters) are not stored in the repo itself; get them from the Release with `get_big_files.py` (see [BIG_FILES.md](BIG_FILES.md)). Folders `1_documents/` and `7_not_part_of_project/` are not published.

# CUTOFF project folder: start here

**Project:** *Cut Off: Finding Villages Stranded by Floods* (AI3001 Deep Learning, Plaksha University)
**Read first:** [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md) explains the whole project: what was done, how it works, why each choice was made, the results, the weak spots, and how to present it.

This folder holds every project file from the Google Drive folders ("DL FILES CLAUDE" and "cutoff_assam") and the team's GitHub repository. Files are ordered by pipeline step and duplicates have been removed.

---

## Folder map

| Folder | What's inside | Size |
|---|---|---|
| `1_documents/` | The 94-page design conversation (how the idea evolved from "GridGuard" to "Cut Off") | 2 MB |
| `2_code_github_repo/cutoff-flood/` | The project's code: an exact copy of `github.com/Matrixco123/cutoff-flood`, including git history | 26 MB |
| `3_notebooks_executed/` | The notebooks as they were **actually run**, with their outputs saved | 12 MB |
| `4_input_data/` | Satellite radar images and the terrain/permanent-water layer fed into the model | 871 MB |
| `5_outputs/` | Everything the pipeline produced: trained models, flood maps, road network and cut-off results | 1.0 GB |
| `6_validation/` | Hand/visual labels and road checks used to test the results in Assam | 1 MB |
| `7_not_part_of_project/` | One notebook that turned up in the Drive folder but belongs to a different assignment | <1 MB |

---

## 1_documents/

| File | What it is |
|---|---|
| `CUTOFF_design_conversation_with_Claude_94pages.pdf` | An export of the team's planning chat. It covers the first idea (GridGuard: floods vs power infrastructure), the alternatives considered (stubble burning, glacial lakes, landslides), the switch to "Cut Off", the choice of study area, the method design, and the review documents. Originally named `Cutoff entire claude.pdf`. |

## 2_code_github_repo/cutoff-flood/

This is the authoritative code. It is a mirror of GitHub, so it was left untouched. Edits here would make it differ from GitHub.

| Path | What it is |
|---|---|
| `README.md` | Project overview and how to run it |
| `NOTES.md` | **Decision log**: every check, result, problem and decision with dates. Best single source of truth. |
| `src/config.py` | All locked settings (dates, thresholds, bounding box, road buffer, etc.) |
| `src/preprocess.py` | The single radar preprocessing function (clip dB, scale to 0–1) |
| `src/metrics.py` | IoU / Dice / precision / recall counters and calibration (ECE) |
| `src/viewable.py` | Converts GeoTIFFs to PNG / Google Earth KMZ |
| `notebooks/01…09_*.ipynb` | Clean versions of all 9 pipeline notebooks (no outputs). `01_road_check`, `05_export_assam` and `09_make_viewable` exist **only** here. |
| `notebooks/archive/` | Older Colab/Kaggle variants |
| `docs/handbook/*.txt` | **Viva handbook**, 12 chapters (theory, method, results, likely questions with answers) |
| `data/asdma/` | Government (ASDMA) flood reports 25 Jul–3 Aug 2026, extracted to tables |
| `validation/` | Visual labels, 650-point review, road audit scripts |
| `labelling/answer_key/` | Answer keys for the blind labelling/road check (`DO_NOT_SHARE`) |
| `results/` | Small result tables and figures from every run |

> **Overlap:** about 15 MB of small tables and figures in `results/` also appear in `5_outputs/`. They were kept in both places because the repo must stay an exact copy of GitHub.

## 3_notebooks_executed/

These are the run copies from Drive, renamed so the step number is obvious. Open them to see real outputs. The clean templates are in the repo.

| File (new name) | Original Drive name | Pipeline step | Ran on |
|---|---|---|---|
| `step02_sentinel1_image_check.ipynb` | `Copy of 02_sentinel1_check.ipynb` | Find usable before/during radar images; June vs 17 July baseline | Colab + Earth Engine |
| `step03_pilot_unet_training.ipynb` | `Copy of 03_sen1floods11_first_train.ipynb` | First 10-epoch U-Net vs Otsu threshold | Colab T4 |
| `step04_train_5unet_ensemble_KAGGLE.ipynb` | `notebook25ef8d235c.ipynb` | Train 5 U-Nets × 50 epochs, evaluate, calibrate | Kaggle T4 |
| `step06_predict_flood_assam_KAGGLE.ipynb` | `notebookec737a90df.ipynb` | Run the 5 models over Assam, apply the flood rule | Kaggle |
| `step07_build_road_network.ipynb` | `07_build_network.ipynb` | OSM roads, health facilities, buildings, population | Colab |
| `step08_cutoff_population_routing.ipynb` | `08_cutoff_villages.ipynb` | 500 m population squares, block roads, route to facilities | Colab |

## 4_input_data/

Original filenames are kept because the notebooks load these files by name. All three are 10 m GeoTIFFs in UTM 46N (EPSG:32646), 14,040 × 10,148 pixels (140 × 101 km), and no-data = −32768.

| File | Contents |
|---|---|
| `s1_pre_20260717.tif` | Sentinel-1 radar **before** the flood (17 July 2026). Band 1 = VV, band 2 = VH, in dB × 100 (int16). |
| `s1_post_20260729.tif` | Sentinel-1 radar **during** the flood (29 July 2026), same orbit (track 4, descending). |
| `aux_jrc_hand.tif` | Band 1 = JRC permanent-water occurrence (%), band 2 = MERIT Hydro HAND (height above drainage, m × 10). |

## 5_outputs/

### `step4_trained_models/` (training on the Sen1Floods11 benchmark)
| File | What it is |
|---|---|
| `models/unet_seed0.pth … unet_seed4.pth` | The 5 trained U-Net (ResNet-34) weights, 98 MB each |
| `training_history_all_5_seeds.csv` | Per-epoch loss, LR, val IoU/Dice/precision/recall/ECE for all 5 seeds. **Merged** from 5 separate `history_seedN.csv` files; the `seed` column says which. |
| `benchmark_results_summary.csv` | Headline table: baseline vs single U-Net vs ensemble IoU and ECE |
| `benchmark_results_all.csv` | Every model × split × threshold row |
| `run_info.json` | Training settings (50 epochs, threshold 0.35, Otsu threshold) |
| `pretrained_encoder_source.json` | Which ImageNet ResNet-34 weights were downloaded |
| `figures/training_curves.png` | Loss and validation IoU per epoch for the 5 seeds |
| `figures/test_examples.png` | Test chips: radar, label, ensemble probability, uncertainty |
| `figures/reliability_test.png` | Calibration (reliability) diagram |

### `step6_flood_maps/` (the model applied to Assam)
| File | What it is |
|---|---|
| `flood_bits.tif` | **Main product.** New flood per model, stored as bits (bit k = model k says flood). |
| `flood_count.tif` | How many of the 5 models say flood (0–5) |
| `water29_bits.tif` | Water on 29 July per model *without* the "dry on 17 July" rule (still has JRC/HAND filter) |
| `prob_pre_mean.tif`, `prob_post_mean.tif` | Mean water probability of the 5 models (value ÷ 250 = probability; 255 = no data) |
| `prob_post_std.tif` | Spread between models on 29 July (value ÷ 500 = std) = **uncertainty map** |
| `flood_area_summary_whole_box.csv` | Flood km² per model and by agreement level (whole 140 × 101 km box) |
| `cleaning_removed_km2.json` | How much the JRC/HAND filters removed |
| `run_info.json` | Inference settings (512 tiles, stride 448, threshold 0.35, JRC ≤ 80 %, HAND ≤ 15 m) |
| `figures/overview.png`, `figures/closeup_sivasagar.png` | Full-area and 15 km Sivasagar maps |
| `viewable/png/`, `viewable/kmz_google_earth/` | Easy-to-open versions: PNGs and KMZs that drop straight into Google Earth |

### `step7_road_network/`
| File | What it is |
|---|---|
| `network.gpkg` | OSM road graph: 538,703 road stretches, 16,367 km, nodes, 20 m road strips |
| `facilities.gpkg` | 228 health facilities (hospital / clinic / centre / doctors …) |
| `districts.gpkg` | Charaideo, Jorhat, Sivasagar boundaries |
| `villages.gpkg` | First settlement attempt (building clusters). **Superseded** by 500 m squares in step 8 (see summary §8). |
| `network_summary_by_district.csv`, `run_info.json` | Counts per district and build settings |

### `step8_cutoff_results/` (the final answer)
| File | What it is |
|---|---|
| `units_cutoff.gpkg` | 17,899 population squares (500 m) with people, status per model, detour ratios. Open in QGIS. |
| `edges_flooded.csv` | For each road stretch: share of its strip flooded per model and number of models that block it |
| `people_cutoff_by_model_agreement_20pct.csv` | People cut off in 0 / 1–2 / 3–4 / 5 of 5 models, by district |
| `sensitivity_road_threshold_and_snap.csv` | How results change with the 10 / 20 / 40 % road rule and 500 / 1000 m snapping |
| `run_info.json` | Settings of the final run |
| `figures/cutoff_map.png` | The headline map |

## 6_validation/

| File | What it is |
|---|---|
| `visual_water_labels_26_tiles.gpkg` | 103 visual water/dry/unsure polygons on 26 review tiles (1 km each). Originally `cutoff_labels_visual.gpkg`; `cutoff_labels_ai_visual.gpkg` was a byte-identical copy and was removed. |
| `water_disagreement_top3_tiles.png` | The 3 tiles where the model and visual labels disagree most |
| `labelling_package/` | `tiles.gpkg` (the 26 review squares) + two blank annotator layers |
| `road_check_package/` | 12 places to check road-map completeness + blank check sheet (the filled sheet is in the repo `results/road_check_run1/`) |
| `road_sensitivity_audit/` | Where disputed water pixels fall on roads; README explains the audit |

## 7_not_part_of_project/

| File | Why it's here |
|---|---|
| `pet_images_classifier_notebook55cf63a7be.ipynb` | A pet-image classification/segmentation notebook (Oxford Pets style). It was in the Drive folder but has nothing to do with CUTOFF, so it was set apart. Delete it if you don't need it. |

---

## What was removed as duplicate (all verified byte-for-byte with MD5)

| Removed | Kept copy |
|---|---|
| `results.zip` (195 MB) | Same files in `results/` → now in `5_outputs/step6_flood_maps/` |
| `cutoff_assam/network.gpkg`, `districts.gpkg`, `facilities.gpkg` (295 MB) | `5_outputs/step7_road_network/` |
| `cutoff_assam/flood_bits.tif`, `flood_count.tif` and a 2nd copy inside results.zip | `5_outputs/step6_flood_maps/` |
| `cutoff_assam/s1_pre…`, `s1_post…`, `aux_jrc_hand.tif` (same name/size/date; not downloaded twice) | `4_input_data/` |
| `cutoff_labels_ai_visual.gpkg` | `6_validation/visual_water_labels_26_tiles.gpkg` |
| `Copy of 02_sentinel1_check (1).ipynb` | Older subset of the kept step02 notebook (missing the June-vs-July baseline cells) |
| `results/__results___files/*.png` | Lower-resolution re-renders of the figures in `5_outputs/*/figures/` |
| `__MACOSX/` folders, the 3 `.zip` packages | Junk metadata / unzipped into `6_validation/` and `step6_flood_maps/viewable/` |

**Storage saved without losing data:** the 3 input rasters were re-saved with stronger lossless compression (DEFLATE + predictor). 1.74 GB became 0.87 GB, and every pixel was checked to be identical. Total size went from about 3.4 GB downloaded to 1.9 GB.

## Not included (and why)

- **"Vizuara" Drive link** (q1_Transformer, q2_Harness, q4_Roofline, q5_Agents): videos and a "PRONYM" pitch deck from a separate assignment, not this project.
- **SharePoint "Project Reviews 2026 / Group 05"**: needs a Plaksha login, so it wasn't accessible. Download any reviewer feedback from there yourself.

## Software to open the files

- **`.ipynb`**: Jupyter, VS Code, or upload to Google Colab
- **`.tif` / `.gpkg`**: [QGIS](https://qgis.org) (free). Drag the file in.
- **`.kmz`**: Google Earth
- **`.pth`**: PyTorch + `segmentation_models_pytorch` (`smp.Unet("resnet34", encoder_weights=None, in_channels=2, classes=1)`)
