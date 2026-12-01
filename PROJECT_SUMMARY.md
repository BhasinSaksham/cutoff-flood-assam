# CUTOFF: In-depth project summary

**Cut Off: Finding Villages Stranded by Floods** (AI3001 Deep Learning, Plaksha University, 2026)

> This document explains *what* was built, *how* each step works, *why* each decision was made, what the numbers mean, and where the weak spots are. Every number below is taken from the saved outputs and notebooks in this folder; each section says which file. For the folder layout see [README.md](README.md).

---

## Contents

0. [The one-minute version](#0-the-one-minute-version)
1. [The problem and the research question](#1-the-problem-and-the-research-question)
2. [How the project got here (history)](#2-how-the-project-got-here)
3. [Study area, event and data](#3-study-area-event-and-data)
4. [The pipeline at a glance](#4-the-pipeline-at-a-glance)
5. [Step 1–2: Feasibility checks (roads, satellite images)](#5-steps-12-feasibility-checks)
6. [Step 3–4: The deep learning model](#6-steps-34-the-deep-learning-model)
7. [Step 5–6: Mapping the Assam flood](#7-steps-56-mapping-the-assam-flood)
8. [Step 7: Roads, health facilities and people](#8-step-7-roads-health-facilities-and-people)
9. [Step 8: Who is cut off? (routing)](#9-step-8-who-is-cut-off)
10. [Validation: how far can we trust it?](#10-validation)
11. [Limitations, stated honestly](#11-limitations)
12. [How to proceed for the presentation](#12-how-to-proceed-for-the-presentation)
13. [Numbers cheat-sheet](#13-numbers-cheat-sheet)

---

## 0. The one-minute version

During a flood, a village can stay **completely dry** but still be **an island**, because every road out of it is underwater. A normal flood map shows where the water is. It does not show who has lost access to a hospital.

The pipeline has four parts:

1. **Deep learning.** Train **5 U-Net models** (ResNet-34 encoder, different random seeds) on *Sen1Floods11*, a public set of Sentinel-1 radar images where experts marked water pixels. Test IoU is **0.697**, against **0.334** for a classic threshold method.
2. **Flood map.** Run all 5 models on radar images of Upper Assam from **17 July** (before) and **29 July 2026** (during). A pixel counts as *new flood* if it is water on 29 July, dry on 17 July, not permanent water (JRC) and not high ground (HAND). The result is **5 flood maps**, one per model.
3. **Road network.** Lay the OpenStreetMap road network over each flood map. A road stretch is blocked if more than **20 %** of its 20 m strip is flooded.
4. **Routing.** Group **2.2 million people** (WorldPop) into **500 m squares**. For each square, check whether any road route to one of **205 health facilities** survives (multi-source Dijkstra).

**Headline result:** about **315,000 people** in mostly-dry areas were cut off by road from every mapped health facility on 29 July 2026 (majority-vote road map). All 5 models agree on **167,805** people. At least one model says so for **507,722**, and **339,917** people are *uncertain* (1–4 of 5 models). The uncertainty band is wider than the confident core. That is the point of using an ensemble: it shows *how sure* we are about each village, not just a yes/no.

---

## 1. The problem and the research question

**Why it matters.** In Assam floods, rescuers (NDRF boats, medical teams) need to know *which communities cannot reach care*. That information usually arrives late, through scattered field reports. Radar satellites (Sentinel-1) see through monsoon clouds, but a flood map alone doesn't answer "who is stranded?". A small amount of water at the right place, such as a culvert or a junction, can split the road network. The same amount of water elsewhere may not matter at all.

**Why uncertainty matters.** Turning a flood map into "cut off / not cut off" is very sensitive to errors. One wrongly classified pixel on a key road can open or close a route and flip whole villages. A single "deterministic" flood map hides this. Running *several* models and routing each map separately gives a confidence for every village: "cut off in 5 of 5 maps" versus "1 of 5".

**Research question** (from the repo README):
> *Can a deep learning flood model, trained on public data and aware of its own uncertainty, reliably identify villages that have lost road access to medical care during a flood?*

**Sub-questions** (how the work is organised):
1. How well does a U-Net beat a simple threshold on labelled data, and is it calibrated?
2. Does it transfer to Assam without any local training labels?
3. How many people lose road access to care?
4. How much does that answer depend on model disagreement and on our rules (road threshold, snapping, facility types)?

---

## 2. How the project got here

The history is recorded in [`1_documents/CUTOFF_design_conversation_with_Claude_94pages.pdf`](1_documents/CUTOFF_design_conversation_with_Claude_94pages.pdf) and the decision log [`NOTES.md`](2_code_github_repo/cutoff-flood/NOTES.md).

| Stage | What happened | Why |
|---|---|---|
| **Idea 1: GridGuard** | Flood segmentation + OpenStreetMap substations and power lines to find *exposed electricity assets*. First planned for Punjab (Kapurthala, Sept 2025 flood), later moved to Assam. | Strong data (Sen1Floods11, Sentinel-1), but "exposure" doesn't equal "outage". Proving the link to real power failures needs outage data the team didn't have. |
| Alternatives considered | Stubble-burning burned-area mapping (Punjab), glacial-lake early warning (Sikkim), landslide mapping, YOLO road damage | Rejected: already done by the team, labels needed, or low novelty |
| **Idea 3 → CUTOFF** | "Cut-off villages during floods" | Reuses all the Assam flood work but changes the outcome from power lines to **people's access to health care**, which a road graph can test directly with a clear yes/no outcome |
| Study area | **Upper Assam: Sivasagar, Charaideo, Jorhat**, July 2026 flood. Backups: Barpeta, then Bihar | Recent, well-documented event (7.21 lakh affected, 47 deaths by 23 July); floods almost yearly; ASDMA daily reports available for checking |
| Week 1 | Three go/no-go checks: roads, satellite images, a first training run | All passed (road visual check partly pending). Area locked 27 Oct 2026. |
| Weeks 2–3 | Ensemble trained on Kaggle (29 Oct) | |
| Week 4 | Assam export (9 Nov), road network (12 Nov), flood maps and cut-off analysis (13 Nov) | |
| Later | Visual labels, 650-point review, road-sensitivity audit, handbook (29 Nov) | |

**Team** (from git history and notes): Adityapratap Singh Parmar (setup, checks, training, ensemble), Tanush (road network, road check, ASDMA extraction), and others among the 5-person team. The planned roles were Data, Model, Research/baseline, GIS, and Product/dashboard. Course instructor: Prof. Sobti. Project reviews are run by Prof. Vijay Shete (SharePoint "Group 05").

---

## 3. Study area, event and data

**Area.** A 140 × 101 km box over Upper Assam (UTM zone 46N, EPSG:32646). The analysis is reported for the three south-bank districts: Charaideo, Jorhat and Sivasagar, with about 2.2 million people. The box also covers north-bank areas and Majuli; those are included in "whole-box" numbers, so always say which scope a number uses.

**Event.** Heavy rain began on 19 July 2026. ASDMA reports show the peak around 25–26 July (588 villages affected on 25 July). By the 29 July satellite pass it had begun to recede (441 villages).

| Purpose | Dataset | Notes |
|---|---|---|
| Training labels | **Sen1Floods11**: 446 hand-labelled 512 × 512 Sentinel-1 chips from 11 flood events worldwide | Splits: 252 train / 89 valid / 90 test / 15 **Bolivia** (held-out country) |
| Flood images | **Sentinel-1 GRD** (Earth Engine `COPERNICUS/S1_GRD`), VV + VH | 17 Jul & 29 Jul 2026, orbit 4, descending, 99 % coverage. Only Sentinel-1D after 1A failed on 29 Jun 2026. |
| Permanent water | **JRC Global Surface Water** occurrence | Removes water that is there most of the time |
| Terrain | **MERIT Hydro HAND** (height above nearest drainage) | Removes "water" on high ground (likely radar shadow) |
| Roads, facilities | **OpenStreetMap** (Geofabrik NE India extract, 12 Nov 2026) | |
| Buildings | Google **Open Buildings v3** | First settlement attempt only |
| Population | **WorldPop 2020** constrained, 100 m | |
| Event context | **ASDMA** daily flood reports, 25 Jul – 3 Aug | Stored in `2_code_github_repo/cutoff-flood/data/asdma/` |

**Important design choice:** the neural network only ever sees **two radar channels (VV, VH) of one date**. JRC, HAND, the before/after comparison, roads and population all come in *after* the network, as transparent rules. So changing a road threshold never requires retraining.

---

## 4. The pipeline at a glance

```
 Sen1Floods11 (labelled chips)                   Sentinel-1  17 Jul  +  29 Jul 2026
            │                                              │      + JRC + HAND
            ▼                                              ▼
 [Step 3-4] Train 5 U-Nets ──── 5 trained models ───► [Step 6] Predict water on both dates
   (BCE + Dice, 50 epochs)       (unet_seed0-4.pth)          per model, apply flood rule
            │                                              │
   benchmark IoU, calibration                  5 new-flood maps (flood_bits.tif)
                                                           │
 OpenStreetMap roads + facilities ─► [Step 7] road graph ──┤
 WorldPop population ─────────────────────────────────────►│
                                                           ▼
                                       [Step 8] for each of the 5 maps:
                                       block flooded roads → Dijkstra from facilities
                                       → which 500 m squares lost every route?
                                                           │
                                                           ▼
                                cut-off people + confidence (0–5 of 5 models)
```

| Step | Notebook | Output folder |
|---|---|---|
| 1 Road check | repo `notebooks/01_road_check.ipynb` | repo `results/road_check_run1/` |
| 2 Satellite check | `3_notebooks_executed/step02_sentinel1_image_check.ipynb` | n/a (decision recorded in NOTES) |
| 3 Pilot training | `3_notebooks_executed/step03_pilot_unet_training.ipynb` | n/a |
| 4 Ensemble training | `3_notebooks_executed/step04_train_5unet_ensemble_KAGGLE.ipynb` | `5_outputs/step4_trained_models/` |
| 5 Export Assam | repo `notebooks/05_export_assam.ipynb` | `4_input_data/` |
| 6 Predict Assam | `3_notebooks_executed/step06_predict_flood_assam_KAGGLE.ipynb` | `5_outputs/step6_flood_maps/` |
| 7 Build network | `3_notebooks_executed/step07_build_road_network.ipynb` | `5_outputs/step7_road_network/` |
| 8 Cut-off routing | `3_notebooks_executed/step08_cutoff_population_routing.ipynb` | `5_outputs/step8_cutoff_results/` |
| 9 Viewable maps | repo `notebooks/09_make_viewable.ipynb` | `5_outputs/step6_flood_maps/viewable/` |

Steps 6 and 7 are independent (one makes flood maps, the other roads); step 8 needs both.

Team rules from the README: **one** preprocessing function (`src/preprocess.py`), **one** settings file (`src/config.py`), raw data saved with dates, and **never** train on the test set or the Assam labels.

---

## 5. Steps 1–2: Feasibility checks

### Check 1: Are rural roads and hospitals mapped in OSM?
If OSM is missing village roads, the whole analysis collapses, so this was checked first. Numbers passed for all three districts:

| District | Minor-road share | Road density (km/km²) | Health facilities |
|---|---|---|---|
| Sivasagar | 0.59 | ≈1.1 (corrected) | 37 |
| Charaideo | 0.60 | ≈1.5 (corrected) | 27 |
| Jorhat | 0.71 | 1.18 | 80 |

Lessons along the way: the first version counted two-way roads twice, doubling density; this was corrected. Public Overpass servers kept failing with 502 errors, so the notebook was rewritten to read one downloaded Geofabrik file locally.

### Check 2: Is there usable radar imagery of the flood?
Radar "before" and "during" images must come from the **same orbit track and direction**. Otherwise the viewing angle differs and creates false changes. The search found 47 images and 57 same-track pairs. The best was **orbit 4, descending**.

**The key decision: 17 July instead of June as the "before" image.** In July, farmers deliberately flood paddy fields for rice transplanting. With a June baseline, those fields look like "new water". A rough VV < −16 dB comparison showed:

- New water vs June baseline: **429.7 km²**
- New water vs 17 July baseline: **271.1 km²**

About 37 % of the June-based "flood" was already there on 17 July (river already high, planted fields). The 17 July image is the same track and was taken two days before the rain started, so it was chosen.

**Trade-off:** 29 July is a few days *after* the peak, so some flooding had already drained. The alternative was orbit 143 (15 → 27 July, closer to the peak) with only 88 % coverage.

### Check 3: Can we train a model at all? (pilot, `step03`)
A 10-epoch U-Net was trained with plain masked BCE, Adam, LR 3e-4, batch 8.

| Validation | IoU | Dice | Precision | Recall |
|---|---|---|---|---|
| Otsu threshold on VV | 0.309 | 0.472 | 0.347 | 0.738 |
| U-Net, 10 epochs | 0.585 | 0.738 | 0.882 | 0.635 |

The threshold finds most water but with many false alarms. The U-Net was the opposite: precise but missing a third of the water. This led to the final recipe: more epochs, LR schedule, keep the best checkpoint, add Dice loss for recall, and tune the decision threshold. **Go decision: 27 Oct 2026.**

---

## 6. Steps 3–4: The deep learning model

### 6.1 Input preprocessing (`src/preprocess.py`)
Radar backscatter is in decibels. Each band is clipped and scaled to [0, 1]:

```
VV: clip to [−30, 0] dB → (v + 30) / 30
VH: clip to [−35, 0] dB → (v + 35) / 35
```

Example: VV = −18 dB → 0.40. The **same function** is used for training chips and Assam images. If the two were processed differently, the model would fail silently on Assam. Labels use −1 = no data, 0 = dry, 1 = water. The −1 pixels are **ignored** in loss and metrics, so they don't teach the model that unknown means dry.

**Why radar works:** calm water acts like a mirror and reflects the radar pulse *away* from the satellite, so water looks **dark**. VV (co-polarised) and VH (cross-polarised) respond differently to vegetation, roughness and water, and the model learns to combine them with spatial context. Things that also look dark and cause errors: radar shadow behind hills (this is why the HAND filter exists), smooth tarmac, and wet or flooded paddy fields.

### 6.2 Architecture: U-Net with a ResNet-34 encoder
- **U-Net:** the encoder shrinks the image and builds up "what is here" features. The decoder upsamples back to full resolution. **Skip connections** pass fine edge detail from encoder to decoder, which matters for thin features like rivers and road-side water.
- **ResNet-34 encoder** with **ImageNet pre-trained weights** (transfer learning). Early filters (edges, textures) are generic and help with only 252 training chips. The library adapts the 3-channel RGB stem to **2 input channels** (VV, VH).
- **Output:** 1 logit per pixel → sigmoid → water probability.

```python
smp.Unet("resnet34", encoder_weights="imagenet", in_channels=2, classes=1)
```

### 6.3 Loss: masked BCE + soft Dice
```python
def bce_dice(logits, y):
    logits = logits[:, 0].float()
    valid = (y != -1).float()                    # ignore no-data pixels
    t = y.clamp(min=0).float()
    bce  = (F.binary_cross_entropy_with_logits(logits, t, reduction="none") * valid).sum() / valid.sum().clamp(min=1)
    p    = torch.sigmoid(logits) * valid
    dice = 1 - (2 * (p * t).sum() + 1) / (p.sum() + (t * valid).sum() + 1)
    return bce + dice
```
- **BCE** grades every pixel's confidence. With about 90 % dry pixels, it can be "happy" while missing water.
- **Dice** directly penalises poor *overlap* of the water region, which counters class imbalance and fixed the pilot's low recall.
- *Caveat:* several things changed between pilot and final run, so the effect of Dice alone wasn't isolated.

### 6.4 Training recipe (final run on Kaggle T4)

| Setting | Value |
|---|---|
| Models | 5 U-Nets, seeds 0–4 (a **deep ensemble**) |
| Epochs / batch | 50 / 8 |
| Optimiser | AdamW, LR 3e-4, weight decay 1e-4, CosineAnnealing (T_max 50) |
| Augmentation | random horizontal/vertical flips + 90° rotations (train only) |
| Mixed precision | autocast + GradScaler |
| Checkpoint | **best validation IoU** per seed (epochs 36, 44, 34, 49, 40) |
| Decision threshold | swept 0.20–0.70 on **validation** → **0.35** |
| Baseline | Otsu threshold fitted on training VV (0.584 scaled) |

![Training curves](5_outputs/step4_trained_models/figures/training_curves.png)

*Loss falls smoothly; validation IoU is noisy (the validation set is small) and levels off around epoch 25–30. This is why the best epoch is kept rather than the last one.*

### 6.5 Benchmark results (`benchmark_results_summary.csv`)

| Split | Otsu baseline IoU | Single U-Net IoU (mean ± sd) | **Ensemble IoU** | Single ECE | Ensemble ECE |
|---|---|---|---|---|---|
| Validation (89) | 0.309 | 0.674 ± 0.010 | 0.685 | 0.0216 | 0.0167 |
| **Test (90)** | 0.334 | 0.689 ± 0.005 | **0.697** | 0.0267 | 0.0220 |
| **Bolivia (15, unseen country)** | 0.560 | 0.639 ± 0.056 | **0.668** | 0.0410 | **0.0228** |

Test ensemble at 0.35: **Dice 0.822, precision 0.825, recall 0.819**, so the pilot's recall problem is fixed.

**How to read this:**
- The **big jump is method**: a learned two-channel segmentation model roughly **doubles** the threshold baseline on test.
- The **ensemble gain on accuracy is modest** (+0.01 IoU). Its real value shows on the **unseen country**: single models range from 0.585 to 0.700 on Bolivia and you can't know beforehand which seed transfers well. The ensemble is safely near the top, and **calibration error drops about 44 %** (0.041 → 0.023). Bolivia is the closest stand-in for transfer to Assam.
- Fair-comparison caveat: the single models were scored at threshold 0.5 and the ensemble at 0.35. At 0.5 the ensemble scores 0.695 on test, so most of the gain comes from averaging rather than the threshold.

### 6.6 Calibration and uncertainty
**Calibration** asks whether a predicted "70 % water" is actually water 70 % of the time. **ECE** (expected calibration error) is the bin-weighted average gap between predicted probability and observed frequency.

![Reliability diagram](5_outputs/step4_trained_models/figures/reliability_test.png)

Both curves are flatter than the diagonal: the models are over-confident at both ends. The ensemble sits closer to the diagonal in the 0.4–0.8 range. ECE looks small partly because most pixels are confidently dry.

**Uncertainty = spread between the 5 models.** It lights up exactly where the models are wrong. In the Pakistan test chip below, flooded fields are missed and the spread map is bright there.

![Test examples](5_outputs/step4_trained_models/figures/test_examples.png)

**"4 of 5" is not "80 % probability".** It is agreement among 5 models that share the same data and architecture, so they can share the same blind spots. Turning votes into real probabilities would need calibration against local ground truth.

---

## 7. Steps 5–6: Mapping the Assam flood

### 7.1 Export (step 5, Earth Engine)
Three GeoTIFFs on **one 10 m grid** (UTM 46N), 14,040 × 10,148 pixels. Radar is stored as dB × 100 in int16, *unsmoothed* (the model handles speckle itself). JRC/HAND came out one row/column smaller; it shares the same origin and pixel size, so it is aligned. **Same grid matters:** a one-pixel shift makes every shoreline look like it moved.

### 7.2 Tiled prediction (step 6)
The full image is too big for the GPU, so it is cut into **512 × 512 tiles with stride 448** (64 px overlap). Each tile's probabilities are blended with **centre-weighted ramps** (edges count less) *before* thresholding. This avoids visible seams where neighbouring tiles disagree.

### 7.3 The flood rule (per model k, threshold 0.35)
```
KEEP          = both dates have data  AND  JRC occurrence ≤ 80 %  AND  HAND ≤ 15 m   (missing HAND passes)
NEW_FLOOD(k)  = water on 29 Jul (k)  AND  NOT water on 17 Jul (k)  AND  KEEP
```
Each model uses **its own** before and after prediction, which keeps each of the 5 scenarios self-consistent.

**Storage trick:** the 5 yes/no maps are packed into the bits of one byte (`flood_bits.tif`). Example: value 22 = binary `10110`, so models 1, 2 and 4 vote flood (3 of 5 = majority). `flood_count.tif` holds the number of votes (0–5).

### 7.4 Results
![Overview](5_outputs/step6_flood_maps/figures/overview.png)

*Left: 29 July radar (water = dark; Brahmaputra top-left). Middle: new flood, coloured by number of agreeing models (yellow 1 → red 5). Right: model spread. Uncertainty inside flooded areas is about 4× higher than outside (mean std 0.107 vs 0.024).*

![Sivasagar close-up](5_outputs/step6_flood_maps/figures/closeup_sivasagar.png)

*A 15 × 15 km close-up around Sivasagar. New dark water in fields is flagged. The town, the historic tanks (dark on both dates) and the river are correctly **not** flagged, because the "dry on 17 July" rule removes them.*

**Flood area (km²)**, computed from `flood_count.tif`:

| | All 5 agree | ≥ 3 of 5 | ≥ 1 of 5 |
|---|---|---|---|
| Charaideo | 9.8 | 34.5 | 95.1 |
| Jorhat | 106.6 | 185.3 | 327.4 |
| Sivasagar | 61.4 | 128.4 | 247.6 |
| **3 districts** | **177.9** | **348.2** | **670.1** |
| Whole satellite box | 294.5 | 579.0 | 1,152.7 |

Per-model new flood (whole box): 580–713 km². Always say "three districts" or "whole box" when quoting areas; mixing them caused confusion earlier.

**Change between dates** (5-model mean > 0.35, whole box): water on both dates 2,415 km², **new on 29 July 653 km²**, water on 17 July only 580 km². The 17-July-only water lies mostly **north** of the Brahmaputra (draining) and the new water mostly on the **south** bank (our districts). That clear spatial pattern suggests a real signal rather than noise. Map: `2_code_github_repo/cutoff-flood/results/assam_run1/figures/change_17_vs_29_july.png`.

**Finding about the filters:** the JRC filter removed **≈0 km²**. The monsoon Brahmaputra spreads over sand bars that are dry most of the year, so their occurrence is below 80 %. It is the "dry on 17 July" rule that actually removes the river. HAND removed 19.6 km² (hill shadows).

**Open question:** the deep learning flood (≈ 650 km²) is **2.4×** the rough threshold estimate (271 km²). It is not yet explained which is closer to reality; see the paddy issue in §10.4.

---

## 8. Step 7: Roads, health facilities and people

### 8.1 Road graph
- OSM extract of NE India (12 Nov 2026). **538,703 road stretches, 530,940 junctions, 16,367 km, 975 bridge stretches.**
- **One network for the whole box**, not per district, so people near a district border can use a hospital across it.
- Walking-only ways (footway, steps, pedestrian, cycleway, bridleway, etc.) are excluded. `path` and `track` are **kept**, because many rural villages are reached only by them.
- 176 disconnected pieces. The largest holds 78 % of junctions; the next two are the north bank and Majuli island, which have no road bridge inside the box.
- Each road gets a **20 m strip** (10 m each side), used to measure how much of the road is under water.

### 8.2 Health facilities
228 OSM facilities after merging points within 50 m. **205 counted**: kinds *hospital, health centre, clinic, doctors*. Dentists, pharmacies and diagnostics were dropped because they aren't emergency care. On a normal (dry) day, **96.7 %** of junctions can reach a counted facility.

### 8.3 Where do the people live? (an important change)
**Plan A: building clusters.** Google Open Buildings (confidence ≥ 0.7) grouped with DBSCAN (100 m) into "villages", with WorldPop people spread over the buildings. **This failed:**
1. Only **31 %** of WorldPop people landed on a detected building. That would mean about 750k people instead of about 2 million. It was not a bug: the two datasets place houses differently, and houses under tree canopy are missed.
2. **Mega-settlements:** continuous rural housing chained into huge clusters. The largest had 114,158 buildings and 131k people (Jorhat town plus surroundings). One route for 131k people is meaningless.
3. 59 % of clusters had fewer than 5 buildings (sheds, false detections).

**Plan B (used): fixed 500 m population squares** built straight from WorldPop. Each 100 m population cell goes to the 500 m square containing its centre, and the square's point is the **population-weighted centroid**. This counts 100 % of people by construction, avoids chaining, and gives equal-size units. Result: **17,899 squares, 2,213,930 people** (Charaideo 488k, Jorhat 916k, Sivasagar 810k), which matches census expectations.

### 8.4 Snapping people to roads
Each square's point joins the **nearest junction that can reach a facility on a normal day**, within **500 m** (1,000 m tested). This skips little disconnected road fragments. Squares with no such junction within 500 m are labelled **"no road access"** and are **never** counted as flood-cut-off, because that would blame the flood for a gap in the map.

---

## 9. Step 8: Who is cut off?

### 9.1 When is a road blocked?
For every road stretch and **each of the 5 flood maps separately**:
- Sample points every **5 m** along the stretch, at **4 offsets across** the 20 m strip (−7.5, −2.5, +2.5, +7.5 m).
- Flooded share = flooded sample points ÷ all sample points.
- **Blocked if share > 20 %** (10 % and 40 % tested). **Bridges are never blocked.**

*Why not block a road if a single pixel touches water?* One pixel can be noise, a road shoulder, a mixed shoreline pixel or a one-pixel misalignment. A share threshold is a transparent, tunable rule. Checked against exact strip polygons on 290 stretches, the sampling differs by only 0.045 on average. Blocked length per model: **502–933 km** of 16,367 km.

### 9.2 Routing: multi-source Dijkstra
- **Dijkstra** finds shortest paths when edges have non-negative lengths. Breadth-first search would count hops, not metres.
- **Multi-source trick:** start Dijkstra from **all 205 facilities at once** at distance 0. One run gives every junction its distance to the *nearest* facility. The graph is undirected, so facility → village = village → facility. It is stored as a SciPy sparse matrix.
- Run once on the **dry** graph (normal route length) and once per flood scenario.

**Labels per square:**
| Label | Meaning |
|---|---|
| No road access | no normally-connected junction within 500 m (map gap or truly remote); excluded |
| Flooded | ≥ 25 % of the square is flooded on the majority map (needs rescue, not a road; reported separately: 111,380 people) |
| Reachable | some route survives |
| Long detour | route ≥ 2× the normal length |
| **Cut off** | was reachable on a normal day, square is mostly dry, **no route survives** |

### 9.3 Three different "majorities" (examiners love this)
| Term | What it means | Result |
|---|---|---|
| Pixel majority | ≥ 3 of 5 maps say a pixel is flooded | flood area 348 km² |
| **Majority-road graph** | block a road if ≥ 3 of 5 models block it, then route **once** | **314,899** people |
| Majority of route outcomes | route each of the 5 graphs, count squares cut off in ≥ 3 | 348,640 people |

They differ because **votes and path-existence don't commute.** Example: two roads in series. Models 1–2 block road A, models 3–4 block road B. Each road gets only 2 votes, so the majority-road graph keeps both open and the village is reachable. Yet 4 of the 5 individual graphs say it is cut off.

### 9.4 Results (`5_outputs/step8_cutoff_results/`)

![Cut-off map](5_outputs/step8_cutoff_results/figures/cutoff_map.png)

*Each dot is a 500 m square. Grey: reachable. Blue: no road access even on a normal day (map gaps). Yellow → dark red: number of the 5 models in which the square is cut off. Green +: health facilities.*

**People cut off, by how many models agree** (20 % rule, mostly-dry squares; eligible population **1,367,333**):

| District | 0 of 5 | 1–2 of 5 | 3–4 of 5 | **5 of 5** |
|---|---|---|---|---|
| Charaideo | 212,528 | 43,288 | 57,468 | 45,980 |
| Jorhat | 340,932 | 55,132 | 78,887 | 57,337 |
| Sivasagar | 306,151 | 60,662 | 44,480 | 64,488 |
| **Total** | 859,611 | 159,082 | 180,835 | **167,805** |

- **Majority-road headline: 314,899 people (≈ 23 % of the eligible population).** By district: Charaideo 88,351, Jorhat 122,656, Sivasagar 103,892.
- Confident core (5/5): 167,805. Upper bound (any model): 507,722.
- **Uncertain (1–4 of 5): 339,917**, more than the confident core. This answers sub-question 4: model disagreement matters a lot for the people count.

### 9.5 Sensitivity: how much do our own rules matter?

| Snap limit | Road blocked if > | Eligible | Majority cut off | All 5 | Any model |
|---|---|---|---|---|---|
| 500 m | 10 % | 1,367,333 | 436,700 | 265,672 | 653,970 |
| **500 m** | **20 %** | **1,367,333** | **314,899** | **167,805** | **507,722** |
| 500 m | 40 % | 1,367,333 | 178,844 | 69,917 | 381,778 |
| 1,000 m | 20 % | 1,744,783 | 439,744 | 241,626 | 684,135 |

| Which facilities count as "care"? | Count | Median normal route | Majority cut off |
|---|---|---|---|
| Hospital, clinic, health centre, doctors | 205 | 4.9 km | 314,899 |
| Hospitals + health centres | 135 | 5.4 km | 346,319 |
| Hospitals only | 55 | 10.5 km | 460,525 |

**Take-away:** the **road-blocking threshold** (10 → 40 %) moves the answer from 437k to 179k, which is *bigger* than the model disagreement. That is an honest and important finding: the human-chosen rule is a major source of uncertainty, so it must be presented as a range, not a single number. OSM tags "hospital" inconsistently (private nursing homes vs district hospitals), so "hospitals only" is a sensitivity check, not a better answer.

---

## 10. Validation

There are three different questions here, and each needs its own evidence:
1. Is the **water** right? (pixel agreement)
2. Is the **road map** complete?
3. Was the **route** really impassable? (needs dated road-closure or field evidence; **not available**)

### 10.1 Benchmark vs Assam
**0.697 is the benchmark test IoU, not the Assam accuracy.** In Assam there are no expert labels, only visual interpretations of the radar.

### 10.2 Visual labels on 26 tiles (1 km each)
The labelling package has 26 stratified, shuffled tiles. The published visual layer has **103 polygons** (36 water, 11 dry, 56 unsure) and **234,672 scored pixels** (unsure excluded). It is scored against *filtered 29 July water* (`water29_bits`), since labellers mark all visible water, not "new" water.

| Model water rule | IoU | Precision | Recall |
|---|---|---|---|
| ≥ 1 of 5 | 0.244 | 24 % | 99.5 % |
| **≥ 3 of 5** | **0.280** | 28 % | 98.9 % |
| All 5 | 0.360 | 36 % | 98.1 % |

**Reading:** the model finds almost all the water the reviewers marked (recall ≈ 99 %), but marks **much more** water than they did (67,646 model-only pixels). Tightening to 5 of 5 removes many of the extras while keeping the positives.

**Second review (650 points, 25 per tile, marked blind before seeing the model):** majority IoU **0.514** on 23 primary tiles (0.447 on all 26). The two reviews agreed on 98.2 % of the 448 points where both gave a definite answer.

![Disagreement tiles](6_validation/water_disagreement_top3_tiles.png)

*The three tiles with the most model-only water. In many of them all 5 models agree, so it is a shared bias, not random noise. The radar really is darker on 29 July, so these could be waterlogged paddy, wet soil, or real shallow flooding. Human or field evidence is needed to decide.*

### 10.3 Is the road map complete? (12-place road check)
- 8 "no road access" places: **5 × C** (roads exist but are missing from OSM; **4 of them tea gardens**, 1 farming village) and **3 × D** (no houses: forest or tea garden, or a hill hamlet with only footpaths).
- 4 connected controls: 2 × A (fully mapped), 2 × B (main road mapped, side lanes missing).

**Meaning:** most of the **735,217 people (33 %)** dropped as "no road access" are *not* truly road-less. OSM misses tea-garden estate roads and village lanes, and WorldPop puts some people in tea bushes and forest. **Tea-garden labour lines are a large, vulnerable group the map currently drops.** This is the biggest limitation of the people count.

### 10.4 Red flag: comparison with official ASDMA reports (29 July)

| District | Our new flood, ≥ 3/5 (km²) | ASDMA crop area submerged (km²) | ASDMA villages affected |
|---|---|---|---|
| Jorhat | 185 | 9 | 82 |
| Sivasagar | 128 | 67 | 242 |
| Charaideo | 35 | 116 | 117 |

**The ranking is reversed.** Most of our Jorhat "flood" is inland (only 14 % within 2 km of the river), in big patches in the south-west (Titabor), a major rice area.
- **Hypothesis:** rice transplanting between 17 and 29 July floods fields deliberately. The model correctly sees water, but the "new water" rule calls it flood.
- Charaideo flooding may have been flash floods that drained before 29 July, or water under vegetation that radar can't see.
- **Proposed fix (not done yet):** compare 29 July 2026 with the *same late-July dates in previous years* on the same track ("normal late-July water"), and exclude places that are water every year.

### 10.5 Road sensitivity audit: do disputed pixels change the answer?
In the 26 tiles, **475** majority new-flood pixels fall on road strips. **437** of them the reviewers called dry. Setting those 437 pixels to dry and rerunning all routing:

| At 20 % rule | Baseline | Reviewed | Change |
|---|---|---|---|
| **Majority-road graph** | 314,899 | 313,745 | **−1,154 (0.37 %)** |
| All 5 models | 167,805 | 167,566 | −239 |
| Any model | 507,722 | 507,117 | −605 |

92 road stretches (2.84 km) changed, but only **10 squares** regained a route. The road graph often has alternatives, or the next road along is still blocked. This shows the headline is robust **to this local fix**. It is *not* proof that the whole map is right, since the road-threshold sensitivity (437k ↔ 179k) is far larger.

---

## 11. Limitations

1. **No independent Assam ground truth.** The visual labels are interpretations of the same radar, not field truth. Local agreement is low (IoU 0.28) and the model over-predicts water relative to reviewers.
2. **Paddy fields vs flood** (§10.4): likely inflates Jorhat; the multi-year baseline fix is pending.
3. **Timing:** 29 July is after the peak, so flash floods that drained (e.g. Charaideo) are missed.
4. **OSM gaps:** 33 % of people are excluded as "no road access", much of it due to missing tea-garden and village roads.
5. **Road blocking is a rule, not a measurement.** Water depth, road elevation, vehicle type and boats are not modelled. The 10 / 20 / 40 % rule changes results more than anything else.
6. **Facilities:** assumed open, staffed and undamaged; OSM facility types are inconsistent.
7. **Ensemble ≠ probability:** 5 models with the same data and architecture can share mistakes. No temperature scaling was fitted, and calibration was only checked on the benchmark.
8. **Distance only**, no travel time; snapping uses straight lines that may cross a river.
9. **No controlled ablations** (Dice vs no-Dice, pretrained vs scratch, VH value), because several settings changed at once between runs.

---

## 12. How to proceed for the presentation

### 12.1 Before you build slides
1. **Get the reviewer feedback from SharePoint** (`Deep Learning – Project Reviews 2026 / Group 05`). It needs your Plaksha login. Whatever Prof. Shete flagged in earlier reviews should shape what you emphasise.
2. **Settle one framing:** *"We propagate model uncertainty from a flood map through a road network into a people-cut-off estimate, with an honest range."* This is defensible even though the Assam accuracy is uncertain. NOTES.md still lists an open question: does the professor weight the **method** (uncertainty) or the **application** (cut-off villages) more? Lead with whichever matters more to them.
3. **Rehearse from the handbook:** `2_code_github_repo/cutoff-flood/docs/handbook/10_viva.txt` has ready answers to likely questions. Chapters 05 (metrics) and 07 (routing) cover most technical questions.

### 12.2 Suggested slide flow (about 14 slides)
| # | Slide | Visual to use |
|---|---|---|
| 1 | Title + one-line idea ("dry but cut off") | — |
| 2 | Problem: flood maps ≠ who is stranded; a 2-road example | simple diagram |
| 3 | Research question + 4 sub-questions | — |
| 4 | Study area & July 2026 event | `overview.png` (left panel) |
| 5 | Pipeline | §4 diagram |
| 6 | Data & why radar | dB, VV/VH, dark water |
| 7 | Model: U-Net + ResNet-34, BCE + Dice, 5 seeds | code snippet §6.3 |
| 8 | Benchmark results (0.33 → 0.70; Bolivia; ECE) | `training_curves.png`, table §6.5 |
| 9 | Uncertainty & calibration | `reliability_test.png`, `test_examples.png` |
| 10 | Assam flood map + flood rule (17 Jul baseline, paddy) | `closeup_sivasagar.png` |
| 11 | From flood to roads to people (20 % rule, Dijkstra, 500 m squares) | — |
| 12 | **Result:** 315k (168k–508k), uncertainty band | `cutoff_map.png` + agreement table |
| 13 | Sensitivity & validation (threshold range, 0.28 local IoU, ASDMA red flag, 437-pixel test) | `water_disagreement_top3_tiles.png` |
| 14 | Limitations & next steps | — |

### 12.3 What to improve next, by effort
| Priority | Task | Why |
|---|---|---|
| High, small | Clip all slide numbers to the **three districts** and label every number with its scope and rule | Avoids the "two different areas" confusion |
| High, medium | **Multi-year late-July baseline** (same orbit, 2023–2025) to remove recurring paddy water | Directly addresses the ASDMA ranking reversal |
| Medium | **Temperature scaling** + **AUROC of uncertainty vs error** | Both listed as "Next" in NOTES; strengthens the uncertainty claim |
| Medium | Stronger baseline (VH or VV+VH threshold / change detection) | Otsu-on-VV is easy to dismiss |
| Medium | Independent human labels on the 26 tiles, + field/news check of the 10 restored squares (8 in Sivasagar) | Real validation |
| Later | Add tea-garden roads (manual digitising or other road sources) | Recovers the 33 % excluded population |

### 12.4 Questions to expect (short answers)
- **"Is 0.697 your Assam accuracy?"** No. That's benchmark test IoU. Against the Assam visual labels the majority map scores 0.28 IoU, with ~99 % recall but many extra water pixels.
- **"Why IoU, not accuracy?"** About 90 % of pixels are dry, so predicting "all dry" scores 90 % accuracy and finds nothing. IoU ignores true negatives.
- **"Why five models?"** To get disagreement. It reduced calibration error 44 % on the unseen country, and five maps give five road scenarios → a confidence per village.
- **"Is 4/5 an 80 % probability?"** No. It's model agreement; the models share data, so they can share errors.
- **"Why 17 July, not June?"** Paddy transplanting floods fields in July; the June baseline gave 430 km² of "new water" vs 271 km² with 17 July.
- **"Why Dijkstra not BFS?"** Roads have different lengths; Dijkstra minimises metres. Multi-source Dijkstra from all facilities gives every node its nearest-facility distance in one pass.
- **"Why 500 m squares, not villages?"** Building clusters captured only 31 % of people and chained towns into 131k-person blobs.
- **"If 92 roads changed, why only 1,154 people?"** Alternative routes exist, or other roads on the path are still blocked; only 10 squares regained a route.
- **"Biggest weakness?"** No ground truth in Assam, the paddy/flood confusion, and OSM gaps. The road-threshold rule moves the answer more than model disagreement does.

---

## 13. Numbers cheat-sheet

| What | Number | Source file |
|---|---|---|
| Training chips (train/val/test/Bolivia) | 252 / 89 / 90 / 15 | NOTES.md |
| Test IoU: Otsu → single → ensemble | 0.334 → 0.689 → **0.697** | `benchmark_results_summary.csv` |
| Bolivia IoU ensemble; ECE single → ensemble | 0.668; 0.041 → 0.023 | same |
| Decision threshold | 0.35 | `run_info.json` |
| Radar dates / orbit | 17 & 29 Jul 2026, orbit 4 desc | NOTES.md |
| New flood, 3 districts (5/5, ≥3/5, ≥1/5) | 178 / 348 / 670 km² | `flood_count.tif` |
| Road network | 538,703 stretches, 16,367 km | step7 |
| Facilities counted | 205 | step8 `run_info.json` |
| Population squares / people | 17,899 / 2,213,930 | step8 |
| Eligible (mostly dry, road access) | 1,367,333 | `sensitivity_road_threshold_and_snap.csv` |
| Not counted (no road within 500 m) | 735,217 (33 %) | NOTES.md |
| **Cut off (majority-road)** | **314,899** | same |
| Cut off 5/5 · any · uncertain | 167,805 · 507,722 · 339,917 | `people_cutoff_by_model_agreement_20pct.csv` |
| Road rule 10 % / 40 % | 436,700 / 178,844 | sensitivity csv |
| Local visual IoU (≥3/5) | 0.280 (650-pt review: 0.514) | handbook ch. 08 |
| 437-pixel road review | 314,899 → 313,745 (−1,154) | repo `results/road_review/` |

---

*Sources used for this summary: the 94-page design conversation, the executed notebooks, all saved CSV/JSON outputs and figures, and the team's GitHub repository (README, NOTES.md decision log, and the 12-chapter viva handbook in `docs/handbook/`).*
