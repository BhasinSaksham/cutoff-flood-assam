# Cut Off: finding villages stranded by floods (Assam, July 2026)

**Course:** AI3001 Deep Learning, Plaksha University (Group 05)

> **In one sentence:** we use satellite radar and a deep-learning model to map a flood in Assam, then check which villages are *dry but cannot reach a hospital by road* because the roads around them are under water.

![Map of people cut off from health care](5_outputs/step8_cutoff_results/figures/cutoff_map.png)
*Each dot is a 500 m square of land with people living in it. Grey dots can still reach a health facility by road. Yellow to dark red dots are cut off: the darker the dot, the more of our 5 models agree. Green crosses are health facilities.*

---

## 1. The problem, explained simply

When a flood hits, rescue teams focus on houses that are **under water**. But many villages stay **dry** while every road out of them is flooded. Those people can't reach a doctor, and nobody counts them.

We wanted to answer: **how many people were cut off from health care by the Assam flood of 29 July 2026, and how sure are we?**

## 2. How we did it (4 steps, no jargon)

| Step | What happens | Analogy |
|---|---|---|
| **1. Teach a computer to see water** | A neural network (a "U-Net") learns from 252 satellite images where experts painted the water. | Like showing a child hundreds of photos with "water here" circled. |
| **2. Look at Assam before and after the flood** | We run the model on radar images from 17 July (before) and 29 July (during). Water that appears on 29 July but not 17 July is **new flood**. | Spot-the-difference between two photos. |
| **3. Lay the road map on top** | We take every road from OpenStreetMap. A road is "blocked" if more than 20% of it is under flood water. | Closing roads on Google Maps. |
| **4. Can each village still reach a hospital?** | For every village square, we search for a road route to any of 205 health facilities, avoiding blocked roads. | Asking Google Maps "route to the nearest hospital" for 17,899 places. |

**Why satellite radar?** It's monsoon season, so normal cameras just see clouds. Radar (Sentinel-1) sees through clouds, and calm water looks dark in it.

**Why 5 models instead of 1?** We trained the same network 5 times with different random starts. Where all 5 agree, we're confident. Where they disagree, we're unsure, and **we report that uncertainty instead of hiding it**.

## 3. Main results

| Question | Answer |
|---|---|
| How good is the water detector on test images? | **IoU 0.70** (0 = useless, 1 = perfect). A simple brightness threshold gets only 0.33. |
| On a country it never saw (Bolivia)? | **IoU 0.67** |
| New flood area in the 3 districts (Charaideo, Jorhat, Sivasagar) | **348 km²**, or **278 km²** after removing rice fields (see section 4) |
| **People cut off from health care (dry, but no road route)** | **About 315,000** (majority of models). All 5 models agree on **168,000**; at least one model says so for **508,000**. |
| After the rice-field fix | **About 312,000** (almost the same) |

![Flood map overview](5_outputs/step6_flood_maps/figures/overview.png)

## 4. Extra work we added later

### a) The rice-field problem (`8_paddy_correction/`)
In July, Assam's rice paddies are full of water, and the radar can't tell a flooded paddy from a flood. So we checked the **same dates in 2022, 2023 and 2025**. Land that was wet in late July in at least 2 of those 3 years is "normally wet" and is no longer counted as flood.
- Flood area dropped by **20%** (348 → 278 km²).
- People cut off barely changed (315k → 312k), because the blocked roads were mostly real flood.

![Before and after paddy fix](8_paddy_correction/figures/1_flood_before_vs_after_paddy_fix.png)

### b) Deep-learning experiments (`9_dl_experiments/`)
**Experiment 1. Which training loss is best?** We trained 5 models each with three "scoring rules" (losses): BCE, Dice, and BCE + Dice.
- On familiar test data, all three are about the same.
- On the **unseen country (Bolivia)**, BCE + Dice is clearly best (IoU 0.656 vs 0.62), and this is statistically significant. That matters because Assam is also "unseen".

**Experiment 2. Does "the models disagree" really mean "the answer is probably wrong"?** Yes.
- The uncertainty ranks wrong pixels above correct ones **89% of the time** on test data and **93%** on Bolivia (AUROC).
- If we ignore the 10% most uncertain pixels, accuracy jumps from **0.70 to 0.83 IoU**.

![Loss ablation](9_dl_experiments/figures/loss_ablation.png)
![Uncertainty finds errors](9_dl_experiments/figures/uncertainty_auroc_and_risk_coverage_bce_dice_team.png)

## 5. What's in each folder

| Folder | What's inside | Open this first |
|---|---|---|
| [`2_code_github_repo/cutoff-flood/`](2_code_github_repo/cutoff-flood) | The team's original code (copy of [Matrixco123/cutoff-flood](https://github.com/Matrixco123/cutoff-flood)): settings, metrics, 9 clean notebooks, decision log, viva handbook | `NOTES.md`, `src/config.py` |
| [`3_notebooks_executed/`](3_notebooks_executed) | The notebooks exactly as they ran, **with outputs**. Step 2 → step 8 in order. | `step04_train_5unet_ensemble_KAGGLE.ipynb` |
| `4_input_data/` | The satellite radar images and terrain layer for Assam. **Too big for GitHub; see section 6.** | — |
| [`5_outputs/`](5_outputs) | Everything the pipeline produced: trained-model scores, flood maps, road network, cut-off results | `step8_cutoff_results/` |
| [`6_validation/`](6_validation) | Hand-drawn water labels and road checks used to sanity-check Assam results | — |
| [`8_paddy_correction/`](8_paddy_correction) | The rice-field fix: scripts, results, before/after comparison | its `README.md` |
| [`9_dl_experiments/`](9_dl_experiments) | Loss ablation + uncertainty experiments: scripts, tables, figures | its `README.md` |
| [`PROJECT_SUMMARY.md`](PROJECT_SUMMARY.md) | **The full story** in detail: every step, every decision, every number, weak spots | — |
| [`FOLDER_GUIDE.md`](FOLDER_GUIDE.md) | File-by-file description of every output | — |

(Folders 1 and 7 of our working copy are not here: one was a private planning chat, the other belonged to a different assignment.)

## 6. Big files (satellite images, trained models)

GitHub doesn't allow files over 100 MB, so the **51 big files (7.5 GB)** are attached to this repo's [**Release "big-files-v1"**](https://github.com/BhasinSaksham/cutoff-flood-assam/releases/tag/big-files-v1).

**Easiest way to get them all, each into the right folder:**
```bash
python get_big_files.py            # everything (about 8 GB)
python get_big_files.py models     # only files whose path contains "models"
```
Or download single files by hand from the Release page. A file named `5_outputs__step4_trained_models__models__unet_seed0.pth` belongs at `5_outputs/step4_trained_models/models/unet_seed0.pth` (each `__` is a `/`).

The full list with sizes is in [`BIG_FILES.md`](BIG_FILES.md).

## 7. How to run it yourself (for technical readers)

```bash
pip install -r requirements.txt
python get_big_files.py
```
- **Training and Assam prediction:** run the notebooks in `3_notebooks_executed/` in order (they ran on Kaggle/Colab GPUs; Earth Engine is needed for step 2).
- **Rice-field fix:** `cd 8_paddy_correction/scripts`, then run `01_…` to `06_…` in order. Step 01 downloads past radar from Microsoft Planetary Computer.
- **DL experiments:** `cd 9_dl_experiments/scripts`, then `python train.py bce_dice`, `python evaluate.py`, `python uncertainty.py bce_dice_team`, `python ablation_figure.py`. Needs an NVIDIA GPU (about 15 min per model on an RTX 4060). The Sen1Floods11 dataset downloads automatically.

Scripts find files relative to the repo folder, so you can clone it anywhere.

## 8. Words you might not know

| Word | Meaning |
|---|---|
| **SAR / radar (Sentinel-1)** | A satellite that sends microwaves and measures the echo. It works through clouds and at night. Water reflects the signal away, so it looks dark. |
| **U-Net** | A neural network that colours every pixel of an image, here "water" or "not water". |
| **ResNet-34 encoder, ImageNet pre-training** | The first half of the U-Net was already trained on millions of ordinary photos, so it starts out knowing about edges and textures. |
| **Ensemble** | Several models trained separately. Their agreement shows how sure we are. |
| **IoU** | Overlap between predicted water and true water, divided by their union. 1 = perfect. |
| **BCE / Dice loss** | Two ways to score the model during training. BCE checks each pixel; Dice checks the overlap of the whole water shape. |
| **AUROC** | How well a score separates two groups (here, wrong vs right pixels). 0.5 = coin flip, 1 = perfect. |
| **Calibration / ECE** | Whether "80% sure" really means right 80% of the time. Lower ECE = more honest. |
| **Sen1Floods11** | A public dataset of satellite flood images with expert water labels, from 11 floods worldwide. |
| **JRC / HAND** | JRC = map of permanent rivers and lakes (removed so they aren't called "flood"). HAND = height above the nearest stream (high ground can't flood, so it's removed). |
| **OSM** | OpenStreetMap, a free world map with roads. |
| **WorldPop** | A free map of how many people live in every 100 m square. |

## 9. Honest limitations

- We have **no ground truth for Assam**, so the Assam numbers are estimates with an uncertainty range, not measured facts.
- OpenStreetMap is missing many tea-garden and village roads, so **33% of people were left out** of the count as "no road access".
- 29 July may be after the flood peak. Government (ASDMA) reports rank the districts differently from our map.
- The DL experiments use the benchmark data, not Assam. They prove the uncertainty is meaningful on labelled data, not that it's exactly right in Assam.

## Credits

Group 05, AI3001 Deep Learning, Plaksha University. Data: ESA Sentinel-1 (via Google Earth Engine and Microsoft Planetary Computer), Sen1Floods11 (Cloud to Street), JRC Global Surface Water, MERIT Hydro, OpenStreetMap, WorldPop, ASDMA flood reports.
