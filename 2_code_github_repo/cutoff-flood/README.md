# Cut Off: Finding Villages Stranded by Floods

AI3001 Deep Learning project, Plaksha University.

## The idea

During floods, some villages stay dry but every road out of them goes underwater, so the people living there cannot reach a hospital. Normal flood maps show where the water is, not who is stranded.

We use Sentinel-1 satellite radar images and deep learning to find flood water, check which roads are underwater, and identify villages with no dry route to a hospital. Because any model can be wrong, we also report how confident we are about each village.

**Case study:** July 2026 floods in Upper Assam (Charaideo, Sivasagar and Jorhat districts).

**Research question:** Can a deep learning flood model, trained on public data and aware of its own uncertainty, reliably identify villages that have lost road access to medical care during a flood?

## How it works

1. Train five U-Net models on Sen1Floods11 (radar images with water marked by experts).
2. Compare Sentinel-1 images of Upper Assam from 17 and 29 July 2026, acquired on the same orbit.
3. Each model marks every 10 m pixel as water or not water.
4. Keep only new flood water: remove water already present on 17 July and apply the permanent-water and height-above-drainage filters (JRC and MERIT Hydro HAND).
5. Lay the OpenStreetMap road network over the flood map and mark underwater road stretches as blocked.
6. Check whether 500 m WorldPop population squares that reach care under normal conditions still have a road route to a counted health facility.
7. Show the results on a map: flooded, dry but cut off, dry and connected, with confidence.

## Repository layout

| Folder | Contents |
| --- | --- |
| [Notebooks](notebooks/README.md) | Ordered workflow from feasibility checks and training to Assam mapping, routing and visualization |
| [Notebook archive](notebooks/archive/README.md) | Colab and Kaggle run variants grouped by stage |
| [Shared Python code](src/) | Configuration, radar preprocessing, scoring and map conversion |
| [Validation](validation/README.md) | Visual QGIS labels, the road audit and the rerun scripts |
| [Labelling packages](labelling/) | QGIS review tiles and road-map checks |
| [Data](data/) | ASDMA reports, summary tables and input folders |
| [Results](results/README.md) | Saved flood, network, routing and road-review outputs |
| [Handbook source](docs/handbook/README.md) | Viva handbook builder and chapter text |

The [decision log](NOTES.md) records the methodology and earlier checkpoints. The [data inventory](docs/data_and_outputs.md) lists the larger inputs required for reruns.

## Getting started

1. **Register for Google Earth Engine** at earthengine.google.com: create a Cloud project and register it for non-commercial use. Approval can take up to a day.
2. **Clone the project** with `git clone https://github.com/Matrixco123/cutoff-flood.git` or open the notebooks through their GitHub links in Colab.
3. **Run the checks in Google Colab**, in this order:
   1. `01_road_check.ipynb` (no account needed; biggest risk, so first)
   2. `02_sentinel1_check.ipynb` (needs Earth Engine approval)
   3. `03_sen1floods11_first_train.ipynb` (choose a T4 GPU runtime)

   To open a notebook in Colab: go to colab.research.google.com, choose *GitHub*, and paste the repository link.

   **Do not use "Save a copy in GitHub" from Colab.** It overwrites the notebook on GitHub with whatever version you had open, and can undo newer fixes. Use *File > Save a copy in Drive* for your runs, and paste results into `NOTES.md` instead.
4. **Record each result in `NOTES.md`**, then make the go / no-go decision.

## Training on Kaggle (unattended)

`04_train_ensemble.ipynb` takes about 2 to 4 hours, so run it on Kaggle, which keeps running after you close the laptop:

1. kaggle.com > **Create > New Notebook** > **File > Import Notebook** > paste the GitHub link to `notebooks/04_train_ensemble.ipynb`.
2. **Session options:** Accelerator **GPU T4 x2** (not P100; recent PyTorch no longer supports it) and **Internet on** (needs a phone-verified account).
3. Optional: set `QUICK_TEST = True` and run interactively for a few minutes to check everything works, then set it back to `False`.
4. **Save Version > Save & Run All (Commit) > Save.** Close the laptop.
5. When it finishes, open that version and download `outputs/` from the **Output** tab (results tables, figures, five trained models).

## Rules for the team

- **One preprocessing function.** Every radar image goes through `src/preprocess.py`. Never write a second version.
- **One set of settings.** Numbers live in `src/config.py`. If you change one, write it in `NOTES.md`.
- **Save raw data with dates** (e.g. `roads_Sivasagar_2026-10-25.graphml`) so results can be reproduced.
- **Never train on the test set** or on the hand-labelled Assam tiles. They are for evaluation only.

## Data sources

| Purpose | Dataset | Access |
|---|---|---|
| Training labels | Sen1Floods11 | `gs://sen1floods11` ([GitHub](https://github.com/cloudtostreet/Sen1Floods11)) |
| Flood images | Sentinel-1 GRD | Earth Engine `COPERNICUS/S1_GRD` |
| Permanent water | JRC Global Surface Water | Earth Engine `JRC/GSW1_4/GlobalSurfaceWater` |
| Terrain (HAND) | MERIT Hydro | Earth Engine `MERIT/Hydro/v1_0_1` |
| Roads | OpenStreetMap | OSMnx |
| Villages | Google Open Buildings | Earth Engine |
| Population | WorldPop | Earth Engine |
| Hospitals | OpenStreetMap, Healthsites.io | OSMnx, healthsites.io |
| Validation | ASDMA flood reports, news | asdma.assam.gov.in |
