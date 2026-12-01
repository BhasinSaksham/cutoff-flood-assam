# CUTOFF workflow

| Stage | Notebook | Main output |
| --- | --- | --- |
| 1. Feasibility | [01 Road coverage](01_road_check.ipynb), [02 Sentinel-1 scene check](02_sentinel1_check.ipynb) | Road and facility coverage checks, and the 17 and 29 July radar acquisitions |
| 2. Model training | [03 Pilot](03_sen1floods11_first_train.ipynb), [04 Ensemble](04_train_ensemble.ipynb) | Sen1Floods11 benchmark metrics and five trained U-Nets |
| 3. Assam flood mapping | [05 Export](05_export_assam.ipynb), [06 Predict](06_predict_assam.ipynb) | Aligned Sentinel-1, JRC and HAND inputs, then flood votes and probability rasters |
| 4. Network build | [07 Roads and health facilities](07_build_network.ipynb) | OpenStreetMap roads, health facility connections and district layers |
| 5. Access modelling | [08 Cut-off population](08_cutoff_villages.ipynb) | Routes from WorldPop squares under five flood scenarios and a majority-road scenario |
| 6. Visualization | [09 Viewable formats](09_make_viewable.ipynb) | PNG and KMZ exports and U-Net visualization |

Steps 06 and 07 can run in parallel. Step 08 uses outputs from both. Continue with the [visual labels and road sensitivity review](../validation/README.md). Saved experiment variants are in the [notebook archive](archive/README.md).
