# Project data and outputs

The repository contains the project code, small audit inputs, published tables and selected figures. Keep the larger rasters, model weights, network and exports alongside a local checkout or in the Colab and Kaggle inputs listed in the workflow notebooks.

| Stage | External inputs or full outputs |
| --- | --- |
| Training | Sen1Floods11 training data and the five `unet_seed0.pth` through `unet_seed4.pth` weights |
| Earth Engine export | `s1_pre_20260717.tif`, `s1_post_20260729.tif`, and `aux_jrc_hand.tif` |
| Assam inference | `results/outputs/` with `flood_bits.tif`, `flood_count.tif`, `water29_bits.tif`, and the probability rasters |
| Network | `cutoff_network/cutoff_network/` with the full road graph, districts, health facilities and village GeoPackages |
| Baseline routing | `cutoff_results_run1-20261128T145708Z-1-001/cutoff_results_run1/` with `units_cutoff.gpkg`, routing tables, and the full `edges_flooded.csv/edges_flooded.csv` |
| Road sensitivity | The Assam inference, network and baseline routing inputs above. The repository includes the [review tiles](../labelling/labelling_package/), [visual labels](../validation/visual_labels/) and [audit tables and mask](../validation/road_review/) |
| Map and model exports | `flood_maps_viewable.zip` with PNG and Google Earth KMZ products from Step 9 |
| Handbook | The saved benchmark tables and figures in `results/outputs/`, the routing map in the baseline routing folder, and `cutoff_water_disagreement_review.png` |

External paths in the table are relative to `CUTOFF_PROJECT_DIR`. The scripts use `data/raw` by default. See [the workflow](../notebooks/README.md) for how to regenerate the inputs.
