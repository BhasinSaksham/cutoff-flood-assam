# Road sensitivity review

The review sets 437 disputed pixels to dry within the road audit and repeats the population routing. The mask records the changed raster cells. [Tile overlap](audit/road_overlap_26_tiles.csv) · [Road status](audit/road_status_scenario.csv) · [Saved mask](inputs/verified_mask.json)

- [Road review notebook](08_cutoff_villages_road_review.ipynb) runs the sensitivity scenario alongside Step 8.
- [compare_road_rules.py](compare_road_rules.py) reconstructs the mask using the radar products, tile polygons, QGIS annotations and road strips.
- [verify_population_rerun.py](verify_population_rerun.py) applies the mask to the original routing run and writes the population comparison.

The scripts use Python 3.11 or newer with NumPy, pandas, Pillow and SciPy. Set `CUTOFF_PROJECT_DIR` to the folder containing the saved data, or use the default `data/raw` layout. Set `CUTOFF_REVIEW_DIR` to choose a working directory for the regenerated mask, cache and results. The notebook and population rerun can use the saved mask directly. To use a different mask in the notebook, set `CUTOFF_REVIEW_MASK` to its path. [Data layout](../../docs/data_and_outputs.md)
