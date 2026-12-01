# CUTOFF road sensitivity audit

## What we measured

This audit covers 26 selected 1 km squares in Upper Assam. It compares the 29 July model water map and the cleaned 17-to-29 July new-flood map with the AI-assisted visual water marks. The visual marks cover visible water, including water present before the flood. The comparison measures disagreement between maps.

The five-model majority is at least three votes. Flood votes come from the existing cleaned flood output. A model-only pixel is a pixel marked as water or new flood by the model whose visual label is dry. Unmarked areas within completed tiles count as dry according to the marking protocol. Pixels marked unsure are tracked separately.

Published run inputs used here

- cutoff_labels_visual.gpkg and tiles.gpkg
- water29_bits.tif, flood_bits.tif, flood_count.tif and prob_post_mean.tif
- cutoff_network.zip, network.gpkg, strips layer. The archive records a 20 m road strip width and an OpenStreetMap snapshot dated 12 November 2026.

Everything is aligned on the EPSG:32646 10 m grid. A pixel is included in a road strip if its centre falls inside the strip. Area totals count the union of all non-bridge strips, so overlapping strips contribute a pixel once. Bridge-only strips are excluded. The water probability raster's NoData mask defines the valid scene pixels.

## Findings

- Of 67,646 pixels marked water by the majority and dry by the visual layer, 30,003 (44%) remained in the cleaned majority new-flood mask.
- In the non-bridge road strips, 882 distinct pixels were flagged as new flood by at least one model, 475 by a majority, and 253 by all five.
- Of the 475 majority new-flood road-strip pixels, the visual layer marked 437 dry, 36 water, and 2 unsure. The three largest tile contributions to the 437 were tiles 10 (101), 12 (89), and 22 (65).
- The road rule scenario examined the 126 non-bridge network edge IDs whose strips overlapped at least one of the 437 pixels. A strip was flagged if new flood covered more than 20% of its valid pixel centres. With the majority mask, 106 of the 126 were flagged. Removing just the disputed pixels inside the marked tiles yielded 4 flagged edges, a change of 102 flags. The full strip around each selected edge was evaluated, including portions outside the marked squares. Unsure pixels were kept in the scenario.

The results apply to this targeted set of tiles and network edges. The alternative mask is a scenario for testing sensitivity to the disagreement. Neither scenario provides observations of road conditions, and the calculation does not estimate changes in village access or affected population.

## Files

- cutoff_road_overlap_26_tiles.csv gives the pixel counts per tile and for the full sample. Each grid cell is 100 square metres.
- cutoff_road_status_scenario.csv gives the before and after counts for each of the 126 intersecting edge IDs. Multiple edge strips can share pixels, so edge counts and union pixel totals measure different things. A blockage flag of 1 means more than 20% of the valid strip pixels are marked as new flood in that scenario.
