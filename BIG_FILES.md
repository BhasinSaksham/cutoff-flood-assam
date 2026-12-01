# Big files (stored in the GitHub Release, not in the code)

GitHub refuses files over 100 MB, so these files are attached to the Release **[big-files-v1](https://github.com/BhasinSaksham/cutoff-flood-assam/releases/tag/big-files-v1)**.

**Get them all automatically:** `python get_big_files.py` (or `python get_big_files.py <word>` for only the files whose path contains that word, e.g. `models`, `4_input_data`).

Downloading by hand? Each file on the Release page is named after its place in the repo with `/` written as `__`. Example: `4_input_data__s1_pre_20260717.tif` goes in `4_input_data/s1_pre_20260717.tif`.

**Total: 52 files, 8.0 GB**

| Put it here | Size | What it is |
|---|---|---|
| `4_input_data/aux_jrc_hand.tif` | 59 MB | Permanent-water map + height above nearest stream |
| `4_input_data/s1_post_20260729.tif` | 406 MB | Radar image DURING the flood (29 Jul 2026) |
| `4_input_data/s1_pre_20260717.tif` | 406 MB | Radar image of the area BEFORE the flood (17 Jul 2026) |
| `5_outputs/step4_trained_models/models/unet_seed0.pth` | 93 MB | Trained water-detector model (team ensemble member) |
| `5_outputs/step4_trained_models/models/unet_seed1.pth` | 93 MB | Trained water-detector model (team ensemble member) |
| `5_outputs/step4_trained_models/models/unet_seed2.pth` | 93 MB | Trained water-detector model (team ensemble member) |
| `5_outputs/step4_trained_models/models/unet_seed3.pth` | 93 MB | Trained water-detector model (team ensemble member) |
| `5_outputs/step4_trained_models/models/unet_seed4.pth` | 93 MB | Trained water-detector model (team ensemble member) |
| `5_outputs/step6_flood_maps/prob_post_mean.tif` | 47 MB | Assam water-probability / uncertainty map (5-model ensemble) |
| `5_outputs/step6_flood_maps/prob_post_std.tif` | 51 MB | Assam water-probability / uncertainty map (5-model ensemble) |
| `5_outputs/step6_flood_maps/prob_pre_mean.tif` | 46 MB | Assam water-probability / uncertainty map (5-model ensemble) |
| `5_outputs/step7_road_network/network.gpkg` | 295 MB | Road network of the study area (OpenStreetMap) |
| `8_paddy_correction/inputs_past_radar/s1rtc_20220707.tif` | 403 MB | Past-year radar image used for the rice-field check |
| `8_paddy_correction/inputs_past_radar/s1rtc_20220719.tif` | 403 MB | Past-year radar image used for the rice-field check |
| `8_paddy_correction/inputs_past_radar/s1rtc_20230714.tif` | 404 MB | Past-year radar image used for the rice-field check |
| `8_paddy_correction/inputs_past_radar/s1rtc_20230726.tif` | 404 MB | Past-year radar image used for the rice-field check |
| `8_paddy_correction/inputs_past_radar/s1rtc_20250715.tif` | 403 MB | Past-year radar image used for the rice-field check |
| `8_paddy_correction/inputs_past_radar/s1rtc_20250727.tif` | 404 MB | Past-year radar image used for the rice-field check |
| `8_paddy_correction/inputs_past_radar/s1rtc_20260717.tif` | 404 MB | Past-year radar image used for the rice-field check |
| `8_paddy_correction/inputs_past_radar/s1rtc_20260729.tif` | 404 MB | Past-year radar image used for the rice-field check |
| `8_paddy_correction/outputs/pred/prob_mean_s1rtc_20220707.tif` | 40 MB | Model water probability for a past-year date (rice-field check) |
| `8_paddy_correction/outputs/pred/prob_mean_s1rtc_20220719.tif` | 42 MB | Model water probability for a past-year date (rice-field check) |
| `8_paddy_correction/outputs/pred/prob_mean_s1rtc_20230714.tif` | 48 MB | Model water probability for a past-year date (rice-field check) |
| `8_paddy_correction/outputs/pred/prob_mean_s1rtc_20230726.tif` | 44 MB | Model water probability for a past-year date (rice-field check) |
| `8_paddy_correction/outputs/pred/prob_mean_s1rtc_20250715.tif` | 39 MB | Model water probability for a past-year date (rice-field check) |
| `8_paddy_correction/outputs/pred/prob_mean_s1rtc_20250727.tif` | 39 MB | Model water probability for a past-year date (rice-field check) |
| `8_paddy_correction/outputs/pred/prob_mean_s1rtc_20260717.tif` | 48 MB | Model water probability for a past-year date (rice-field check) |
| `8_paddy_correction/outputs/pred/prob_mean_s1rtc_20260729.tif` | 49 MB | Model water probability for a past-year date (rice-field check) |
| `9_dl_experiments/models/bce/unet_seed0.pth` | 93 MB | Model from the loss experiment (bce loss) |
| `9_dl_experiments/models/bce/unet_seed1.pth` | 93 MB | Model from the loss experiment (bce loss) |
| `9_dl_experiments/models/bce/unet_seed2.pth` | 93 MB | Model from the loss experiment (bce loss) |
| `9_dl_experiments/models/bce/unet_seed3.pth` | 93 MB | Model from the loss experiment (bce loss) |
| `9_dl_experiments/models/bce/unet_seed4.pth` | 93 MB | Model from the loss experiment (bce loss) |
| `9_dl_experiments/models/bce_dice/unet_seed0.pth` | 93 MB | Model from the loss experiment (bce_dice loss) |
| `9_dl_experiments/models/bce_dice/unet_seed1.pth` | 93 MB | Model from the loss experiment (bce_dice loss) |
| `9_dl_experiments/models/bce_dice/unet_seed2.pth` | 93 MB | Model from the loss experiment (bce_dice loss) |
| `9_dl_experiments/models/bce_dice/unet_seed3.pth` | 93 MB | Model from the loss experiment (bce_dice loss) |
| `9_dl_experiments/models/bce_dice/unet_seed4.pth` | 93 MB | Model from the loss experiment (bce_dice loss) |
| `9_dl_experiments/models/dice/unet_seed0.pth` | 93 MB | Model from the loss experiment (dice loss) |
| `9_dl_experiments/models/dice/unet_seed1.pth` | 93 MB | Model from the loss experiment (dice loss) |
| `9_dl_experiments/models/dice/unet_seed2.pth` | 93 MB | Model from the loss experiment (dice loss) |
| `9_dl_experiments/models/dice/unet_seed3.pth` | 93 MB | Model from the loss experiment (dice loss) |
| `9_dl_experiments/models/dice/unet_seed4.pth` | 93 MB | Model from the loss experiment (dice loss) |
| `9_dl_experiments/outputs/probs_bce_bolivia.npz` | 27 MB | Saved model predictions for the uncertainty experiment |
| `9_dl_experiments/outputs/probs_bce_dice_local_bolivia.npz` | 27 MB | Saved model predictions for the uncertainty experiment |
| `9_dl_experiments/outputs/probs_bce_dice_local_test.npz` | 160 MB | Saved model predictions for the uncertainty experiment |
| `9_dl_experiments/outputs/probs_bce_dice_team_bolivia.npz` | 27 MB | Saved model predictions for the uncertainty experiment |
| `9_dl_experiments/outputs/probs_bce_dice_team_test.npz` | 160 MB | Saved model predictions for the uncertainty experiment |
| `9_dl_experiments/outputs/probs_bce_test.npz` | 162 MB | Saved model predictions for the uncertainty experiment |
| `9_dl_experiments/outputs/probs_dice_bolivia.npz` | 21 MB | Saved model predictions for the uncertainty experiment |
| `9_dl_experiments/outputs/probs_dice_test.npz` | 130 MB | Saved model predictions for the uncertainty experiment |
| `9_dl_experiments/data.zip` | 698 MB | Sen1Floods11 benchmark images + expert labels (unzips into 9_dl_experiments/data/) |
