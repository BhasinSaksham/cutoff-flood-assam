"""Evaluate every loss arm the same way as step 4: each seed at 0.5, the 5-model ensemble at 0.5, and the
ensemble at the threshold tuned on VALIDATION (0.20-0.70). Also saves test/bolivia ensemble probabilities
for the uncertainty study. Output: outputs/ablation_all.csv, outputs/ablation_summary.csv,
outputs/probs_<arm>_<split>.npz"""
import sys, os, json
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(__file__))
from common import *

ARMS = {"bce_dice (team's)": ORIGINAL_MODELS,
        "bce only": [EXP / f"models/bce/unet_seed{k}.pth" for k in SEEDS],
        "dice only": [EXP / f"models/dice/unet_seed{k}.pth" for k in SEEDS],
        "bce_dice (local retrain)": [EXP / f"models/bce_dice/unet_seed{k}.pth" for k in SEEDS]}
SLUG = {"bce_dice (team's)": "bce_dice_team", "bce only": "bce", "dice only": "dice", "bce_dice (local retrain)": "bce_dice_local"}
arms = sys.argv[1:] or list(ARMS)
data = load_all()
rows, summ = [], []
for arm in arms:
    paths = [p for p in ARMS[arm] if p.exists()]
    if len(paths) < len(ARMS[arm]):
        print("skip", arm, "only", len(paths), "models"); continue
    probs = {s: {} for s in ["valid", "test", "bolivia"]}
    for k, p in enumerate(paths):
        m = load_model(p)
        for s in probs:
            probs[s][k] = predict_probs(m, data[s][0])
        del m; torch.cuda.empty_cache()
    ens = {s: np.mean([v.astype(np.float32) for v in probs[s].values()], axis=0) for s in probs}
    thr = {round(float(t), 2): score(ens["valid"], data["valid"][1], t)["IoU"] for t in np.arange(0.20, 0.71, 0.05)}
    best = max(thr, key=thr.get)
    for s in probs:
        Y = data[s][1]
        single = [score(p, Y) for p in probs[s].values()]
        for k, sc in enumerate(single):
            rows.append({"arm": arm, "split": s, "model": f"seed {k}", "thr": 0.5, **sc})
        e05, eb = score(ens[s], Y), score(ens[s], Y, best)
        rows += [{"arm": arm, "split": s, "model": "ensemble", "thr": 0.5, **e05},
                 {"arm": arm, "split": s, "model": "ensemble", "thr": best, **eb}]
        ious = [x["IoU"] for x in single]
        summ.append({"loss": arm, "split": s, "single IoU mean": round(np.mean(ious), 4), "single IoU sd": round(np.std(ious, ddof=1), 4),
                     "single ECE mean": round(np.mean([x["ECE"] for x in single]), 4),
                     "ensemble IoU @0.5": e05["IoU"], "tuned thr": best, "ensemble IoU @tuned": eb["IoU"],
                     "ensemble Precision @tuned": eb["Precision"], "ensemble Recall @tuned": eb["Recall"],
                     "ensemble ECE": eb["ECE"]})
        if s != "valid":
            np.savez_compressed(EXP / f"outputs/probs_{SLUG[arm]}_{s}.npz",
                                members=np.stack([probs[s][k] for k in sorted(probs[s])]), Y=Y)
    print(pd.DataFrame([x for x in summ if x["loss"] == arm]).to_string(index=False), flush=True)

def merge(path, new, key):
    if os.path.exists(path):
        old = pd.read_csv(path); old = old[~old[key].isin({r[key] for r in new})]
        return pd.concat([old, pd.DataFrame(new)], ignore_index=True)
    return pd.DataFrame(new)
merge(EXP / "outputs/ablation_all.csv", rows, "arm").to_csv(EXP / "outputs/ablation_all.csv", index=False)
merge(EXP / "outputs/ablation_summary.csv", summ, "loss").to_csv(EXP / "outputs/ablation_summary.csv", index=False)
print("EVAL DONE")
