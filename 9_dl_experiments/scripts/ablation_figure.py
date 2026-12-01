"""Loss-ablation figure and significance tests (Welch t-test on the 5 single-seed scores per loss).
Fair comparison = the three arms trained on the SAME machine (bce only, dice only, bce_dice local retrain).
The team's original Kaggle run of bce_dice is shown separately as a run-to-run reference."""
import pandas as pd, numpy as np
from scipy.stats import ttest_ind
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
EXP = __import__("pathlib").Path(__file__).resolve().parents[1]   # the 9_dl_experiments folder
a = pd.read_csv(EXP / "outputs/ablation_all.csv")
a = a[a.arm != "bce_dice (local retrain, 3 seeds)"]
single = a[a.model.str.startswith("seed")]
arms = ["bce only", "dice only", "bce_dice (local retrain)", "bce_dice (team's)"]
rows = []
for split in ["test", "bolivia"]:
    for x, y in [("bce_dice (local retrain)", "bce only"), ("bce_dice (local retrain)", "dice only"),
                 ("dice only", "bce only"), ("bce_dice (team's)", "bce_dice (local retrain)")]:
        gx, gy = single[(single.arm == x) & (single.split == split)], single[(single.arm == y) & (single.split == split)]
        for metric in ["IoU", "Recall", "ECE"]:
            t, p = ttest_ind(gx[metric], gy[metric], equal_var=False)
            rows.append({"split": split, "A": x, "B": y, "metric": metric, "A mean": round(gx[metric].mean(), 4),
                         "B mean": round(gy[metric].mean(), 4), "p (Welch, 5 vs 5 seeds)": round(p, 4)})
st = pd.DataFrame(rows); st.to_csv(EXP / "outputs/ablation_significance.csv", index=False); print(st.to_string(index=False))

tab = (single.groupby(["arm", "split"])[["IoU", "Precision", "Recall", "ECE"]].agg(["mean", "std"]).round(4))
tab.to_csv(EXP / "outputs/ablation_single_model_table.csv"); print(tab)

fig, axs = plt.subplots(1, 3, figsize=(18, 5))
cols = {"bce only": "#7A8FA6", "dice only": "#E8A33D", "bce_dice (local retrain)": "#2F6EA6", "bce_dice (team's)": "#A9C6E8"}
for j, (metric, title) in enumerate([("IoU", "Water IoU (single models, mean ± sd of 5 seeds)"),
                                     ("Recall", "Recall"), ("ECE", "Calibration error ECE (lower = more honest)")]):
    ax = axs[j]
    for i, split in enumerate(["test", "bolivia"]):
        for k, arm in enumerate(arms):
            g = single[(single.arm == arm) & (single.split == split)][metric]
            ax.bar(i + (k - 1.5) * 0.2, g.mean(), 0.2, yerr=g.std(ddof=1), color=cols[arm], capsize=3,
                   hatch="//" if "team" in arm else None, label=arm + (" – Kaggle run" if "team" in arm else " – same machine") if i == 0 else None)
    ax.set_xticks([0, 1], ["test (90 chips)", "Bolivia (unseen country)"]); ax.set_title(title, fontsize=11)
    if metric == "IoU": ax.set_ylim(0.55, 0.72)
    if metric == "Recall": ax.set_ylim(0.6, 0.9)
axs[0].legend(fontsize=8)
plt.tight_layout(); plt.savefig(EXP / "figures/loss_ablation.png", dpi=110); plt.close()
print("figure saved")
