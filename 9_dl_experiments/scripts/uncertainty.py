"""Does the ensemble's uncertainty point at its own mistakes?

For every valid pixel of the test (and Bolivia) set:
  error  = the ensemble's water/dry answer (mean probability > 0.35) disagrees with the expert label
  scores = how uncertain we are, measured four ways:
     ensemble std     sigma   = std of the 5 member probabilities (spread between models)
     predictive entropy H(p_mean) = -p log p - (1-p) log(1-p) of the averaged probability
     mutual information MI     = H(p_mean) - mean_k H(p_k)   (the part that comes from model disagreement)
     single-model entropy H(p_0)  (baseline: one model's own confidence; scored against ITS OWN errors at 0.5)
AUROC = probability that a random wrong pixel is more uncertain than a random correct one (0.5 random, 1 perfect).
Risk-coverage: drop the X% most uncertain pixels; how good is the rest?
Output: outputs/uncertainty_auroc_{arm}.csv, outputs/risk_coverage_{arm}.csv, outputs/chip_level_{arm}.csv, figures/*.png
"""
import sys, os
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve
from scipy.stats import spearmanr
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
EXP = __import__("pathlib").Path(__file__).resolve().parents[1]   # the 9_dl_experiments folder
THR = 0.35
arm = sys.argv[1] if len(sys.argv) > 1 else "bce_dice"

def H(p):
    p = np.clip(p, 1e-6, 1 - 1e-6); return -(p * np.log(p) + (1 - p) * np.log(1 - p))

def iou(pred, y):
    tp = (pred & y).sum(); return tp / max((pred | y).sum(), 1)

auc_rows, rc_rows, chip_rows, curves = [], [], [], {}
for split in ["test", "bolivia"]:
    z = np.load(EXP / f"outputs/probs_{arm}_{split}.npz")
    P, Y = z["members"].astype(np.float32), z["Y"]           # P: (5, chips, 512, 512)
    valid = Y != -1
    pm = P.mean(0); sd = P.std(0)
    ent = H(pm); mi = ent - H(P).mean(0); ent0 = H(P[0])
    truth = (Y == 1)
    err = ((pm > THR) != truth)
    err0 = ((P[0] > 0.5) != truth)
    v = valid.ravel()
    e, e0 = err.ravel()[v], err0.ravel()[v]
    measures = {"ensemble std (spread)": (sd, e), "ensemble predictive entropy": (ent, e),
                "ensemble mutual information": (mi, e), "single model entropy (seed 0)": (ent0, e0)}
    for name, (u, target) in measures.items():
        uu = u.ravel()[v]
        auc_rows.append({"split": split, "uncertainty measure": name, "AUROC (finds errors)": round(roc_auc_score(target, uu), 4),
                         "error rate": round(float(target.mean()), 4), "pixels": int(len(target))})
        if split == "test":
            fpr, tpr, _ = roc_curve(target[::20], uu[::20]); curves[name] = (fpr, tpr, auc_rows[-1]["AUROC (finds errors)"])
    # risk-coverage: keep the most certain fraction of pixels
    t, pr = truth.ravel()[v], (pm > THR).ravel()[v]
    order = {"ensemble std (spread)": np.argsort(sd.ravel()[v], kind="stable"),
             "ensemble predictive entropy": np.argsort(ent.ravel()[v], kind="stable"),
             "random (no uncertainty)": np.random.default_rng(0).permutation(len(t))}
    for name, o in order.items():
        for cov in [1.0, 0.99, 0.97, 0.95, 0.9, 0.85, 0.8, 0.7, 0.6, 0.5]:
            keep = o[: int(cov * len(o))]
            rc_rows.append({"split": split, "ranking": name, "coverage": cov,
                            "IoU on kept pixels": round(float(iou(pr[keep], t[keep])), 4),
                            "error rate on kept pixels": round(float((pr[keep] != t[keep]).mean()), 5)})
    # chip level: are the chips the model gets wrong also the uncertain ones?
    for i in range(len(Y)):
        m = valid[i]
        if m.sum() < 1000: continue
        chip_rows.append({"split": split, "chip": i, "mean std": float(sd[i][m].mean()),
                          "error rate": float(err[i][m].mean()), "water share": float(truth[i][m].mean())})
    if split == "test":
        # example maps: three chips with the most errors
        ch = pd.DataFrame([c for c in chip_rows if c["split"] == "test"]).sort_values("error rate", ascending=False).chip.values[:3]
        fig, axs = plt.subplots(3, 4, figsize=(14, 10.5))
        for r, i in enumerate(ch):
            axs[r, 0].imshow(np.where(valid[i], truth[i], np.nan), cmap="Blues", vmin=0, vmax=1); axs[r, 0].set_title("expert label (water = blue)")
            axs[r, 1].imshow(pm[i], cmap="Blues", vmin=0, vmax=1); axs[r, 1].set_title("ensemble water probability")
            axs[r, 2].imshow(np.where(valid[i], err[i], np.nan), cmap="Reds", vmin=0, vmax=1); axs[r, 2].set_title("ensemble ERRORS (red)")
            axs[r, 3].imshow(sd[i], cmap="magma", vmin=0, vmax=0.3); axs[r, 3].set_title("ensemble UNCERTAINTY (std)")
            for a in axs[r]: a.set_xticks([]); a.set_yticks([])
        plt.tight_layout(); plt.savefig(EXP / f"figures/uncertainty_vs_errors_examples_{arm}.png", dpi=90); plt.close()

auc = pd.DataFrame(auc_rows); rc = pd.DataFrame(rc_rows); chips = pd.DataFrame(chip_rows)
auc.to_csv(EXP / f"outputs/uncertainty_auroc_{arm}.csv", index=False); rc.to_csv(EXP / f"outputs/risk_coverage_{arm}.csv", index=False)
chips.to_csv(EXP / f"outputs/chip_level_{arm}.csv", index=False)
print(auc.to_string(index=False))
print(rc[(rc.split == "test") & rc.coverage.isin([1.0, 0.95, 0.9, 0.8])].to_string(index=False))
for s in ["test", "bolivia"]:
    c = chips[chips.split == s]; r, p = spearmanr(c["mean std"], c["error rate"])
    print(f"{s}: chip-level Spearman(mean uncertainty, error rate) = {r:.3f} (p={p:.1e}, {len(c)} chips)")

fig, axs = plt.subplots(1, 2, figsize=(13, 5.5))
for name, (fpr, tpr, a) in curves.items():
    axs[0].plot(fpr, tpr, label=f"{name} (AUROC {a:.3f})")
axs[0].plot([0, 1], [0, 1], "k--", label="random (0.5)"); axs[0].set_xlabel("false alarm rate"); axs[0].set_ylabel("share of errors caught")
axs[0].set_title("Does uncertainty find the errors? (test set)"); axs[0].legend(fontsize=9)
t = rc[rc.split == "test"]
for name, g in t.groupby("ranking"):
    axs[1].plot(g.coverage * 100, g["IoU on kept pixels"], "o-", label=name)
axs[1].invert_xaxis(); axs[1].set_xlabel("% of pixels kept (most certain first)"); axs[1].set_ylabel("water IoU on kept pixels")
axs[1].set_title("Dropping the most uncertain pixels (test set)"); axs[1].legend(fontsize=9)
plt.tight_layout(); plt.savefig(EXP / f"figures/uncertainty_auroc_and_risk_coverage_{arm}.png", dpi=110); plt.close()
print("UNCERTAINTY DONE")
