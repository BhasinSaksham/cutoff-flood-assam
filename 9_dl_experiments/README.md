# DL experiments: loss ablation + uncertainty AUROC

New folder; no original project file was changed. Same data (Sen1Floods11, 252/89/90/15 hand-labelled chips), same model (U-Net, ResNet-34, ImageNet encoder), same training recipe as the team's step 4 notebook (50 epochs, AdamW 3e-4, cosine LR, batch 8, flips/rot90, best-validation checkpoint). **Only the loss changes.** 5 seeds per loss, so every number has a spread.

**Sanity check first:** re-scoring the team's 5 original models here gives exactly the published numbers (test ensemble IoU 0.6974, ECE 0.0220, Bolivia 0.6676).

---

## 1. Loss ablation: what does each loss term do?

$$\mathcal{L}_{BCE} = -\frac{1}{|V|}\sum_{i\in V}\big[y_i\log p_i + (1-y_i)\log(1-p_i)\big] \qquad
\mathcal{L}_{Dice} = 1-\frac{2\sum_{i\in V} p_i y_i + 1}{\sum_{i\in V} p_i + \sum_{i\in V} y_i + 1}$$

$V$ = valid pixels (label ≠ −1). Team's loss: $\mathcal{L} = \mathcal{L}_{BCE} + \mathcal{L}_{Dice}$.

**Single models, mean ± sd over 5 seeds, all trained on the same machine** (`outputs/ablation_single_model_table.csv`):

| Loss | Test IoU | Test recall | Test ECE | **Bolivia IoU** | **Bolivia recall** | Bolivia ECE |
|---|---|---|---|---|---|---|
| BCE only | 0.671 ± 0.012 | 0.772 | **0.015** | 0.621 ± 0.017 | 0.750 | **0.029** |
| Dice only | 0.683 ± 0.013 | 0.810 | 0.043 | 0.618 ± 0.014 | 0.769 | 0.070 |
| **BCE + Dice** | 0.679 ± 0.013 | 0.805 | 0.027 | **0.656 ± 0.015** | **0.821** | 0.038 |
| *BCE + Dice, team's Kaggle run* | *0.689 ± 0.005* | *0.794* | *0.027* | *0.639 ± 0.056* | *0.785* | *0.041* |

Significance (Welch t-test, 5 vs 5 seeds; `outputs/ablation_significance.csv`):

| Comparison | Result | p |
|---|---|---|
| BCE+Dice vs BCE, **test IoU** | 0.679 vs 0.671, **not significant** | 0.34 |
| BCE+Dice vs BCE, test recall | 0.805 vs 0.772 | **0.01** |
| BCE+Dice vs BCE, **Bolivia IoU** | 0.656 vs 0.621 | **0.009** |
| BCE+Dice vs Dice, **Bolivia IoU** | 0.656 vs 0.618 | **0.003** |
| BCE+Dice vs Dice, test ECE | 0.027 vs 0.043 | **< 0.001** |
| Team's Kaggle run vs same-machine retrain, test IoU | 0.689 vs 0.679, not significant | 0.15 |

![Loss ablation](figures/loss_ablation.png)

**What it means (plain language):**
- On the **familiar test data**, the loss choice barely changes accuracy. Differences are within seed-to-seed noise.
- Adding Dice **does find more water** (recall +3 points), which was the team's intention.
- The real gain is on the **unseen country (Bolivia)**: BCE+Dice beats both single losses by about 3.5 IoU points, and this is statistically significant. That matters because Assam is also "unseen".
- **Price:** Dice makes probabilities less honest (higher ECE). Dice alone is the worst. BCE alone is the best calibrated.
- **Bottom line:** BCE + Dice is the best balance. BCE keeps calibration reasonable; Dice adds recall and transfer.

---

## 2. Does the uncertainty point at the mistakes?

**Setup.** For every test pixel: *error* = the ensemble's answer ≠ the expert label. Then we ask how well each uncertainty score separates wrong pixels from right ones:
- spread $\sigma=\mathrm{std}_k(p_k)$
- predictive entropy $H(\bar p)$
- mutual information $H(\bar p)-\frac15\sum_k H(p_k)$
- a single model's own entropy $H(p_0)$

**AUROC** = chance that a random wrong pixel is more uncertain than a random correct one (0.5 random, 1.0 perfect).

**Team's models (BCE+Dice):**

| | Test | Bolivia |
|---|---|---|
| Ensemble spread (std) | **0.883** | **0.925** |
| Ensemble entropy | **0.891** | **0.931** |
| Single model's own entropy | 0.884 | 0.923 |
| Chip-level rank correlation (uncertainty vs error rate) | 0.71 | 0.90 |

**Dropping the most uncertain pixels** (risk–coverage, test):

| Pixels kept | 100% | 95% | 90% | 80% |
|---|---|---|---|---|
| IoU on kept pixels (ensemble entropy) | 0.697 | 0.778 | 0.827 | 0.860 |
| Error rate | 4.4% | 2.6% | 1.7% | 1.0% |
| Random dropping (control) | 0.697 | 0.697 | 0.697 | 0.697 |

![Uncertainty](figures/uncertainty_auroc_and_risk_coverage_bce_dice_team.png)

**Across losses** (`outputs/uncertainty_auroc_all_losses.csv`):

| AUROC | Single model's own confidence (test / Bolivia) | Ensemble spread (test / Bolivia) |
|---|---|---|
| BCE only | 0.865 / **0.745** | 0.858 / **0.913** |
| Dice only | **0.554 / 0.440** (useless) | **0.739 / 0.765** |
| BCE + Dice (team) | 0.884 / 0.923 | 0.883 / 0.925 |

**What it means:**
- **Yes, the uncertainty is meaningful.** It finds errors with AUROC about 0.89 (test) and 0.93 (unseen country). Ignoring the 10% least certain pixels raises IoU from 0.70 to 0.83.
- **Honest twist:** for the team's BCE+Dice models, one model's own confidence is almost as good as the ensemble's spread. The ensemble isn't needed to *find* errors there.
- **Where the ensemble really matters:** when single models become overconfident. Dice alone makes a single model's confidence useless (AUROC 0.44 on Bolivia, worse than random), and the ensemble spread rescues it (0.77). With BCE, a single model's confidence collapses on the unseen country (0.75) while the ensemble holds (0.91).
- The ensemble also gives **5 separate flood maps**, which is what the routing step needs to say "cut off in 3 of 5 maps".

---

## How to use this in the video (Innovations, 4 min)
1. **Loss change, with equations:** BCE → BCE + Dice. Show the table; the significant gain is on the unseen country (+3.5 IoU, p < 0.01). Be honest that in-distribution IoU doesn't change, and that calibration is worse.
2. **Uncertainty:** deep ensemble. Show the AUROC and risk–coverage figure. Make the claim "uncertainty finds 89–93% of the ranking of errors", and the twist about overconfident losses.
3. Then connect: those 5 maps feed the routing, which gives the 168k–508k range.

## Caveats
- 5 seeds per loss on a small dataset (90 test chips, 15 Bolivia chips). Bolivia results especially are based on few chips.
- Test-set IoUs are pixel-pooled (dataset-level), like the team's metric code.
- These experiments are on the benchmark, **not Assam**. They show the uncertainty is meaningful on labelled data, not that it's calibrated in Assam.

## Files
| Path | What |
|---|---|
| `scripts/common.py` | Data, model, losses, scoring (copied from the step 4 notebook; only the loss is switchable) |
| `scripts/train.py` | `python train.py bce|dice|bce_dice [seeds]` |
| `scripts/evaluate.py` | Scores every arm; saves per-chip probabilities |
| `scripts/uncertainty.py` | AUROC, risk–coverage, chip-level correlation, figures |
| `scripts/ablation_figure.py` | Significance tests and ablation figure |
| `models/bce/`, `models/dice/`, `models/bce_dice/` | 15 new trained models (98 MB each) + training histories |
| `outputs/*.csv` | All result tables |
| `outputs/probs_*.npz` | Saved test/Bolivia probabilities (for reruns without a GPU) |
| `figures/` | Ablation figure, uncertainty figures, example error-vs-uncertainty maps |
| `data/sen1floods11/` | Downloaded dataset (701 MB) |

Run order: `train.py` (each loss) → `evaluate.py` → `uncertainty.py <bce|dice|bce_dice_team|bce_dice_local>` → `ablation_figure.py`. Use a Python environment with PyTorch CUDA and `segmentation-models-pytorch`.
