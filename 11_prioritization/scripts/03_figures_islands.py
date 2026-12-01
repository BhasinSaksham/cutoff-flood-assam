"""Figures for the islands / scores / tiers (step A). All saved to figures/."""
import numpy as np, pandas as pd, geopandas as gpd
from scipy.stats import spearmanr
from matplotlib.patches import FancyBboxPatch, Patch
from figstyle import *

nodes, edges, fac = load_network()
F = counted_facilities(fac); fn = np.unique(F.inode)
isl = gpd.read_file(OUT / "islands_priority.gpkg")
sq = gpd.read_file(OUT / "squares_priority.gpkg")
lst = pd.read_csv(OUT / "priority_list_for_authorities.csv")

# ---------- 1. How it works (pipeline explainer) ----------
fig, ax = plt.subplots(figsize=(16, 4.6)); ax.axis("off"); ax.set_xlim(0, 16); ax.set_ylim(0, 4.6)
steps = [("5 flood maps", ["one per U-Net", "model (step 6)"], "#DCEBFA"),
         ("Blocked roads", ["road closed if", ">20 % of its strip", "is flooded"], "#E8E8E8"),
         ("Cut-off squares", ["500 m squares", "with no road route", "to any of 205", "health facilities"], "#FDE3D6"),
         ("Islands", ["squares cut off", "by the same flooded", "roads = one place", "to help"], "#FBD3C4"),
         ("Score", ["p × (people", "+ children < 5", "+ over-60s)", "p = models", "agreeing / 5"], "#F7C0A8"),
         ("Tiers", ["ACT NOW /", "VERIFY FIRST /", "MONITOR", "from how many", "models agree"], "#F4A582"),
         ("Road plan", ["which flooded", "stretch to clear", "first: most people", "per metre"], "#D7F0E0")]
for i, (t, s, c) in enumerate(steps):
    x = 0.15 + i * 2.27
    ax.add_patch(FancyBboxPatch((x, 0.8), 1.95, 3.0, boxstyle="round,pad=0.05,rounding_size=0.15", fc=c, ec="#666"))
    ax.text(x + 0.975, 3.35, t, ha="center", va="center", fontsize=13, weight="bold")
    ax.text(x + 0.975, 2.05, chr(10).join(s), ha="center", va="center", fontsize=10.5, linespacing=1.4)
    if i < len(steps) - 1:
        ax.annotate("", xy=(x + 2.25, 2.3), xytext=(x + 1.98, 2.3), arrowprops=dict(arrowstyle="-|>", color="#333", lw=1.6))
ax.text(0.15 + 1 * 2.27, 0.35, "already done in steps 6–8", fontsize=10, color="#555")
ax.plot([0.15, 0.15 + 3 * 2.27 - 0.3], [0.62, 0.62], color="#999", lw=1)
ax.text(0.15 + 4.5 * 2.27, 0.35, "new: prioritization", fontsize=10, color="#B03A00", weight="bold")
ax.plot([0.15 + 3 * 2.27, 15.85], [0.62, 0.62], color="#B03A00", lw=1.5)
ax.set_title("From flood maps to a priority list for the authorities", loc="left")
plt.savefig(FIG / "01_how_prioritization_works.png", bbox_inches="tight"); plt.close()

# ---------- 2. Why "expected people" (toy example) ----------
fig, axs = plt.subplots(1, 2, figsize=(12, 4.3))
v = pd.DataFrame({"village": ["Village A", "Village B"], "people": [3000, 2000], "models": [1, 5]})
v["expected"] = v.people * v.models / 5
axs[0].bar(v.village, v.people, color=["#9AA89A", "#C62828"])
axs[0].set_title("Ranking by head-count only"); axs[0].set_ylabel("people")
for i, r in v.iterrows(): axs[0].text(i, r.people + 60, f"{r.people:,} people\n{r.models} of 5 models say cut off", ha="center", fontsize=10)
axs[1].bar(v.village, v.expected, color=["#9AA89A", "#C62828"])
axs[1].set_title("Ranking by expected people cut off"); axs[1].set_ylabel("people × (models agreeing / 5)")
for i, r in v.iterrows(): axs[1].text(i, r.expected + 60, f"{r.people:,} × {r.models}/5 = {r.expected:,.0f}", ha="center", fontsize=10)
for a in axs: a.set_ylim(0, 3700)
fig.suptitle("Why we weight by certainty: B is very likely cut off, A probably is not → B first", x=0.01, ha="left", weight="bold")
plt.tight_layout(); plt.savefig(FIG / "02_why_expected_people.png", bbox_inches="tight"); plt.close()

# ---------- 3. Map: islands by tier ----------
fig, ax = plt.subplots(figsize=(13, 10))
basemap(ax, nodes, edges, facilities=fn)
for t in sorted(TIER_COL, reverse=True):
    isl[isl.tier == t].plot(ax=ax, color=TIER_COL[t], lw=0, zorder=4)
top = isl[isl.tier == "1 ACT NOW"].nsmallest(10, "rank_in_tier")
for _, r in top.iterrows():
    ax.annotate(f"{int(r.rank_in_tier)}", (r.x, r.y), xytext=(r.x + 2500, r.y + 2500), fontsize=10, weight="bold",
                bbox=dict(boxstyle="circle,pad=0.25", fc="white", ec=TIER_COL["1 ACT NOW"]), zorder=8,
                arrowprops=dict(arrowstyle="-", color=TIER_COL["1 ACT NOW"]))
scalebar(ax)
ax.legend(handles=[Patch(color=TIER_COL[t], label=TIER_TXT[t]) for t in TIER_COL] + legend_handles(), loc="upper left", fontsize=9.5, framealpha=0.95)
ax.set_title("Cut-off islands by action tier  (numbers = top 10 'Act now' islands)", loc="left")
plt.savefig(FIG / "03_map_islands_by_tier.png", bbox_inches="tight"); plt.close()

# ---------- 4. Top 20 islands (overall rank by priority score) ----------
t20 = lst.nsmallest(20, "rank_overall").iloc[::-1]
fig, ax = plt.subplots(figsize=(13, 8.5))
ax.barh(range(len(t20)), t20.priority_score, color=[TIER_COL[t] for t in t20.tier])
ax.set_yticks(range(len(t20)), [f"#{r.rank_overall}  {r.label}  ({r.district})" for r in t20.itertuples()], fontsize=10)
for i, r in enumerate(t20.itertuples()):
    ax.text(r.priority_score + 80, i, f"{int(r.people):,} people · {r.models_agree_avg:g}/5 models · {int(r.under5 + r.over60):,} children<5 & over-60s",
            va="center", fontsize=9)
ax.set_xlabel("priority score = expected people cut off, children under 5 and over-60s counted twice")
ax.set_xlim(0, t20.priority_score.max() * 1.75)
ax.legend(handles=[Patch(color=TIER_COL[t], label=TIER_TXT[t]) for t in TIER_COL], loc="lower right")
ax.set_title("The 20 highest-priority cut-off islands", loc="left")
plt.savefig(FIG / "04_top20_islands.png", bbox_inches="tight"); plt.close()

# ---------- 5. Tier summary by district ----------
s = lst.groupby(["district", "tier"]).people.sum().unstack().fillna(0)[list(TIER_COL)]
n = lst.groupby(["district", "tier"]).size().unstack().fillna(0)[list(TIER_COL)]
fig, axs = plt.subplots(1, 2, figsize=(14, 4.8))
for ax, d, lab in [(axs[0], s / 1000, "people (thousands)"), (axs[1], n, "number of islands")]:
    left = np.zeros(len(d))
    for t in TIER_COL:
        ax.barh(d.index, d[t], left=left, color=TIER_COL[t], label=TIER_TXT[t])
        for i, (l, w) in enumerate(zip(left, d[t])):
            if w > d.values.sum(1).max() * 0.06: ax.text(l + w / 2, i, f"{w:,.0f}", ha="center", va="center", color="white", weight="bold")
        left += d[t].values
    ax.set_xlabel(lab)
axs[0].set_title("How many people in each tier", loc="left"); axs[1].set_title("How many places (islands) in each tier", loc="left")
h_, l_ = axs[1].get_legend_handles_labels()
fig.legend(h_, l_, loc="lower center", ncol=3, fontsize=10, bbox_to_anchor=(0.5, -0.06))
plt.tight_layout(); plt.savefig(FIG / "05_tiers_by_district.png", bbox_inches="tight"); plt.close()

# ---------- 6. Does the ranking depend on the exact formula? ----------
g = sq[sq.island >= 0].groupby("island")
alt = pd.DataFrame({"head-count only": g.people.sum(),
                    "expected people\n(× certainty)": g.expected_people.sum(),
                    "OUR SCORE\n(+ vulnerable ×2)": g.priority_score.sum(),
                    "+ remoteness\n(× normal km / 10)": (sq.priority_score * (1 + sq.normal_route_km.fillna(0) / 10)).groupby(sq.island).sum()[g.people.sum().index],
                    "vulnerable ×3": (sq.p_cutoff * (sq.people + 2 * sq.vulnerable)).groupby(sq.island).sum()[g.people.sum().index]})
alt = alt[alt.iloc[:, 0] >= 50]                       # places with at least 50 people
rho = alt.rank(ascending=False).corr(method="spearman")
top = {c: set(alt[c].nlargest(20).index) for c in alt}
ov = pd.DataFrame({a: {b: len(top[a] & top[b]) for b in alt} for a in alt})
fig, axs = plt.subplots(1, 2, figsize=(15, 5.6))
for ax, m, title, fmt in [(axs[0], rho, "Rank agreement (Spearman ρ, 1 = identical order)", "{:.2f}"),
                          (axs[1], ov, "Same places in the top 20? (out of 20)", "{:.0f}")]:
    ax.imshow(m.values, cmap="Greens", vmin=m.values.min() * 0.9, vmax=m.values.max())
    ax.set_xticks(range(len(m)), [c.replace(chr(10), " ") for c in m.columns], fontsize=8.5, rotation=30, ha="right"); ax.set_yticks(range(len(m)), m.index, fontsize=8.5)
    for i in range(len(m)):
        for j in range(len(m)): ax.text(j, i, fmt.format(m.values[i, j]), ha="center", va="center", fontsize=10)
    ax.set_title(title, loc="left", fontsize=11.5)
fig.suptitle(f"Once certainty is included, the exact weights barely change the order (islands with ≥ 50 people, n = {len(alt)})", x=0.01, ha="left", weight="bold")
plt.tight_layout(); plt.savefig(FIG / "06_ranking_robustness.png", bbox_inches="tight"); plt.close()
rho.round(3).to_csv(OUT / "ranking_robustness_spearman.csv"); ov.to_csv(OUT / "ranking_robustness_top20_overlap.csv")

# ---------- 7. Action sheet (table image for slides) ----------
a = lst[lst.tier == "1 ACT NOW"].nsmallest(15, "rank_in_tier")
cells = [[int(r.rank_in_tier), r.label, r.district, f"{int(r.people):,}", f"{int(r.under5):,}", f"{int(r.over60):,}",
          r.nearest_facility_normal_day[:28], f"{r.normal_route_km:g}", f"{r.lat:.4f}, {r.lon:.4f}"] for r in a.itertuples()]
fig, ax = plt.subplots(figsize=(16, 6.2)); ax.axis("off")
tb = ax.table(cellText=cells, colLabels=["#", "Place (nearest named village)", "District", "People", "Children <5", "Over 60",
                                         "Usual health facility", "Usual route km", "Location (lat, lon)"],
              loc="center", cellLoc="left", colLoc="left")
tb.auto_set_font_size(False); tb.set_fontsize(10); tb.scale(1, 1.55)
for (i, j), c in tb.get_celld().items():
    c.set_edgecolor("#ddd")
    if i == 0: c.set_facecolor("#C62828"); c.get_text().set_color("white"); c.get_text().set_weight("bold")
    elif i % 2 == 0: c.set_facecolor("#FBEAEA")
tb.auto_set_column_width(list(range(9)))
ax.set_title("ACT NOW: the 15 largest places cut off from health care in all 5 flood maps (29 July 2026)", loc="left")
plt.savefig(FIG / "07_action_sheet_act_now_top15.png", bbox_inches="tight"); plt.close()
print("island figures saved")
