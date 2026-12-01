# Prioritization: who should get help first?

**What this folder is:** a new step after step 8. Step 8 says *which* 500 m squares are cut off from health care. This step turns that into **a ranked action list for the authorities**:
1. **which places** to help first (and how sure we are), and
2. **which flooded road stretch** to reopen first (or bridge with a boat or ferry crossing) to reconnect the most people.

No original project file was changed. Everything reads the step 7/8 outputs and writes only inside `11_prioritization/`. The script **re-checks that it reproduces step 8 exactly** (all 17,899 squares, and the 314,899 headline).

![How it works](figures/01_how_prioritization_works.png)

---

## The short answer

| | Result |
|---|---|
| Cut-off places ("islands") found | **1,568**, covering 507,722 people (cut off in at least 1 of the 5 flood maps) |
| 🔴 **ACT NOW** (≥ 4.5 of 5 maps agree) | **581 islands, 163,002 people** (25,777 children under 5 and over-60s) |
| 🟠 **VERIFY FIRST** (2.5–4.5 of 5) | **496 islands, 189,612 people**. Phone the village or fly a drone before sending a team. |
| ⚪ **MONITOR** (< 2.5 of 5) | **491 islands, 155,108 people** |
| Biggest ACT NOW places | ~11.7 km from Dimaugaon, Sivasagar (9,378 people); Teok, Jorhat (8,564) |
| **Road plan: first 10 stretches** | **300 m of flooded road → 45,415 people reconnected** |
| Road plan: first 20 stretches | 624 m → 64,913 people (21% of everyone cut off) |
| Same budget, naive plan ("biggest island first") | needs **2.85 km** of road for 87,545 people. Ours reaches 112,479 people with **2.9 km**. |
| How fragile are the cut-offs? | **21% of cut-off people are separated from care by < 50 m of flooded road**; median 160 m |

---

## Step 1: Group squares into "islands"

A 500 m square is too small to act on. **Neighbouring squares that are cut off by the same flooded roads** form one island: a connected piece of the road network that contains no health facility. One boat, one medical camp, or one road repair serves the whole island.

- Islands come from the **majority road map** (a road is closed if ≥ 3 of 5 models flood it), the same as the step 8 headline.
- Squares cut off in only 1–2 of the 5 maps are grouped the same way, using the map where a road is closed if *any* model floods it. They become **MONITOR** islands.
- Each island is named after the **nearest OpenStreetMap village** (or "~x km from …" if none is within 3 km). Latitude and longitude are always given.

## Step 2: Score each island

$$\text{priority score} = \sum_{\text{squares } i \text{ in island}} p_i \times (\text{people}_i + \text{children under 5}_i + \text{over-60s}_i)$$

- $p_i$ = **certainty** = (number of the 5 flood maps in which square *i* is cut off) / 5. This comes directly from our deep-learning ensemble.
- **People** = WorldPop, the same as step 8.
- **Children under 5 and over-60s** (the people who most urgently need care) are **counted twice**. Their shares come from Meta / CIESIN's 30 m demographic maps (High Resolution Settlement Layer) and are applied to the WorldPop count. In this area: 8.2% are under 5 and 7.6% are over 60.

**Why multiply by certainty?** 2,000 people cut off in 5 of 5 maps should come before 3,000 people cut off in only 1 of 5 maps:

![Why expected people](figures/02_why_expected_people.png)

## Step 3: Tiers (how sure are we?)

The tier is set by the **people-weighted average certainty** of the island:

| Tier | Rule | What the authority does |
|---|---|---|
| 🔴 ACT NOW | ≥ 0.9 (≈ all 5 maps agree) | Send a boat or medical team |
| 🟠 VERIFY FIRST | 0.5–0.9 | Check first: phone the village head, or fly a drone |
| ⚪ MONITOR | < 0.5 | Watch the next satellite pass |

Within each tier, islands are ordered by priority score.

![Islands by tier](figures/03_map_islands_by_tier.png)
![Top 20](figures/04_top20_islands.png)
![Tiers by district](figures/05_tiers_by_district.png)

**Action sheet for the authorities** (full list: `outputs/priority_list_for_authorities.csv`):
![Action sheet](figures/07_action_sheet_act_now_top15.png)

### Does the ranking depend on the exact formula?
Once certainty is included, **hardly at all**. Adding the vulnerable-people weight, tripling it, or adding remoteness keeps the order almost identical (Spearman ρ = 0.98–1.00; 18–20 of the top 20 stay the same). The one thing that *does* change the order is **certainty**: head-count alone vs our score gives ρ = 0.77, and only 15 of the top 20 are the same.

**Honest note:** the vulnerable-people weight barely matters here because the share of children and elderly is nearly the same everywhere (≈ 8% each). It would matter more if we had data on, say, pregnancies or dialysis patients.

![Ranking robustness](figures/06_ranking_robustness.png)

---

## Step 4: Which flooded road to reopen first?

**Method (greedy, repeated):**
1. On the majority road map, give every road a cost of **metres of flooded road** (dry road ≈ 0).
2. One shortest-path search from all 205 facilities finds, for every island, **the fewest flooded metres between it and care**, and exactly which stretch that is.
3. Reopen the stretch with the best **priority score per flooded metre**. Then recompute who is reconnected (one stretch can free several islands at once) and repeat 60 times.

"Reopen" means anything that restores passage: pumps, sandbags, a temporary bridge, or a boat or ferry crossing point.

![Curve](figures/08_road_reopening_curve.png)
![Roads to reopen first](figures/09_map_roads_to_reopen_first.png)

| # | Flooded metres | Near | People reconnected |
|---|---|---|---|
| 1 | 7 m | Disangpani (Charaideo) | 8,280 |
| 2 | 18 m | Potiagaon (Jorhat) | 8,234 |
| 3 | 3 m | Rowriya (Jorhat) | 3,255 |
| 4 | 10 m | Sivasagar | 2,260 |
| 5 | 80 m | Dimaugaon (Sivasagar), frees the #1 ACT NOW island | 9,737 |

Full list with road names, types and coordinates: `outputs/road_reopening_plan.csv`.

![Close-up first road](figures/11_closeup_first_road_to_reopen.png)
![Close-up top island](figures/12_closeup_top_priority_island.png)

### An important finding: many cut-offs hang on very short stretches
![Fragility](figures/10_how_much_flooded_road_separates_islands.png)

21% of cut-off people are separated from care by **less than 50 m** of flooded road. This cuts both ways:
- **Good news for the authorities:** these are quick wins. A few sandbags or a short boat crossing reconnect thousands.
- **A warning for us:** a 7 m stretch is only a few pixels of the 10 m flood map. If those pixels are wrong (rice paddy, a radar artefact), the whole island flips. That is exactly why the tiers matter, and why VERIFY FIRST places should be checked before resources are committed. It is also the strongest argument for the ensemble: a single model would present these as certain.

---

## Interactive map
`outputs/priority_map.html` opens in any browser. You can switch between street map and satellite photo, turn tiers on and off, click an island for its details (people, children, elderly, usual facility, rank), and click a numbered road stretch for its details. Good for the video: zoom from the whole area into one island.

## Files

| Path | What |
|---|---|
| `scripts/00_fetch_context.py` | Downloads Meta demographic maps (30 m) and OSM village names for the study box |
| `scripts/01_islands_and_scores.py` | Re-checks step 8, builds islands, vulnerable counts, scores, tiers |
| `scripts/02_road_reopening.py` | Greedy road-reopening plan + naive comparison |
| `scripts/03_figures_islands.py`, `04_figures_roads.py` | All PNG figures |
| `scripts/05_interactive_map.py` | Interactive HTML map |
| `outputs/priority_list_for_authorities.csv` | **The action list**: tier, rank, place, district, people, certainty, children, elderly, usual facility, coordinates |
| `outputs/islands_priority.gpkg`, `squares_priority.gpkg` | Same as maps (open in QGIS) |
| `outputs/road_reopening_plan.csv`, `road_reopening_stretches.gpkg` | Road plan (table + exact road segments) |
| `outputs/tier_summary_by_district.csv` | People and islands per tier and district |
| `outputs/ranking_robustness_*.csv`, `island_flooded_metres_to_care.csv` | Data behind figures 6 and 10 |
| `figures/01…12_*.png` | All figures |

Run order: `00` → `01` → `02` → `03` → `04` → `05` (from `scripts/`). Total run time is about 5 minutes on a laptop; no GPU is needed.

## Caveats
- It uses the **original** flood map (the 314,899 headline). The rice-field-corrected map (`8_paddy_correction`) could be swapped in the same way.
- **Facilities** are the 205 counted in step 8. Some are small or specialised clinics (an ENT clinic appears as a "usual facility"), so "reachable" does not always mean "reachable to a hospital".
- **Names are approximate.** OSM has only 510 named places in the box, so many islands are labelled "~x km from …". The coordinates are exact.
- The road plan assumes reopening one stretch is equally easy everywhere. In reality, depth and current matter, and we know neither.
- Everything is for one date (29 July 2026). A second satellite pass would show which islands stay cut off longest. That would be the next factor to add.
