# ADME_ML — Project Wiki

Durable aggregate memory for this repo. Survives context compaction. Aggregate-only (no SMILES / compound IDs / per-compound values).

> **2026-10-19 cleanup.** The user deleted 157 old paths (about 44 GB); see "Repo cleanup done" at the end.
> Many older sections name code or folders that no longer exist. Their findings and numbers stay valid.
> Deleted tracked code is in git history (`git checkout d1cf116 -- <path>`); deleted untracked files are gone.

---

## Solubility cleaning sweep — thermo-only augmentation wins (2026-07-20, `python/solubility_cleaning_sweep.py`)

9 cleaning strategies for the public solubility augmentation, single-task RF, internal test FIXED
(cleaning touches public train only). Ranked by **R²_det** (coeff. of determination — calibration-sensitive;
squared-Pearson r² is affine-invariant and was masking everything). Verified leakage-free by a workflow
(0 internal↔public InChIKey twins, id-disjoint, NaN-free; asserts added). Output: `output/predictions_runs_solsweep/`.
**CV (calibrated) result:** thermo-only family beats all full-public strategies despite 6× fewer rows (18k vs 105k):
S7_combo R²det 0.727 / S9_thermo_pruned 0.720 / S2_thermo 0.711 vs contaminated baseline S0 0.652 (+0.075), RMSE_log 0.623 vs 0.703.
Thermo fixes calibration: bias ≈0 (vs −0.05..−0.08 full-public) and R²det_RAW +0.52..0.54 (vs ≈0). **Matching assay
type (internal is thermodynamic; 82.5% of public was kinetic) beats data volume** — the dominant lever. Physical-clip /
IQR / dedup alone barely move CV (kinetic majority remains); dedup slightly hurts (blends thermo+kinetic twins).
**pearson_r² is FLAT ~0.73 across all 9** → confirms selection must use R²_det, not Pearson. **Winner: S2 (plain thermo) promoted** (S9/S7 within noise; S2 has best raw calibration + ~0 bias, simplest).
Caveat: TEMPORAL arm is negative R²_det for all 9 (newest-30% is tiny + 55% floor-censored → no model beats the mean there);
CV is the decision basis.
**PROMOTED to pipeline (2026-07-21):** `SOL_PUBLIC_TYPES: [thermodynamic_experimental]` + `SOL_MAX_LOG10_UM: 6.0` clip +
`SOL_DROP_ORIGINS: []` knob (=[PHYS,AQUA] reproduces S9) in config; `build_solubility_features.py` applies clip+blocklist.
Rebuilt `public_solubility.parquet` 106k→**17,877 thermo-clean** rows (DS preserved; contaminated backup at
`public_solubility.contaminated_bak.parquet`). `run_RF` now pulls 17,877 public. **NOT yet redeployed** (MLTrail re-register)
nor chemprop-rerun on clean data — those are the follow-ups. NOTE: `run_RF`'s summary reports Pearson r² (blind to the
gain); the calibration lift shows only in the sweep's R²_det.

## ADME cleaning sweep — thermo-only approach generalized to the other 6 endpoints (2026-07-21, `python/adme_cleaning_sweep.py`)

Same design as the solubility sweep, for logd/hlm/mlm/rlm/mdck/ppb (caco2 excluded; solubility done). Public comes as
3 source classes per endpoint: **EXP** (experimental — TDC/Biogen), **NVS** (Novartis-NIBR predicted), **ADM** (ADMETlab
predicted). Cleaning touches public only; internal test FIXED; RF single-task temporal+CV; ranked by R²_det. Config knobs
under `ADME_CLEAN_SWEEP` (predicted_cap 40k for tractability, per-endpoint phys ranges, winsor/iqr). Strategies S0_all_raw /
S1_all_phys / S2_exp_only / S3_drop_adm / S4_best_combo / S5_internal_only (degenerate ones auto-aliased per endpoint).

**Source audit (modelling-space medians; `output/predictions_runs_admesweep/adme_source_audit.csv`)** — the dominant
lever is again assay/source matching, not value-clipping (physical clip triggers on only 5 rows total; **0 InChIKey leakage**
anywhere):
| ep | internal | EXP | NVS | ADM | note |
|----|---------|-----|-----|-----|------|
| logd | 3.10 | 2.36 | 2.84 | 3.26 | well-aligned (identity) — augmentation should help |
| hlm | 1.29 | **1.32** | 2.01 | – | EXP matches internal; NVS biased +0.7 |
| mlm | 1.40 | – | 2.34 | – | no experimental; NVS biased +0.94 |
| rlm | 1.07 | 2.06 | 2.39 | – | only **39 internal**; both sources biased +1.0–1.3 |
| mdck | −0.62 | – | 1.31 | 1.01 | no experimental; both predicted biased +1.6–1.9 (wrong assay variant) |
| ppb | −1.95 | −1.30 | −1.40 | −1.15 | our bRo5 bind more; all public shifted ~+0.6 |

Predicted public (NVS/ADM) carries a systematic upward bias vs our bRo5 internal (higher clearance-stable / lower Papp /
higher binding); experimental (esp. hlm) is far better calibrated. Hypotheses: mdck & mlm (predicted-only, badly shifted)
may prefer **internal-only** on R²_det (challenges current `mdck:[NVS]` deploy); hlm should prefer EXP; logd benefits from
augmentation. **DONE (2026-07-21)** → `output/predictions_runs_admesweep/adme_cleaning_sweep.csv`. Best strategy per endpoint, CV
R²_det (prev unswept = deployed all-source augmented):
| ep | prev R²det | swept R²det | winner → policy |
|----|-----------|-------------|-----------------|
| logd | 0.766 | 0.801 | internal-only (drop all public) |
| hlm  | 0.380 | 0.538 | internal-only (drop EXP+NVS) |
| mlm  | 0.455 | 0.610 | internal-only (drop NVS; no EXP exists) |
| rlm  | −0.149 | 0.234 | **experimental-only** (Biogen; drop NVS) |
| mdck | 0.088 | 0.479 | internal-only (drop NVS; both predicted shifted) |
| ppb  | 0.385 | 0.481 | **experimental-only** (drop NVS+ADM) |
(solubility handled by SOL_* thermo switch: 0.652→0.711.) **Every endpoint improved.** Verdict: **predicted public
(NVS/ADM) hurts every endpoint** (calibration-blind Pearson r² hid it — e.g. rlm prev Pearson 0.324 masked R²det −0.149);
augmentation only earns its keep with matched experimental (rlm's 39-cmpd internal, ppb) or assay-matched (solubility thermo).
The public-only→internal transfer arm confirms public alone transfers worse than internal everywhere (e.g. logd 0.59 vs
internal-CV 0.80). caco2 added later (CV: 0.262→**0.733** internal-only; predicted sources hurt it too). CV winners: solubility/rlm/ppb→[EXP],
logd/hlm/mlm/mdck/caco2→internal-only.

## Temporal validation + CV↔temporal reconciliation (2026-07-21, `python/temporal_eval.py`)

The single-cut newest-30% split is degenerate (newest-block variance collapses → R²det explodes). Replaced with **rolling-origin
(expanding-window) CV, disjoint next-block tests, predictions pooled over the newest 50%** — each compound scored once by a
past-only model; headline = **RMSE + bias (+ bootstrap CI)** since R²det stays degenerate on small/censored blocks. Arms per
endpoint: `previous_deployed` (config policy) vs `internal_only` vs `experimental`([EXP])/`predicted`. Also a fraction-sensitivity
curve and applicability-domain columns per pred_df. Global-vs-per-endpoint cut: chose per-endpoint percentiles (balanced blocks);
SRB id = registration-order proxy.

**Reconciled per-endpoint policy (CV winner vs temporal winner):** 6/8 agree.
| ep | CV R²det (prev→new) | temporal winner (RMSE) | reconciled |
|----|--------------------|------------------------|-----------|
| solubility | 0.652→0.711 | EXP-thermo 0.599 | **[EXP] thermo** ✓ |
| logd | 0.766→0.801 | all-source 0.778 (R²det 0.596, best temporal) | internal-only *(CONFLICT, low-conf; augment defensible)* |
| hlm | 0.380→0.538 | **EXP 0.528** (vs internal 0.643) | **[EXP]** *(FLIP: CV said internal-only)* |
| mlm | 0.455→0.610 | internal 0.605 | internal-only ✓ |
| rlm | −0.149→0.234 | EXP 0.608 (4/5 folds) | **[EXP]** ✓ |
| caco2 | 0.262→0.733 | internal 0.478 (R²det +0.55) | internal-only ✓ |
| mdck | 0.088→0.479 | internal 0.507 (R²det +0.20) | internal-only ✓ |
| ppb | 0.385→0.481 | EXP 0.428 | **[EXP]** ✓ |
**Two conflicts:** hlm flips to EXP (temporal is deployment-realistic; experimental clearly best out-of-time); logd ambiguous
(CV internal-only, temporal mild-augment — user's call). **Per-fold robustness is weak** (pooled winner wins only 2–4/5 folds;
only rlm 4/5 robust; logd/mlm/ppb 2/5 = toss-ups) → winners are directional. **Proposed `augmented_sources` (NOT yet wired,
awaiting confirmation esp. logd):** solubility/rlm/ppb/hlm → [EXP]; logd/mlm/caco2/mdck → []. Net: drop predicted NVS/ADM everywhere.

**Applicability domain — NN-distance predicts error (2026-07-21).** Per-compound `nn_tanimoto_dist` (1−max ECFP4 Tanimoto to
train) and `scaffold_novel` added to every temporal pred_df. Pooled over 652 newest-compound predictions (error standardized
per endpoint): **Spearman(NN-dist, |err|)=+0.34**, and mean standardized |err| rises monotonically 0.65 (dist≤0.3) → 1.31
(dist>0.7) — error ~doubles. **Novel scaffold |err| 0.89 vs known 0.51** (~75% worse). All 8 endpoints positive (strongest
mlm/solubility/logd; ppb flat, n=35). Explains the weak temporal metrics (newest blocks are 45–70% novel scaffolds) and gives a
deployable confidence gate: predictions within ~0.3 Tanimoto of train are ~2× more trustworthy than beyond 0.7.

## Temporal fraction-split RF-vs-Chemprop experiment (2026-07-21, `python/temporal_fractions_{rf,chemprop}.py`)

Overnight run to compare **RF single-task vs Chemprop multitask vs internal-only** on realistic temporal holdouts,
config `TEMPORAL_FRACTIONS`. Single-cut split per endpoint (train oldest 1−f, **test newest f**, by SRB id);
started with **f=0.3 (70/30)** only (full 3-way 0.4/0.3/0.2 deferred — the uncapped 273K NVS makes RF fits slow).
Chosen so we can pick a cut with real test spread (report `test_std`; e.g. caco2 newest-20% has std≈0 → R²det degenerate).

- **Arms** (config): RF `internal` + RF `augmented`; Chemprop `augmented` only for **sol,mdck (all8)** and **hlm,mlm,rlm (clearance)** — NOT logd/caco2/ppb. hlm & rlm run **both** EXP and EXP+NVS; mlm only NVS (no experimental MLM data). NVS is used by 6 endpoints (logd,hlm,mlm,rlm,mdck,ppb); solubility & caco2 use EXP only.
- **FULL public, NO cap** (the sweep's 40K cap was tractability-only; size experiment showed full ~2× temporal — see above). NVS=273,638, ADM=63,136.
- **Holdout = "virtual enumerated":** the target's newest-f internal compounds are removed from training ENTIRELY (all tasks); public rows whose InChIKey matches a test compound are dropped. Chemprop runs **per target endpoint** (only that endpoint's test held out) so its per-endpoint train matches RF single-task; multitask aux tasks stay internal-only.
- **Wide multitask:** predicted sources (NVS/ADM) keep ALL their covered-endpoint columns (real cross-task transfer); experimental (EXP) is single-endpoint. RF single-task uses target column only.
- **Custom Novartis-column cluster arms** (`python/build_novartis_clusters.py` → `tf_novartis_<name>.parquet`): internal target + specific Novartis pred columns as auxiliary tasks. **mdck_perm** = mdck + [LE-MDCKv2/v1 LogPapp, Caco-2 LogPapp, MDCK-MDR1 LogER, logPAMPA]; **ppb_fu** = ppb + [LogFu Rat/Human/Mouse/Dog/Monkey, HPLC LogFu HSA, LogFubrain, LogFumic, Direct NIBR LogP/LogD7.4]. (ppb has no grouping arm — cluster only.)
- **Chemprop arms vs RF:** LMs drop the EXP-only chemprop arm (RF keeps both); chemprop hlm/rlm = EXP+NVS, mlm = NVS. Config `endpoints[*].cp_arms` / `cp_clusters` separate from RF `augmented`.
- **Fast model (config `chemprop_hp`/`chemprop_epochs`):** hand-picked config {depth 3, msg-hidden 300, ffn 2×300, dropout 0.1464, agg sum}, 30 epochs, **ensemble=1**. (2026-07-22: tried HPO trial 0 [depth3/hidden300/ffn3×1200/dropout0.0727/agg norm] but it lost to hand-picked on these small temporal blocks — worse RMSE+R²det on 9/12 arms — so reverted. Beefy best remains trial 21 depth6/hidden1800 if accuracy>compute.)
- **Descriptors precomputed ONCE:** `tf_ds_cache.parquet` (440,061 smiles × 200 `DS_` RDKit2DNormalized) reused from the built parquets + internal; fed via chemprop `--descriptors-columns` (verified byte-identical to on-the-fly `v1_rdkit_2d_normalized`), so no per-run descriptastorus recompute of the 273K public rows.
- **Output:** `output/predictions_runs_temporal_fractions/<ep>/f30/{rf_internal,rf_<srcs>,cp_<srcs>,cp_<cluster>}.parquet` — pred_dfs (compound/real_y/pred_y MODELLING space + nn_tanimoto_dist/scaffold_novel vs INTERNAL train), loadable by `endpoint_metrics_table`.

## Per-endpoint summary-metrics tables in the notebook (2026-07-21, `vignettes/Summary_results.ipynb` cell "## Summary metrics")

`endpoint_metrics_table(pred_dict, endpoint)` (defined in the solubility summary cell, reused by all 8 sections) renders one
HTML row per prediction arm: `source` (provider), regression (R²det, R²pears-squared, RMSE, N), `n_train`, and the full
classification set (Accuracy/PPV/NPV/F1±/MCC) at `CUTOFFS[endpoint]` with the endpoint's convention sign. **Best per column =
bold cyan, worst = orange, scored WITHIN each block separately** (so the best temporal arm is visible even though temporal
values run lower than CV); CV arms sorted above a double rule, temporal arms below, each block sorted by R²det desc. The table
is emitted from the (merged) load cell — `<ep>_summary = endpoint_metrics_table(pred_<ep>, '<ep>')` appended after the loader. Exact
duplicate metric rows collapse into one label (e.g. `internal_cv = cv_internal (winner)`); the `cv_winner` alias is folded in and
marked. `n_train` + `source` come from **`python/adme_train_counts.py`** → `output/train_counts.csv` (counts only, no fits):
n_train = internal + cleaned-public pool (CV: all internal + per-strategy n_public matching the sweep logs; temporal: oldest-90%
window + pooled public capped at 40000, as temporal_eval does). Providers (aggregate origins): logd=AstraZeneca, hlm/ppb=Biogen+AZ,
rlm=Biogen, caco2=Wang(TDC), solubility=PharmaBench/ChEMBL/Biogen(+); NVS=Novartis-NIBR, ADM=ADMETlab (both predicted).

## Data-quality audit — public value distributions vs internal (2026-07-20)

Prompted by a raw-units RF run giving RMSE ~317,000 µM for solubility. Audited every source's value
distribution per endpoint (aggregate percentiles only). Findings:
- **solubility EXP is contaminated**: log10 max 8.63 → 4.26e8 µM = **426 mol/L** (impossible; water ~55 mol/L).
  **777 rows (0.73%) > 1 mol/L**, 98 > 10 mol/L. Sits 4+ log-units past internal max (4.25) → contaminates even
  the log model; blows up raw training. Likely a `harmonize_sol.py` µg/mL→µM unit bug (bad/missing MW) on a subset.
- **internal solubility is 55% floor-censored** at log10 0.19 (≈1.56 µM, detection limit) → solubility R²/RMSE inherently limited.
- **predicted-source (Novartis) tail outliers, physically implausible**: rlm max 76,600 µL/min/mg (p99.9 1,630),
  caco2 max 9,290 ×1e-6 cm/s (p99.9 153, realistic Papp ≲200), mdck max 880. Clip pseudo-labels before augmenting.
- **distribution shifts (not unit bugs)**: mdck NVS median 20.6 vs internal 0.24 (~85× higher; mdck augments NVS-only);
  ppb internal tightly bound (raw 1–19% unbound, median 1.1%) vs public spanning 0–100% → explains ppb transfer R²≈0.
- **clean**: logd (identity, all sources consistent), hlm, mlm.
Recommended (NOT yet applied): drop/clip solubility EXP >~log10 6 + fix harmonizer; clip NVS pseudo-labels to physical
ranges (CLint ≲5000, Papp ≲200); reconsider mdck NVS-only; flag solubility censoring. Applies to the MAIN analysis, not just raw.
Takeaway: modelling in raw units surfaced contamination that log space was masking (see the modelling-space metrics section below).

## Current objective

Train a public-data ML model to predict **thermodynamic solubility** of in-house compounds (PROTACs / molecular glues, bRo5).
- **In-house target:** `data/20260625_thermoSol.csv` — thermodynamic solubility in μM, range ~1.5 → 21,000 μM (4+ orders of magnitude → model in log space). Censored `< X` values parsed to float in `vignettes/Main.ipynb`.
- **Feature/compound reference:** `data/protacdb2.0_zinc_chembl_dataset.csv` (ProtacDB 2.0 + ZINC + ChEMBL, with predicted ADME columns — clearance, LogFu, LogP/D, permeability, CYP; **no solubility column**).
- **Strategy (2026-06-25):** pretrain on curated thermodynamic small-molecule sets → fine-tune on in-house μM data. Multi-task option using Biogen-Fang ADME endpoints.

## Sharing slides / files with the laptop (reverse SSH tunnel) — 2026-07-20

The cluster (`dl`, 192.168.146.108) has **no mount** to the user's Windows Desktop; VS Code Remote-SSH
is just a terminal channel. File transfer to the laptop rides a **reverse SSH tunnel** (same mechanism
MS_ML documents for Dropbox-over-SSH).

- **Laptop is WSL2 behind Windows NAT.** The user opens the tunnel from a **WSL terminal** (VS Code's
  *Windows* ssh client won't reach WSL's sshd, so a dedicated side-session is required; keep it open):
  `ssh -R 2222:localhost:22 -N gtamo@192.168.146.108`
- **Then from the cluster**, `localhost:2222` reaches back to the laptop (key-auth, BatchMode works):
  `scp -P 2222 -o BatchMode=yes -o StrictHostKeyChecking=accept-new <file> gtamo@localhost:/mnt/c/Users/gtamo/Desktop/GT/Claude_ppt/`
  WSL `/mnt/c` = Windows `C:`, so this lands in `C:\Users\gtamo\Desktop\GT\Claude_ppt\` (default drop dir).
  `mkdir -p` the dest first; verify with `ssh -p 2222 gtamo@localhost 'ls -la <dest>'`.
- **If port 2222 refuses** → the tunnel isn't up; ask the user to (re)open the WSL side-session.
- **Privacy:** only transfer aggregate/non-sensitive artifacts (slides of counts, metrics, source names —
  never SMILES/structures/per-compound values). Slides are built to `output/ppt/`
  (`python python/make_datasets_slide.py`, python-pptx in the `ML` env). Verified live 2026-07-20.

## Unit tests for the systematic runners (`tests/`, 2026-07-20)

**SUPERSEDED 2026-10-19:** the cleanup deleted both runners, and both test files are deleted too.
For the current suite, see "Test suite under unittest" at the end.

`unittest` (stdlib — no pytest dep, mirrors MS_ML). Run in env `ML` from repo root:
`python -m unittest discover -s tests` (**22 tests, ~57s**, 1 skipped). `tests/_adme_fixture.py` builds a
~1K-compound **LOCAL subset** of the real cache into a temp dir (first-batch parquet slice, values never
printed) and points each runner's module globals (`CACHE`/`FEATDIR`/`output_dir`) at it — no production
output touched; temp dirs auto-cleaned.
- **`test_rf_systematic.py`** (14): features load (4269), `internal_ep` labels; **no-leakage** for all 3
  arms — temporal (train∩test=∅, test⊆newest-30%), CV (OOF = internal only, public never scored, each
  internal cmpd predicted once), public-only (train/test compound-disjoint); **MLTrail** register→predict
  (3/3 public SMILES non-null, records unit/features_type), predict invariant to row/col order + extra
  columns, **idempotent re-registration** (same id, new version); **source policy** (config override
  filtered to available; solubility excludes predicted ADM even when present — poisoning guard);
  **modelling_unit** transform→label contract (identity/log10/logit_pct); **CV determinism** (same seed).
- **`test_chemprop_systematic.py`** (8): chemprop temporal test == RF temporal test (bit-identical);
  `build_combined`/`build_public_only`/CV-fold leakage; all-8 target columns present even for source-less
  endpoints; split determinism; eval+scoring via a **mocked chemprop CLI** (perfect preds → r²≈1, OOF
  parquet written) incl. the endpoint-named vs `pred_i` column branch; MLTrail chemprop register→predict
  (mocked CLI, invalid SMILES→null). `TestRealTrain` (real 1-epoch CV) skipped unless `RUN_CHEMPROP=1`.
Chemprop training is never run in the fast suite — all leakage logic lives in the pure split builders.

## Metrics are computed in MODELLING space, not raw assay units — deliberate (2026-07-20)

Targets are transformed from raw CDD values before modelling (`python/extract_adme.py::_transform`):
**log10** for solubility/hlm/mlm/rlm/caco2/mdck, **logit** of fraction-unbound for ppb, **identity** for
logd. So `internal_targets.parquet`, training, predictions and all reported R²/RMSE live in log/logit
space. Checked whether recomputing R² in RAW units changes model selection (best model per endpoint,
temporal): logd unchanged (identity, sanity ✓); clearance/ppb move ≤0.04; **caco2 +0.19 (→0.94), mdck
+0.17 (→0.61)** and the argmax flips for caco2 (RF int→aug) and mdck (CP all8→RF int). These flips are
**leverage artifacts** — raw-space Pearson r² is dominated by a few high-Papp compounds (mdck's CP:all8
has Spearman only 0.149 yet raw r²≈0.61). Spearman (rank-invariant) doesn't change. **Decision: keep
selection + reported metrics in modelling space; back-transform ONLY the delivered predictions** to raw
units for chemists (`vignettes` MLTrail-predict cell inverts per `ADME_ENDPOINTS[ep]['transform']`:
log10→10**p, logit→100/(1+10**-p), identity→p).

## ADME_build_ML.py — notebook↔module port (2026-08-20, in progress)

**★ FIXED (2026-09-07) — `build_MF_features` now SPLITS the cache: public cached, internal always recomputed.**
THE BUG (found 2026-09-04): the builder was an all-or-nothing cache keyed by the `date` filename argument. If
`<MF_features_all_path>/<date>_MF_features.parquet` existed it was `read_parquet`ed WHOLESALE, nothing was
recomputed, and NOTHING checked that its compound set still matched `df_all`. One matrix held internal AND
public together (369,138 compounds x 4,470 cols; 4,263 int8 + 206 double; 255 MB on disk, ~2.2 GB in memory).
So every internal compound added by a new CDD pull was absent from the matrix, and `_endpoint_ML`'s
`pd.merge(...).dropna()` is an INNER merge — those rows were dropped with NO warning. The only symptom was a
low `ML_data` row count.
THE FIX, per the user's own proposal ("a separate MF cache only for public data and recompute the one for
internal data"):
- PUBLIC block -> cached at `<date>_MF_features_<type>_public.parquet`. Public SMILES never change.
- INTERNAL block -> ALWAYS recomputed from `df_all`. A few hundred compounds, so it costs seconds.
- INCREMENTAL TOP-UP: a public compound the cache does not hold yet is computed alone and appended, so adding
  a public file never forces a 369k rebuild.
- LEGACY MIGRATION: when the public cache is absent but `<date>_MF_features.parquet` exists, the public rows
  are SLICED out of it and saved. This runs once and avoids recomputing the whole public block.
- COVERAGE ASSERTION: after assembly, every `df_all` compound must have features, so a silent drop is now a
  loud failure. A column-set mismatch between the cached public block and the fresh internal block also
  raises, instead of concatenating into NaN columns.
- `DATA._compute_MF(smi, type, n_jobs)` extracted, so both blocks share one code path.
Tests: `tests/test_mf_features.py`, 7/7 pass, with the real H237 block replaced by a counting stub — cold
start, warm start, a NEW INTERNAL compound picked up (the bug), a new public compound topped up, the legacy
derive, the column mismatch, and the unknown-type error. Suite: 36/36 pass.
CAUTION — STILL STALE: `python/run_chemprop_transfer.py:90` hardcodes the LEGACY
`output/features/20260824_MF_features.parquet` and LEFT-joins its `DS_` columns onto the internal targets, so
a new internal compound gets NaN descriptors there. That runner is the legacy CLI path; the notebook path is
fixed. Do not point it at the public cache — that file holds no internal row, so the join would return all
NaN. Fixing it needs an on-the-fly internal `DS_` compute in its own `DATA.load_internal`. MOOT as of 2026-09-07:
`run_chemprop_transfer.py` is SUPERSEDED (see below), so the stale join is no longer on any live path.

**DECISION (2026-09-07): `python/run_chemprop_transfer.py` is SUPERSEDED by `ADME_build_ML.py`.** Every
chemprop computation now runs through `DATA.build_ML_data_CP` + `OUTPUT.assess_predictions_cp`. The arms map
one to one: runner `transfer` -> `augmented_cv`, runner `scratch` -> `internal_cv`, runner `pretrain_only` ->
`ext_->_internal`. Cluster groupings (`mdck_perm`, `ppb_fu`) work in the module path too, and both paths now
pass `--pytorch-seed`, so the module path is strictly the better one.
MOVED 2026-09-07 (`git mv`, so the history follows): `python/run_chemprop_transfer.py` and
`run_cp_transfer.sh` both now live in **`archive/`**. Every usage path inside them was updated, and both carry
a SUPERSEDED header naming the module path that replaced them. Nothing imports either, so no code broke; the
wrapper still `cd`s to the repo root, so `bash archive/run_cp_transfer.sh` would still reproduce the recorded
grouping sweep. KEPT UNTOUCHED: everything under `output/predictions_runs_chemprop_transfer/` and
`output/chemprop_models/transfer_pretrain/` (the checkpoints `assess_predictions_cp` reuses). The last of those holds
`summary_transfer.csv`, which is the PROVENANCE for every grouping number in the champion table and for the
relatedness law — deleting it would orphan those wiki claims.
**UPDATE 2026-10-19 (cleanup):** `archive/` is deleted (git history keeps it). Of
`output/predictions_runs_chemprop_transfer/`, only `summary_transfer.csv` remains (notebook cell `9fb460e4`
reads it). `transfer_pretrain/` keeps its 7 groupings; only the 3 `*_smoke` leftovers are gone.
ONE CAPABILITY GAP: the runner scored several groupings PER ENDPOINT and keyed its summary by
(endpoint, arm, grouping). `assess_predictions_cp` stores `metrics_results_cp[<endpoint>]`, so two groupings
for one endpoint overwrite each other in memory; only the caller-chosen `outpath` separates them on disk.
A grouping sweep (needed for the deferred HPO-best re-run) wants the grouping in the key. Not changed yet.

**`OUTPUT.assess_all_endpoints_cp(data, params, endpoints, leak, n_splits, seed)` (2026-09-07)** — the
chemprop twin of `assess_all_endpoints`, so the 8-endpoint chemprop run is one call instead of a notebook
loop. Per endpoint: `build_ML_data_CP` then `assess_predictions_cp` -> one pickle at
`CHEMPROP_TRANSFER.cp_metrics_dir/<k>.pkl`, collecting into `self.metrics_results_cp`.
`n_splits`/`seed` pass through to `build_ML_data_CP` and matter only for an endpoint whose RF pickle is
absent. NEW CLI, beside the RF one: `python/ADME_build_ML.py --assess_CP_all_endpoints [--leak
exact|skeleton|none] [--endpoints a,b]`. CAUTION: 11 chemprop trainings per endpoint (1 pretrain + 5
transfer folds + 5 scratch folds), so run it detached; the pretrain is cached per GROUPING, so hlm/mlm/rlm
share one and solubility/logd share one — 6 pretrains for all 8 endpoints, not 8.
Test `test_assess_all_endpoints_cp_loops_and_collects` proves the loop collects both endpoints, writes one
pickle each, and reuses a shared grouping's pretrain (the stub argv shows ONE pretrain for two endpoints).
Suite: 37/37 pass.

**CONFIG KEY RENAME (2026-09-08): the two metrics directories are now ONE pair of top-level keys.**
`METRICS_PKL_DIR` and `CHEMPROP_TRANSFER.rf_metrics_dir` held the SAME path (`output/results/20260825_metrics`)
for two different reasons — the RF output directory, and the fold source chemprop reads. One value, two keys,
so a change to one would silently break the apples-to-apples fold link. Now:
- `METRICS_PKL_RF_DIR: 'output/results/20260825_metrics'` — where `assess_predictions` writes the 6 RF arms,
  AND the fold source `DATA._cp_folds` reads (the `fold` column of `<k>.pkl`).
- `METRICS_PKL_CP_DIR: 'output/results/20260907_metrics_cp'` — where `assess_predictions_cp` writes the 3
  chemprop arms (was `CHEMPROP_TRANSFER.cp_metrics_dir`).
`CHEMPROP_TRANSFER` no longer carries either directory. Updated: `python/ADME_build_ML.py` (17 references —
`_cp_folds`, `assess_all_endpoints`, `assess_all_endpoints_cp`, both CLI help strings, both done-prints),
6 notebook cells (the hardcoded `'output/results/20260825_metrics/'+k+'.pkl'` string is gone from cells 10,
13 and 26), and both chemprop test fixtures. `archive/run_chemprop_transfer.py` reads
`cfg['METRICS_PKL_RF_DIR']` into its own `self.rf_metrics_dir`, so the archived runner still loads.
Verified: `PARAMS` reports both new keys, the old `METRICS_PKL_DIR` attribute is gone, `CHEMPROP_TRANSFER`
holds neither directory, the RF directory still holds its 8 pickles, and no stale reference remains outside
`config_legacy_20260903.yaml`. Suite: 37/37 pass.

**SUPERSEDED, same day — see the LEAN CONFIG entry below: the user decided never to run
`run_RF_SingleTask_systematic.py` again, so the 5 keys only it read WERE removed. The reasoning below is kept
because it records which modules the removal breaks.**
**(earlier) DECISION (2026-09-08): `RF_SINGLETASK` stays in full, and `python/run_RF_SingleTask_systematic.py`
is not archived.** The question was whether the block could be deleted now that `ADME_build_ML.py` replaced the
systematic CLI. Two facts say no:
1. `champion` / `seed` / `n_jobs` are REQUIRED by the live path — `OUTPUT.__init__` does
   `self.cfg = params.RF_SINGLETASK` and `make_model` builds every RF arm, the deployed model and the webapp
   model from them. Deleting the block breaks `ADME_build_ML.py` at once.
2. `run_RF_SingleTask_systematic.py` is not only a CLI: it is a shared LIBRARY imported by SIX live modules —
   `python/adme_train_counts.py`, `python/raw_units_experiment.py`, `python/sanitize_solubility.py`,
   `python/temporal_eval.py`, `tests/test_rf_systematic.py`, `tests/test_chemprop_systematic.py`. Archiving it
   would break all six, unlike the chemprop runner, which nothing imported. So the 5 keys only it reads
   (`output_dir`, `features_type`, `register_mltrail`, `archive_public_in_trainset`, `augmented_sources`) stay
   too, and `cv_folds` is read by both cleaning sweeps.
WHAT WAS DONE instead — two config comments were WRONG and are corrected:
- the `RF_SINGLETASK` header named the old CLI as the consumer; it now says which keys the live path needs and
  which belong to the systematic runner.
- the `BEST_CHEMPROP_GROUPINGS` header claimed endpoint-grouping public rows come from
  `RF_SINGLETASK.augmented_sources`. TRUE for the archived runner, FALSE for `DATA.build_ML_data_CP`, which
  takes its public rows from the WIDE `df_all` — so the real source is `ENDPOINT_PUBLIC_FILES`.
Suite: 37/37 pass.

**Workaround today:** bump the stamp — `data.build_MF_features(params, type='H237', date='<new date>')` — which forces
a full recompute of all ~369k (descriptastorus block dominates, `n_jobs=32`); then update the hardcoded
`output/features/20260824_MF_features.parquet` path used by the chemprop cells/runner.
**Fix to implement (2 parts, both contained):** (1) **coverage assertion** — compare
`set(df_all.compound) - set(MF_features['all'].compound)` and warn/raise on a shortfall, turning silent data loss into
a visible message; (2) **incremental top-up** — featurize only the missing compounds and concat, since features are a
pure function of SMILES, making a new CDD pull a seconds-long operation instead of a full rebuild.
Deferred by user decision (2026-09-04) to keep focus on the chemprop port.

`python/ADME_build_ML.py` mirrors `MS_build_ML.py`: `PARAMS`/`DATA`/`OUTPUT` scaffold, runs standalone
(`--config`, `--overwrite`) AND callable from `vignettes/Multitask_adme_preds.ipynb` (`%autoreload 2`).
Section 0 ported: `params = PARAMS(cfg).load_params()` (+ uppercase-key shim), `data = DATA();
data.load_df_all(params)` -> `data.df_all` (326×102, cached `data/20260707_all_adme.csv`, overwrite re-pulls
CDD). Notebook keeps bare-name shims (`df_all`, `dfs`, `MF_features`, `ML_data` = the `data.*` objects).
Solubility analysis flow to port next: harmonize -> H237 features -> ML frame -> power-set transfer / CV /
temporal (internal vs Biogen-Fang augmented; regression + 15µM classification, log & raw).

**Per-endpoint eval flow internalized (2026-08-25).** `DATA`: `get_internal_public_sets(k, min_n=1000)` ->
`self.k/d/internal/pub/origins` (InChIKey leak-drop); `select_best_combo_and_update(params, k)` ->
`self.combo/pub_ids/int_ids/fold_ids/fold_ids_aug/train_temp_ids/test_temp_ids` (combo = `BEST_PUBLIC[k]`
origins present, else all); `transfer(combo, make_model, use_cuml)` -> one combo's ext->internal metrics.
New `OUTPUT(params)` owns the model machinery + results: `make_model(use_cuml, n_bins)`,
`predict_and_record(d, result_df, exp_name, ids, col_to_rm, use_cuml)`, `run_origin_powerset(data)` ->
`output.res_origin_powerset`, `assess_predictions(data, outpath)` -> `output.metrics_results[data.k]`
(6 arms: ext->internal, internal/augmented CV, internal/augmented temporal, ext->temp; compute-or-load
pickle at outpath). Notebook: `output = OUTPUT(params)` in the data cell; the **sol** section now calls these
methods (other 7 sections still inline until harmonized); the metrics HTML table still renders in the notebook
via `endpoint_metrics_table_from_dict(output.metrics_results[k], k)`.

**CLI + MF cleanup (2026-08-25).** `python python/ADME_build_ML.py --config … --assess_RF_all_endpoints`
[--endpoints a,b] [--min_n N] builds `df_all` + `MF_features['all']` then runs
`OUTPUT.assess_all_endpoints` -> one pickle per endpoint at config `METRICS_PKL_DIR`
(`output/results/20260825_metrics/`). Per-endpoint feature builders removed
(`build_MF_features_{solubility,logd,mdck}`, generic `_endpoint_MF`, and the alias) — features now come
only from `MF_features['all']` via `DATA._feats(k)` (falls back to 'all' when no per-endpoint matrix).
`get_<k>_data` and the whole-set `build_MF_features(params)` KEPT (`load_combine_dfs` calls `get_<k>_data`
to build `dfs[k]`). **Update (2026-08-25): `get_<k>_data` is now ALSO fully generic** — see below.

**Deploy to MLTrail (2026-08-26, `OUTPUT.deploy_endpoint` / `deploy_all_endpoints`, CLI `--deploy_RF_all_endpoints`).**
Fits the deployable RF for each endpoint on **internal + BEST_PUBLIC public** (all rows, no held-out fold) and
registers a **NEW** MLTrail model `adme_<k>_h237` (the H236 champions `adme_<k>` stay untouched). Config knobs in
`DEPLOY:` — `features_type: H237`, `experiment_suffix: _h237`. Confidence = **conf_recal**: the method runs the
**augmented CV** (`fold_ids_aug`, public in TRAIN only, `uq=True`), calibrates via `ML_Reg.calibrate_confidence_params`,
and stores `{rmse_cv, recal_a, recal_b, label_std}` **inside the model bundle artifact**
(`{model, feature_cols, endpoint, features, sources, n_train, transform, unit, calibration, sklearn_ver}`) — travels
atomically with the fitted estimator, versioned by MLTrail, read by the webapp in its one startup `joblib.load`. The
recal scalars are ALSO mirrored into the registry `metrics` dict so `registry.details()` exposes them without loading
the artifact. Features = **H237** (4469; `MF_features['all']`); MLTrail's built-in `H237` featurizer re-derives them at
predict time (**needs `descriptastorus` in the predict env — present in `ML`**). Run:
`python python/ADME_build_ML.py --config config/config.yaml --deploy_RF_all_endpoints [--endpoints a,b] [--dry_run]`.
Tests: `tests/test_deploy.py` (synthetic, fake registry — no vault write).
**MLTRAIL IDS PINNED IN CONFIG (2026-09-24).** New top-level `MLTRAIL_IDS: {rf: {ep: id}, chemprop:
{ep: id}}`. It is the single source of truth for which vault entry each endpoint uses, read by BOTH
`OUTPUT.vault_id` (which entry a deploy appends to) and `webapp/app.py` (which entry serves). Neither
scans the vault by `experiment_name` any more, so `registry.list()` order is no longer load-bearing.

- `null` = not deployed yet. The deploy falls back to a name lookup, creates the entry when there is
  none, then prints `> PIN THIS in config/config.yaml -> MLTRAIL_IDS.<fw>.<ep>: <id>` to paste back.
- A pin that carries a different `experiment_name` raises immediately in `vault_id`. Without that
  check a mispointed id would serve the wrong property under the right column header.
- `python python/ADME_build_ML.py --check_mltrail_ids` audits the pins: every pinned id must exist and
  carry the expected name; an `rf` id is required for all 9 (it is the confidence source), a `chemprop`
  id only where `webapp.value_model` says chemprop. Loads no data, exits 1 on a problem.
- Current state (2026-10-19): rf 20-27 + 36, chemprop 28-35 + **mdck_inh 46** (`adme_mdck_inh_cp`,
  created by the 2026-09-24 deploy, pinned 2026-10-19). `--check_mltrail_ids` exits 0, and the
  webapp binds RF 9/9 + chemprop 8 with no WARN (mdck_inh value now from `permeability_inh`).
- `webapp.extra_models[].model_id` already worked this way; `MLTRAIL_IDS` extends the pattern to the
  ADME endpoints.

**WEBAPP SERVER HANDOFF + HARDENING (2026-10-19, `docs/handoff.md`).** The handoff is written for the
engineer who moves the webapp to a company server. The code gaps it found were then closed, and the
result verified end to end against the live vault (3 public molecules, uvicorn started as in the unit):
- **Cross-user leak — FIXED.** The download routes used to read the process-global `_LAST_CSV` /
  `_LAST_BLOCKS`, so user B could download user A's last run. Now `/api/predict` stores each run under
  `secrets.token_urlsafe(16)` and returns that `run_id`; `/api/download_sdf` needs it (404 when
  unknown, absent or expired). Store: in memory, `webapp.run_ttl_min` 60, `webapp.max_runs` 50. The
  unused `GET /api/download` was removed (the CSV is built in the browser). Still one worker: the
  store is per process, so a second worker returns 404 (safe, but broken).
- **Vault path — config `MLTRAIL_VAULT: /data2/MLTrail_vault`.** The deploy (`OUTPUT.open_vault`) and
  the webapp (`_registry`) both open it from there, over MLTrail's `default_config()`. The webapp
  raises `FileNotFoundError` when `registry.json` is absent, which replaces MLTrail's silent fallback
  to a relative `data/registry.json` and an empty grid. `registry.json` stores ABSOLUTE model paths,
  so the server must mount the vault at that same path.
- **Strict startup — `webapp.strict_startup: true`.** The app refuses to start and names each missing
  model (`_missing_models`: every RF model, plus each chemprop model that `value_model` needs). The
  unit file needs `StartLimitBurst`, or systemd restarts it every 5 s forever.
- **Scripts path — `webapp.scripts_dir`** (default `~/Scripts`); the server clones
  `github.com/gtamo39/Scripts`. Importing `ML_Reg` also loads `Statistics_tools` (needs `dill`);
  `Rdkit_tools` loads lazily and the app never needs it.
- **chemprop temp folders — FIXED in the webapp.** Each call gets a `TemporaryDirectory` as `workdir`;
  8 chemprop predictions left `/tmp/cp_pred_*` at 177 before and after. The shared `ML_Reg` function
  still leaves its folder when a caller passes no `workdir`.
- **Pins:** `webapp/requirements.txt` (scikit-learn 1.8.0 + numpy 1.26.4 + joblib 1.5.3 exact: the RF
  models are pickles) and `webapp/requirements-chemprop.txt` (chemprop 2.2.4, torch 2.13.0, lightning
  2.6.5).
- The webapp needs no `output/`, `data/` or `python/`; every chemprop checkpoint resolves inside the
  vault. `--check_mltrail_ids` stays a training-box check, because `ADME_build_ML.py` loads the CDD
  Vault client at import.
- Tests: `tests/test_webapp.py` (unittest, 9 cases: run store, SDF export isolation, startup check);
  `tests/test_deploy.py` gained an `open_vault` case. 49 function-style tests pass plus the 9 unittest
  cases; the 11 `test_roundtrip_cells` failures predate this work (the mdck_inh filter column).

**CLAUDE.md aligned with MS_ML (2026-10-19).** Added "Write code the way I write it" (read
`/home/gtamo/Simplify/rules.md` before writing code) and the notebook-read guard: a `PreToolUse` hook
on `Read` in `.claude/settings.json` that denies any `*.ipynb` (copied verbatim from MS_ML; proven
live). Dropped "Comment every step" (rules 1-3 own comment style). Kept "Never re-import", which
`rules.md` does not cover.

**FIXED 2026-09-24 — both deploys now APPEND a version.** New `OUTPUT.vault_id(registry, name)` resolves
the `experiment_name` to its id; `deploy_endpoint` and `deploy_endpoint_cp` pass that id to
`registry.add`, whose contract is `model_id -> append a new version (identity inherited)`. A first
deploy resolves to None and creates the entry. An endpoint's id is therefore stable, `--endpoints` is
optional, and a repeat deploy cannot duplicate an entry.

What was wrong. Until 2026-09-24 `deploy_endpoint` passed `model_id=None` (`No model_id -> new model,
auto id, version 1`), so the 2026-09-24 RF deploy minted ids 37-45 beside the 2026-08-26 originals —
9 duplicate names. Those 9 were deleted with `Registry.delete`, which also removes the artifacts, leaving
17 entries and no duplicate name. `deploy_endpoint_cp` did look the name up, but passed
`overwrite=True` (`reset the latest version in place`), so a redeploy replaced the 2026-09-09 model
rather than adding v2. Both now use the append form.

The webapp was never wrong during this: `_discover_champions` lets the last row per (endpoint,
features_type) win, and `reg.list()` sorts by `experiment_name` with ties on ascending id, so the
newest duplicate loaded. That was luck, not contract.

CAUTION: an append REFUSES to change an `IDENTITY_FIELDS` entry (`experiment_name`,
`experiment_measure`, `unit`, `model_type`, `framework`, `features_type`) and raises `ValidationError`.
Checked all 17 entries against what the current config would send before the switch: all match.
Change `ADME_ENDPOINTS[k].unit` or `DEPLOY.features_type` and the next deploy fails loudly — by design,
because a changed unit is a different model and belongs under a new name.

**OPEN (2026-09-24): `tests/test_roundtrip_cells.py` is red — 11 of its tests fail.** Cause is the
mdck_inh endpoint, not the deploy change. `_fake_raw` at line 54 builds `mdck_Cell line` only, while
`ADME_ENDPOINTS.mdck_inh.filter.col` is `mdck_Cell line - PgP inhibitor`, so every cell that runs the
endpoint loop raises `KeyError`. Verified present at HEAD, so it arrived with the endpoint. Fix = add
that column plus `mdck_Mean Papp A to B - PgP Inhibitor` to the synthetic frame. The rest of the suite
is green: 46 passed, and `tests/test_deploy.py` is 8/8 including the 2 new append tests.
**RESOLVED 2026-10-19:** all 11 pass. 8 were this `KeyError`; the other 3 (`test_cv_panel_*`) raised
`NameError: fn`. See "Test suite under unittest" at the end.

**CLI runner (2026-08-27, `python/run_nvs_cellab.py`).** Runs Cell A+B headless with crash-safe incremental saves
(SSH-drop cost the user 40 min of interactive compute). `python python/run_nvs_cellab.py --config … --outdir
output/results/20260827_NVS_cellab --levers baseline,s1,s5,s3,s2,nested [--n_taus N] [--taus a,b] [--resume]`.
Writes per arm the OOF `<arm>_preddf` + `<arm>_metrics` into `metrics_dict.pkl` (consumable by the notebook's
`endpoint_metrics_table_from_dict(d,'mdck')` — arm keys avoid 'temp' so all land in its CV category), each pred_df
to `preddfs/<arm>.parquet`, and full training-set membership: `folds.pkl` (internal CV folds), `nvs_fold_distance.parquet`
(NVS train at τ = distance<τ per fold), `nvs_scaffold_groups.parquet`+`arms.json` (S2), `nvs_weights.parquet` (S3),
`train_membership.pkl`. Every arm streams to disk the instant it finishes; `--resume` skips arms already present.
Module gained `cv_preddf` (returns the OOF frame) and `nested_distance` now returns its `preddf`; both tested. Run
detached (screen/nohup). NVS pool for mdck is large — `all_nvs` + sweeps are the heavy part; start `baseline,s1`.

**Model-family speed/accuracy benchmark (2026-08-27, `python/bench_models_transfer.py`; transfer: train all 273k NVS
→ predict 107 internal mdck).** fit-time | R2_pears | R2det: **LightGBM 33s | 0.350 | −3.33**; RF-50 110s | 0.412 |
−3.72; RF-200 (champion) 440s | 0.407 | −3.57; **ElasticNet 1397s | 0.283 | −1.46**. Conclusions: **LightGBM is ~13×
faster than champion RF**, nonlinear, near-RF ranking → the high-throughput screening learner for the subset search
(RF-50 a middle option; confirm finalists with RF-200). **ElasticNet is OUT** — slowest AND least accurate on the real
matrix: correlated fingerprint features make coordinate descent converge slowly (the synthetic-data ~49s estimate was
misleading; real 23min). All R2det strongly negative = pure NVS→internal transfer is hopeless (re-confirms NVS is only
useful as near-shell augmentation, not standalone). RF's 200 trees are overkill (RF-50 ≈ RF-200 on ranking, 4× faster).
`lightgbm==4.7.0` added to requirements.txt.

**NVS instance-selection campaign (2026-08-27, `python/nvs_campaign.py`, unattended batch).** Autoresearch-style
menu search for the NVS subset that maximises internal R2det, LightGBM workhorse + champion-RF cross-check, honest
nested-CV verdict. ~22 literature-grounded strategies (instance selection + importance weighting vs negative transfer;
NN + classifier density-ratio weighting): baselines, distance-shell `dist_<tau>`, kNN local `knn_<k>`, similarity/exp
weighting `distw/expw`, classifier density-ratio `clfw`, support/range matching `range_*`, agreement/pseudo-label filter
`agree_*`, within-NVS uncertainty filter `lowunc`, outlier removal `noout`, combos. Each scored by grouped-CV R2det
(InChIKey folds, leakage-free); **nested CV** picks best-on-inner, scores on held-out outer (the trusted number, printed
with a BEATS/does-not-beat internal-only verdict); huge-subset strategies excluded from nested (`--nested_max_nvs`).
`NVSSubsetSearch` gained a `learner` switch (`rf`/`rf50`/`lgbm`, via `_make`) and float32 fits (halves RAM on 273k).
Crash-safe/resumable; outputs `campaign_<ep>.csv`, `rf_check_<ep>.csv`, `summary_<ep>.json`, per-strategy preddf parquets.
Run detached (screen). Tested on synthetic data (all strategy families + nested).

**Campaign extended — new strategies + RF-vs-LightGBM compare mode (2026-08-31).** Added `knn_2`/`knn_3` and three
noisy-source-transfer strategies: `mnn_k` (mutual/symmetric kNN, Gowda & Krishna 1979 — reciprocal NN, denoised),
`enn_0.60` (Wilson-edited near-shell, Wilson 1972 ENN — drop NVS whose label disagrees > delta with its k nearest
INTERNAL neighbours; apt as NVS labels are predicted), `knn1_enn` (knn_1 then Wilson-edit). New `--compare` mode scores a
focused `--strategies` list under BOTH `--compare_learners rf,lgbm`, emitting `compare_<ep>.csv` with R2 + R2det per
learner (the augmented grouped-CV protocol = grouped_eval). Uncertainty precompute now lazy (only if a `lowunc` strategy
runs). `python/nvs_campaign.py --endpoint mdck --compare`. Synthetic-tested (both learners, all new primitives).

**Generalized near-shell search to ALL 8 endpoints (2026-08-31, `python/run_adme_nearshell.py`).** The near-shell
question is universal (does a tight, denoised public shell beat internal-only?), not NVS-specific. `NVSSubsetSearch`
gained a `pool` param: `'combo'` (deploy default = selected best-combo origins), **`'all'` (every public compound,
origin-agnostic)**, or an origin list — needed because most endpoints' best combo is internal-only (empty pool). New
driver builds the 369k H237 matrix ONCE, then loops solubility/logd/hlm/mlm/rlm/caco2/mdck/ppb: per endpoint runs
`compare` (DEFAULT_COMPARE under RF+LightGBM) + honest `nested` (RF over NESTED_TIGHT) on the FULL public pool, writes
`compare_<ep>.csv` + `nested_rf_<ep>.json`, and a cross-endpoint `summary_all.csv` (ep | internal_rf_r2det | best
strategy | nested_rf_r2det | beats_internal). `--min_n 200` (keeps small experimental origins), `--resume` (skip
endpoints already done), aggregate-only. Synthetic-tested (pool=all, compare both learners, nested).

**★ DECISION — chemprop must use PER-ENDPOINT folds IDENTICAL to RF (2026-09-02).** Multitask grouping-CV is
rejected for RF-vs-chemprop comparison (see the corrected Chemprop CV entry: union fold pool => different train/val
membership per endpoint). **Every chemprop arm is evaluated per endpoint on `data.fold_ids` — the SAME fold objects the
RF `internal_cv` arm used** — so the only variable is the model. Also decided: **drop the `sol_logd` grouping** (the
2026-07 temporal run found it the worst grouping for both its members); use **`all8`** for solubility/logd/mdck/caco2/ppb
and **`clearance`** for hlm/mlm/rlm, which additionally gives a broad-vs-specialist pretrain comparison on the LMs.
**The 330k augmented chemprop arm is DROPPED** (retrains per fold, and predicted-public augmentation is already known to
fail on calibration — see the near-shell law below).

**★ BUILT + SMOKE-VALIDATED — chemprop transfer learning: public pretrain -> frozen-encoder finetune (2026-09-02, `python/run_chemprop_transfer.py`, config `CHEMPROP_TRANSFER`).**
Attacks the calib_gap failure directly: learn structure->property from public, then RE-CALIBRATE on internal only.
- **Stage 1 (once per grouping, the only expensive step):** multitask `chemprop train` on **PUBLIC ONLY** (clearance =
  NVS + Biogen hlm + Biogen rlm; all8 = full public), target-columns = the grouping's endpoints. Sees NO internal label,
  so it cannot leak into any internal fold and is reused across every fold and endpoint.
- **Stage 2 (per endpoint, per fold):** `chemprop train --checkpoint <stage1> --freeze-encoder` (freezes the D-MPNN
  message-passing; only the FFN head trains) on that endpoint's **RF fold-train** compounds, keeping the SAME multitask
  target columns so the head shape matches the checkpoint — i.e. finetune on the train compounds with **ALL their
  relevant internal labels** (hlm+mlm+rlm for clearance), NaN-masked where unmeasured. Mimics production, where a
  compound carries every endpoint it was measured on. Predict the held-out fold, read only the target endpoint's column.
- **⚠️ THE LEAKAGE TRAP (the one real gotcha):** RF folds differ per endpoint (hlm/mlm fold 324 compounds, rlm only 39),
  so a compound in hlm's TRAIN fold can sit in rlm's TEST fold. Therefore **one finetune per (endpoint, fold)** — 5 per
  endpoint, 40 total — where auxiliary labels are used ONLY for compounds in THAT endpoint's fold-train set. Never
  finetune one model and score several endpoints from it.
- Cheap: stage 2 trains an FFN head on 30-260 internal compounds. Descriptor flags must MATCH stage 1 at finetune AND
  predict (chemprop v2 stores only the fitted scaler). Uncertainty: none from chemprop — **use the RF tree-variance
  `uq_std`/conf_* stack** (user decision; it already works well).
- Metric gap to watch: `run_Chemprop_SystematicGroups.py` reports only `_rsq` = `Statistics_tools.rsquared` = **squared
  Pearson**, no R2det. Saved preddf parquets carry (compound, real_y, pred_y), so R2det is recoverable post-hoc via
  `ML_Reg.get_reg_metrics_from_preddf` — every chemprop arm must report **R2det**, the selection metric.
- Config: hyperparams from `TEMPORAL_FRACTIONS.chemprop_hp` (hidden 300 / dropout 0.1464 / bs 256), **30 epochs**,
  precomputed descriptastorus `DS_*` via `--descriptors-columns` wherever possible (the multitask path currently
  RECOMPUTES via `--molecule-featurizers` — needs wiring), `CHEMPROP_BIN` moved into config.
- Deferred alternative if frozen finetuning underperforms: `chemprop fingerprint` -> frozen embeddings as features for
  the champion RF on the same folds (keeps the RF uncertainty stack, near-zero compute, and tests embeddings +/- H237).
**IMPLEMENTATION (chemprop 2.2.4, PARAMS/DATA/OUTPUT/MAIN, runs from env `ML` and shells out to `chemprop_bin`).**
Folds come from `DATA.rf_folds` = the **`fold` column of the saved RF `internal_cv_preddf`**
(`output/results/20260825_metrics/<ep>.pkl`) — identical splits BY CONSTRUCTION, no need to reproduce KFold
ordering. Verified: rlm 5 folds (31/8 x4, 32/7) totalling 39; hlm 324; mdck 107 — all match the RF `n`.
Public source policy resolves from `RF_SINGLETASK.augmented_sources`, so **clearance = NVS + Biogen hlm +
Biogen rlm** exactly as intended (hlm[EXP,NVS] + mlm[NVS] + rlm[EXP,NVS]). **Precomputed descriptastorus works**:
the 200 `DS_*` columns are byte-identical between `output/features/20260824_MF_features.parquet` (internal, joined by
compound) and every `autoresearch/predict_adme/public_*.parquet` (public) -> passed via `--descriptors-columns` at
pretrain AND finetune AND predict. `--smoke <ep> [--smoke_rows N --smoke_epochs E]` shrinks both stages (checkpoint
isolated in `<gname>_smoke`, results NOT written to the summary) so the pipeline validates in seconds.
**Smoke PASSED (rlm, 1500 rows/3ep/1 fold):** checkpoint -> freeze-encoder finetune (31 train / 8 test) -> NaN-masked
multitask targets accepted -> predict -> r2 0.453 / R2det -1.053 (numbers meaningless, plumbing valid).
Outputs `summary_transfer.csv` + `preddfs/<ep>_transfer_cv.parquet`; `--resume` skips finished endpoints.
**Cost:** dominated by the 2 stage-1 pretrains (~280k rows clearance, ~370k all8, 30 epochs) — hours each; the 40
finetunes are ~1 min each (FFN head on 31-260 rows). **CONTROL ARM ADDED (2026-09-02):** `--arms transfer,scratch` (default both).
`scratch` = identical fold-train compounds and multitask internal labels, but NO public data and NO
`--checkpoint`, so the whole D-MPNN trains from scratch — it isolates what the pretraining contributes.
Stage 1 is skipped entirely when only `scratch` is requested. Summary rows are keyed by **(endpoint, arm)**
(`--resume` respects the pair), preddfs are `<ep>_<arm>_cv.parquet`, and the run prints a `transfer` vs
`scratch` R2det pivot with a `pretrain_gain` column. Three-way read: RF `internal_cv` (baseline) ->
chemprop `scratch` (is chemprop better here?) -> chemprop `transfer` (does public pretraining add?).
CAVEAT on interpretation: `transfer` trains only the FFN head (frozen encoder) while `scratch` trains every
weight, so they differ in trainable-parameter count as well as in initialisation — it is the practical
"pretrain+freeze vs no pretrained model" comparison, not a pure weight ablation. Set config
`freeze_encoder: false` for a full-finetune variant that isolates freezing itself.
Smoke PASSED for both arms (rlm, 1 fold: transfer r2 0.453, scratch r2 0.417 — plumbing only).
**PROGRESS TRACKING (2026-09-02):** `OUTPUT._run(cmd, log, total_epochs, desc)` now streams the chemprop
subprocess, drives a **tqdm epoch bar** off Lightning's `Epoch N` markers, and STILL tees the full output to the
log (so the failure tail survives) — parsing adapted from `ML_Reg._run_chemprop_train_epoch_bar`, which
discards its log. Bars: stage-1 `pretrain <grouping>` over epochs; per fold a transient (`leave=False`)
`<arm>/<ep> f<k> finetune` epoch bar; and a persistent `<arm>/<ep> folds` bar whose postfix tracks the step
(`finetune n=31` -> `predicting 8`). Per-fold and per-endpoint lines go through `tqdm.write` so they never
clash with the bars.

**REUSABLE HELPER (2026-09-04): `ML_Reg.chemprop_finetune_K_fold_by_defined_IDs`** — the two-stage transfer
analogue of `ML_Reg.chemprop_K_fold_by_defined_IDs`, so the notebook can run the transfer arm through the same
call shape as RF. Stage 1 pretrains multitask on a PUBLIC frame (`df_pretrain`) ONCE and caches the checkpoint
under `pretrain_dir` (reused across calls; `force_pretrain` retrains). Stage 2 loops `ID_sets` = RF's exact
folds: `--checkpoint` + `--freeze-encoder` finetune on the fold's train IDs, predict its held-out IDs, pool the
5 sets into one OOF frame `[ID, real_y, pred_y, uncertainty, fold]` (checkpoint path on `.attrs`). `targets`
gives the multitask column list and `target` the scored one; the prediction column is resolved by task INDEX
(`pred_<j>`), not by name. `targets=None` makes both stages single-task. Missing task columns are created as
NaN so the head shape matches the checkpoint and chemprop's loss masks them. Descriptor columns must exist in
BOTH frames and are passed identically at pretrain/finetune/predict, because chemprop v2 stores only the fitted
scaler. Leakage stays the CALLER's job (public must not appear in a test fold), exactly as in the RF version.
Verified with a stub-binary smoke test (argv assertions on both stages, checkpoint reuse, single-task mode,
`freeze_encoder=False`); helpers `_newest_chemprop_ckpt` / `_chemprop_hp_desc_flags` added alongside.
NOTE: `~/Scripts/ML_Reg.py` lives OUTSIDE this repo, so it is not covered by this repo's git history.

**LEAK-CONTROL HELPERS (2026-09-04): `fn.inchikeys_for` / `fn.drop_internal_twins` in `python/functions.py`.**
Reusable molecule-level leak filter for any public->internal transfer arm. `inchikeys_for(df, level=)` resolves
InChIKeys from the `autoresearch/predict_adme/_ikcache/*.parquet` files (compound -> `_ik`, 26 sources already
computed) and falls back to `smiles_to_inchikeys` only for what the cache misses. `level='exact'` = the 27-char
key; `level='skeleton'` = block 1 (14 chars), which also matches salts, stereoisomers, tautomers and charge
states. `drop_internal_twins(pub, internal, level=)` returns `(pub without the twins, dropped mask)` and prints
the count; `level='none'` disables it. Notebook cell 26 now carries a 2-line tripwire (`CP_LEAK`, default
`'exact'`). Tested on public reference molecules (ethanol exact twin, L/D-alanine skeleton twin, benzene clean,
unparseable SMILES stays NaN, real cache resolves without fallback).

**PORTED (2026-09-04): `DATA.build_ML_data_CP(params, k, grouping, leak, n_splits, seed)` in
`python/ADME_build_ML.py`** — the chemprop analogue of `build_ML_data_<ep>`, so the notebook no longer holds
the dataset assembly. It sources from the WIDE `df_all` plus the 200 `DS_` descriptastorus columns of
`MF_features['all']` (the `MF_` fingerprint columns are NOT carried), and sets on `self`: `cp_k`,
`cp_grouping`, `cp_tasks`, `cp_ds_cols`, `cp_pub` (stage-1 PUBLIC pretrain pool: rows with >=1 grouping task
measured), `cp_int` (stage-2 INTERNAL finetune pool: rows measured for k, other tasks masked auxiliaries),
`cp_folds` and `cp_fold_source`. Leak control runs through `fn.drop_internal_twins` (`leak=` 'exact' default).
Those attributes are exactly the arguments of `ML_Reg.chemprop_finetune_K_fold_by_defined_IDs`.
**FOLD PROVENANCE IS NOW EXPLICIT** (`DATA._cp_folds`): it prints the path it reads,
`<CHEMPROP_TRANSFER.rf_metrics_dir>/<k>.pkl`, and returns `cp_fold_source='rf:<path>'`. When that pickle is
ABSENT it prints `NOT FOUND`, builds an INDEPENDENT InChIKey-grouped `n_splits` split over `cp_int`, and
returns `cp_fold_source='independent'` — those folds are NOT comparable to RF fold by fold. It also warns when
RF fold compounds are missing from `cp_int`. `DATA._grouped_folds` gained an optional `df=` argument (default
`self.internal`) so the CP path reuses the same grouping logic; its single existing caller is unchanged.
A cluster grouping (`mdck_perm`, `ppb_fu`) raises: `df_all` holds no raw Novartis aux column, so those still
need `python/run_chemprop_transfer.py`. Tests: `tests/test_build_ml_data_cp.py`, 5/5 pass (pools, tasks,
DS_-only features, leak filter, both fold sources, cluster refusal); the 18 pre-existing tests still pass.

**NAMED ENTRY POINT (2026-09-04): `DATA.build_ML_data_RF(params, k=None)`** — the RF twin of
`build_ML_data_CP`, so no caller needs `exec('data.build_ML_data_'+k+'()')`. Body is 2 lines: bind
`self.params = params`, then `self._endpoint_ML(k or self.k)`. Notebook cells 10, 13 and 24 now call it, and
so do `OUTPUT.assess_all_endpoints` and `OUTPUT.deploy_all_endpoints`. The per-endpoint
`build_ML_data_<ep>` / `get_<ep>_data` aliases STAY — `run_nvs_cellab.py`, `bench_models_transfer.py`,
`run_adme_nearshell.py` and `nvs_campaign.py` still use the getattr pattern, and `tests/test_build_ml_data.py`
asserts all 8 exist. Test `test_build_ML_data_RF_matches_the_alias` proves the two paths give an identical
frame. Suite: 24/24 pass.

**★ PORTED (2026-09-07): `OUTPUT.assess_predictions_cp(data, outpath)` + the `ml_model` dispatch.**
The chemprop twin of `assess_predictions`, recording into `self.metrics_results_cp[k]` and caching to
config `CHEMPROP_TRANSFER.metrics_pkl_dir` = `output/results/20260907_metrics_cp/<k>.pkl`.
`assess_predictions(data, outpath, ml_model='rf')` gained the argument and dispatches to it on
`ml_model='chemprop'`; every existing RF call is unchanged because 'rf' is the default.
DECISION: two bodies, one call surface. The RF body and the chemprop body share nothing (sklearn +
tree-variance UQ on `data.d`/`fold_ids` vs a shelled-out two-stage run on `cp_int`/`cp_pub`/`cp_folds`;
6 arms vs 3), so a single `if/else` method would be two methods with one name. The dispatcher is 2 lines.
**THE 3 ARMS mirror the RF names, so the two models compare directly on the same folds:**
- `augmented_cv` — public PRETRAIN (once) + frozen-encoder finetune per fold, predict the held-out fold.
  Public enters TRAIN only, exactly the RF `augmented_cv` semantics.
- `internal_cv` — the SAME folds with `df_pretrain=None`: no public data, no pretrained weights, the whole
  D-MPNN trains from scratch. This is the honest control for what the pretraining contributes.
- `ext_->_internal` — the public-only checkpoint predicts every internal compound. No finetune, no folds.
Provenance rides in the result under `_grouping`, `_tasks`, `_fold_source`, `_pretrain_checkpoint`.
NO `conf_*` columns: a plain `regression` head returns no per-row std, so there is nothing to calibrate
(the RF arms keep their 4 conf_* variants). `endpoint_metrics_table_from_dict` works unchanged — it derives
the rows from the `*_metrics` keys, so the `_*` provenance keys are ignored.
**ML_Reg additions (2026-09-07):** `chemprop_predict_from_checkpoint(df, ID, ckpt, ...)` — predict a frame
with any trained checkpoint and return `[ID, real_y, pred_y, uncertainty]`, the target column resolved by
task INDEX. It now serves BOTH the per-fold prediction inside
`chemprop_finetune_K_fold_by_defined_IDs` and the `ext_->_internal` arm, so the predict+parse logic exists
once. `chemprop_finetune_K_fold_by_defined_IDs` now accepts `df_pretrain=None` to SKIP stage 1 (that is the
`internal_cv` arm). BUG FOUND AND FIXED while testing: the finetune passed `--checkpoint None` when there
was no checkpoint; the flag pair is now conditional.
Tests: `tests/test_assess_predictions_cp.py`, 3/3 pass — it writes its own STUB `chemprop` script, then
asserts the argv (1 pretrain + 2 transfer folds with `--checkpoint`/`--freeze-encoder` + 2 scratch folds
without + 5 predicts), the 3 arms and their provenance, and the pickle round trip through the dispatcher.
Suite: 28/28 pass.

**★ REPRODUCIBILITY FIXED (2026-09-07): chemprop needs `--pytorch-seed`, NOT only `--data-seed`.**
SYMPTOM: R2 moved between identical chemprop runs. CAUSE (`chemprop/cli/train.py:1797`): with
`pytorch_seed=None` chemprop calls `seed = torch.seed()` — a RANDOM seed — and sets Lightning
`Trainer(deterministic=False)`. `--data-seed` fixes only the train/val split, never the weight
initialisation or the dropout mask. MEASURED on one 96-row all8 finetune fold, 2 runs each, comparing the
8 task predictions of 96 molecules:
- with `--pytorch-seed 42`: max abs difference **4e-07** (CSV rounding at 6 decimals only); checkpoint
  val_loss identical (0.52 / 0.52).
- without it: max abs difference **0.152** (solubility; 0.026-0.060 on the other 7 tasks); val_loss
  differed (0.53 / 0.52).
FIX: `--pytorch-seed <seed>` now travels with `--data-seed <seed>` in all 3 chemprop `train` command
builders — `ML_Reg.chemprop_finetune_K_fold_by_defined_IDs` (pretrain + finetune) and the older
single-stage `ML_Reg.chemprop_K_fold_by_defined_IDs` — plus both builders in
`python/run_chemprop_transfer.py`. One knob: the `seed` argument now drives the split AND PyTorch.
NOTE: the PyTorch seed also switches Lightning into deterministic mode, which makes a non-deterministic
CUDA kernel RAISE instead of running. Verified safe on this box (torch 2.13.0+cu126, CUDA available,
`aggregation: sum`) — 2 runs, exit 0, no "does not have a deterministic implementation" error.
CAUTION: every chemprop number recorded BEFORE this fix carries run-to-run noise of roughly +/-0.15 in
prediction units. Small margins between arms (caco2 0.771 vs RF 0.749, logd 0.832 vs 0.803) are inside
that noise and need a re-run to confirm.
ONE SEED, ONE SOURCE (2026-09-07): `CHEMPROP_TRANSFER.seed: 42` is now an explicit config key. Before, both
chemprop paths borrowed `RF_SINGLETASK.seed`, so changing the RF seed silently changed every chemprop run.
`run_chemprop_transfer.PARAMS.seed` and `OUTPUT.assess_predictions_cp` both read `CHEMPROP_TRANSFER.seed`
(default 42), and `ML_Reg`'s `seed=42` default matches. All three verified to report 42.

**CLUSTER GROUPINGS NOW WORK IN THE NOTEBOOK (2026-09-07).** `build_ML_data_CP` used to REFUSE
`kind: cluster` (mdck -> `mdck_perm`, ppb -> `ppb_fu`) and send the caller to
`python/run_chemprop_transfer.py`, which broke the 8-endpoint loop. It now reads the cluster spec from
config `CHEMPROP_TRANSFER.clusters[<grouping>]`, loads `<ADME_CACHE>/<file>`
(`tf_novartis_mdck_perm.parquet` = 273,638 rows x 5 aux tasks; `tf_novartis_ppb_fu.parquet` = 273,638 x 10),
drops `_ik`, and sets `cp_tasks = [target] + aux`. ONE left merge on SMILES adds the aux columns, and then
INTERNAL rows are blanked back to NaN.
**WHY the blanking, found by a test:** the join is structure-based, so an internal molecule that also exists
in the Novartis frame inherited its PREDICTED aux values into the finetune — the exact calibration bias THE
LAW warns about, and unlike the runner, whose internal aux is always NaN. Blanking keeps the notebook arm
identical in meaning to the recorded runner numbers (mdck_perm 0.467, ppb_fu 0.022).
Test `test_cluster_grouping_joins_the_novartis_aux_tasks` replaces the old refusal test: it asserts the task
order (`[target] + aux`, `_ik` never a task), aux VALUES on the public rows, and aux ALL NaN on the internal
rows. Suite: 27/27 pass.

**★ RESULT — clearance group: TRANSFER BEATS RF INTERNAL-ONLY ON ALL 3 ENDPOINTS (2026-09-02,
`output/predictions_runs_chemprop_transfer/summary_transfer.csv`).** R2det on RF's IDENTICAL folds; pretrain
`clearance` = 280,881 public rows, 3 tasks, 30ep, **543s (~9 min — my "hours" estimate was wrong by >10x, so
all8 is cheap too)**; each finetune ~14s.
| ep | RF augmented | RF internal | cp scratch | **cp transfer** | vs RF int | pretrain gain | trf calib_gap | aug calib_gap |
|----|--------------|-------------|------------|-----------------|-----------|---------------|---------------|---------------|
| hlm | 0.373 | 0.576 | 0.320 | **0.647** | **+0.071** | +0.327 | 0.016 | 0.125 |
| mlm | 0.464 | 0.649 | 0.357 | **0.673** | **+0.024** | +0.316 | 0.005 | 0.090 |
| rlm | -0.185 | 0.107 | -0.162 | **0.274** | **+0.167** | +0.436 | 0.056 | 0.483 |
**(1) The PRETRAINING does all the work (+0.32..+0.44 R2det over the control), NOT the architecture** — chemprop
from scratch is WORSE than RF on all three (0.320<0.576, 0.357<0.649, -0.162<0.107). Without the scratch control we
would have wrongly credited "chemprop > RF". **(2) rlm is RESCUED** — 0.107 -> 0.274 (+0.167, 2.5x), and its scratch
arm is r2 = **0.000** (spearman 0.135: a D-MPNN on 31 compounds learns nothing). Everything else had failed on rlm
(RF augmented -0.185, near-shell 0.057, Level-1 argmax 0.232 = fold noise). What worked = public-pretrained encoder +
borrowing hlm/mlm labels on those same 31 train compounds. **(3) CALIBRATION IS PRESERVED — the thesis, measured:**
transfer calib_gap 0.016/0.005/0.056 vs RF-augmented 0.125/0.090/**0.483**. Same public data; pretrain-then-recalibrate
keeps the representation WITHOUT inheriting the offset — exactly the fix the near-shell was crudely approximating by
discarding 99.97% of the pool. **(4) hlm/mlm were "neutral" endpoints** where near-shell declined augmentation 5/5 folds
and nothing had ever beaten internal-only; both now beat it. 
**★ RESULT — all 8 endpoints: the outcome splits PERFECTLY along the grouping line (2026-09-02).**
R2det, RF's identical folds. **`clearance` transfer wins 3/3; `all8` transfer loses 5/5.**
| ep | grouping | RF aug | RF int | near-shell | cp scratch | cp transfer | BEST | trf - best_prior |
|----|----------|--------|--------|------------|------------|-------------|------|------------------|
| hlm | clearance | 0.373 | 0.576 | 0.576 | 0.320 | **0.647** | **cpTransfer** | **+0.071** |
| mlm | clearance | 0.464 | 0.649 | 0.629 | 0.357 | **0.673** | **cpTransfer** | **+0.024** |
| rlm | clearance | -0.185 | 0.107 | 0.057 | -0.162 | **0.274** | **cpTransfer** | **+0.167** |
| solubility | all8 | **0.731** | 0.678 | 0.688 | 0.484 | 0.671 | RFaug | -0.060 |
| logd | all8 | 0.803 | **0.820** | 0.820 | 0.471 | 0.783 | RFint | -0.037 |
| caco2 | all8 | 0.285 | **0.757** | 0.757 | 0.479 | 0.749 | RFint | -0.008 (tie) |
| mdck | all8 | 0.134 | 0.474 | **0.539** | 0.383 | 0.429 | nearshell | -0.110 |
| ppb | all8 | **0.537** | 0.435 | 0.455 | 0.050 | -0.123 | RFaug | -0.660 |
**THE LAW: TASK RELATEDNESS IN THE PRETRAIN DECIDES.** `clearance` = one assay in 3 species = a coherent block
(pretrain gain +0.33/+0.32/+0.44). `all8` = solubility+lipophilicity+permeability+binding+clearance = diluted
representation (mdck gain only +0.046) and for **ppb actively HARMFUL** — transfer -0.123 is WORSE than its own
scratch control (0.050), gain -0.173, and it is the ONLY transfer arm with a broken calib_gap (0.220 vs 0.005-0.056
elsewhere). Independently reproduces the 2026-07 multitask finding ("hlm/mlm/rlm want the 3-task clearance block;
collapse to ~0 in all8") by a different mechanism — the clearance block is special, now confirmed twice.
**PREDICTION REFUTED:** I expected transfer to beat near-shell on mdck (keeps the whole pool's representation instead
of discarding 99.97%); it scored 0.429, BELOW both near-shell 0.539 and internal-only 0.474. Near-shell stays the
mdck champion. Note solubility/logd/caco2 lose only NARROWLY (-0.060/-0.037/-0.008) — a specialist pretrain may flip them.

**★ CURRENT BEST PER ENDPOINT (2026-09-02) — supersedes the near-shell policy for the clearance endpoints:**
| endpoint | method | R2det |
|----------|--------|-------|
| hlm | **chemprop transfer (clearance pretrain + frozen finetune)** | **0.647** |
| mlm | **chemprop transfer (clearance)** | **0.673** |
| rlm | **chemprop transfer (clearance)** | **0.274** |
| solubility | RF full augmented (experimental public) | 0.731 |
| logd | RF internal-only | 0.820 |
| caco2 | RF internal-only | 0.757 |
| mdck | RF + near-shell `dist060_agree` (~85 cmpd) | 0.539 |
| ppb | RF full augmented (experimental public) | 0.537 |

**NEXT (proposed): specialist pretrain groupings for the all8 endpoints.** Config `CHEMPROP_SYSTEMATIC.cp_clusters`
already defines exactly these auxiliary task sets — `mdck_perm` {target mdck; Novartis MDCKv1/v2, Caco-2, MDR1 LogER,
logPAMPA} and `ppb_fu` {target ppb; Novartis LogFu Rat/Human/Mouse/Dog/Monkey, HPLC LogFu HSA, LogFubrain, LogFumic,
LogP, LogD7.4}. Add a `permeability: [caco2, mdck]` grouping too. Hypothesis: a coherent permeability / free-fraction
block behaves like `clearance` did. Cheap to test (pretrain ~9 min). Also worth: re-run the winners at the HPO-best hp
(hidden 2400 / dropout 0.0 / bs 64) — current numbers use the older `TEMPORAL_FRACTIONS.chemprop_hp` (hidden 300),
so they are a FLOOR not a ceiling.

**★ BUILT — specialist pretrain groupings + cluster groupings (2026-09-02).** `CHEMPROP_TRANSFER` now defines two
KINDS of pretrain block, and `--grouping <name>` overrides the per-endpoint default so several groupings can be
compared for the same endpoint (summary is keyed by **(endpoint, arm, grouping)**; preddfs are
`<ep>_<arm>_<grouping>_cv.parquet`; the `scratch` control is recorded once per endpoint with grouping `-`).
- **ENDPOINT groupings** (tasks = internal endpoint columns): `clearance` [hlm,mlm,rlm], **`permeability`
  [caco2,mdck]** (same Papp A->B assay family — the clearance analogue), **`sol_lipo`** [solubility,logd]
  (retest as a PRETRAIN block; the 2026-07 "don't ship" verdict was for multitask PREDICTION), `all8`.
- **CLUSTER groupings** (tasks = internal target + related raw Novartis `pred(...)` columns as auxiliary
  co-training tasks, prebuilt in `tf_novartis_<name>.parquet` by `python/build_novartis_clusters.py`):
  **`mdck_perm`** (6 tasks: mdck + MDCKv2/v1 LogPapp, Caco-2 LogPapp, MDR1 LogER, logPAMPA; 273,638 public rows)
  and **`ppb_fu`** (11 tasks: ppb + LogFu Rat/Human/Mouse/Dog/Monkey, HPLC LogFu HSA, LogFubrain, LogFumic,
  NIBR LogP/LogD7.4; 275,446 rows = Novartis + EXP ppb with aux NaN). Aux column names are read from the parquet
  schema, so they are not duplicated in config. `DATA.task_list` / `DATA.cluster_public_rows` resolve both kinds.
- **BUG FIXED during the smoke:** the internal frame never measures a cluster's auxiliary tasks, so selecting the
  task columns raised `KeyError`. `finetune_fold` now materializes any missing task column as NaN — the head shape
  then matches the checkpoint and chemprop's multitask loss masks them. Smoke PASSED for both clusters
  (mdck/mdck_perm 6 tasks, ppb/ppb_fu 11 tasks with 10 all-NaN at finetune — the hardest case).
Driver: **`run_cp_transfer.sh`** (repo root) runs the 4 specialist groupings back to back, `--arms transfer` only,
per-step logs + failure-tolerant, harvests result lines into `progress_transfer.log`, prints the final pivot.

**★★ FINAL — chemprop transfer is CHAMPION on 5/8 endpoints (2026-09-02, all groupings complete).** R2det, RF's
identical folds:
| ep | RF aug | RF int | near-shell | cp all8 | **cp best** | grouping | CHAMPION | delta |
|----|--------|--------|------------|---------|-------------|----------|----------|-------|
| hlm | 0.373 | 0.576 | 0.576 | - | **0.647** | clearance | **cpTransfer** | **+0.071** |
| mlm | 0.464 | 0.649 | 0.629 | - | **0.673** | clearance | **cpTransfer** | +0.024 |
| rlm | -0.185 | 0.107 | 0.057 | - | **0.274** | clearance | **cpTransfer** | **+0.167** |
| caco2 | 0.285 | 0.757 | 0.757 | 0.749 | **0.771** | permeability | **cpTransfer** | +0.014 |
| logd | 0.803 | 0.820 | 0.820 | 0.783 | **0.832** | sol_lipo | **cpTransfer** | +0.012 |
| solubility | **0.731** | 0.678 | 0.688 | 0.671 | 0.671 | all8 | RFaug | -0.060 |
| mdck | 0.134 | 0.474 | **0.539** | 0.429 | 0.467 | mdck_perm | nearshell | -0.072 |
| ppb | **0.537** | 0.435 | 0.455 | -0.123 | 0.022 | ppb_fu | RFaug | -0.515 |

**RELATEDNESS HYPOTHESIS CONFIRMED — specialist beats all8 in 4/5 tests:** ppb_fu **+0.145**, sol_lipo(logd)
**+0.049**, mdck_perm +0.038, permeability(caco2) +0.022; only sol_lipo(solubility) -0.016 and
permeability(mdck) -0.003 fail. **Designing coherent task blocks is the single highest-leverage knob** in this arm.

**THE RULE THAT EMERGES: transfer wins where the public data is PREDICTED (biased) — hlm/mlm/rlm/caco2/logd;
RF-augmented wins where it is EXPERIMENTAL (already calibrated) — solubility/ppb.** Mechanism: pretrain-then-
recalibrate repairs a systematic offset, so it only pays when there IS one. ppb/solubility have no bias to fix
(calib_gap 0.011/0.007), so RF simply uses their clean public data better; transfer even HURTS ppb badly (-0.515).
**mdck is the standing exception** — near-shell 0.539 still beats the best chemprop 0.467; my prediction that
transfer would beat near-shell there is now REFUTED TWICE (all8 0.429, mdck_perm 0.467).
**sol_lipo HALF-REFUTES the 2026-07 "worst grouping, don't ship" verdict** — that was for multitask PREDICTION; as a
PRETRAIN block it is the best logd result in the project (0.832) while mildly hurting solubility (-0.016). Same
pairing, opposite conclusion, because the role changed. **For mdck the useful auxiliary signal is the Novartis
permeability PANEL (MDCKv1/v2, MDR1 LogER, PAMPA) not caco2** — mdck_perm +0.038 vs permeability -0.003.

**★ CURRENT BEST PER ENDPOINT (2026-09-02, supersedes the earlier best-per-endpoint table):**
hlm **cp clearance 0.647** | mlm **cp clearance 0.673** | rlm **cp clearance 0.274** | caco2 **cp permeability 0.771**
| logd **cp sol_lipo 0.832** | solubility RF full-augmented 0.731 | mdck RF + near-shell `dist060_agree` 0.539
| ppb RF full-augmented 0.537.
**Open:** (1) all numbers use the OLDER `TEMPORAL_FRACTIONS.chemprop_hp` (hidden 300) not the HPO-best (hidden 2400,
dropout 0.0, bs 64) -> a FLOOR, re-run the 5 winners at HPO-best. (2) `freeze_encoder: false` full-finetune variant
untested. (3) chemprop results are NOT in `output.metrics_results[k]` form — they live as
`summary_transfer.csv` + `preddfs/<ep>_<arm>_<grouping>_cv.parquet` with schema [compound, real_y, pred_y, fold]
(= RF's `<arm>_preddf` minus uq_std/conf_*). An adapter keying them as `cp_<arm>_<grouping>_preddf`/`_metrics` would
let `endpoint_metrics_table_from_dict` and the grouped-bar cell consume them unchanged (arm name must avoid 'temp').

**★ NEAR-SHELL — AUTHORITATIVE RESULTS (2026-09-02). Supersedes and replaces all earlier near-shell result entries.**
Single protocol throughout: internal CV / augmented CV / transfer from **`output/results/20260825_metrics/<ep>.pkl`**
(`<ep>_{internal_cv,augmented_cv,ext_->_internal}_metrics`; this is the source of the notebook grouped-bar plot);
near-shell = honest **nested** RF from `output/results/20260831_ADME_nearshell/nested_rf_<ep>.json` (strategy chosen on
INNER folds, scored on held-out OUTER fold; InChIKey-grouped, pool='all'). Cross-check: the pkl `internal_cv` r2 matches
the near-shell run's `internal_only` rf_r2 to 3 dp, so the columns are comparable.

R2 (squared Pearson):
| endpoint | n | transfer | internal CV | augmented CV | near-shell (nested) | best | near-shell strategy (only when winner) |
|----------|---|----------|-------------|--------------|---------------------|------|----------------------------------------|
| solubility | 120 | 0.574 | 0.680 | **0.738** | 0.689 | augmented | — |
| logd | 317 | 0.608 | 0.822 | 0.812 | **0.824** | near-shell | knn_1 (128 added, 3/5 folds) |
| mdck | 107 | 0.411 | 0.475 | 0.439 | **0.542** | near-shell | dist060_agree (85 added, 3/5 folds) |
| hlm | 324 | 0.174 | **0.587** | 0.498 | **0.587** | internal / near-shell (tie) | internal_only (0 added, 5/5 folds) |
| mlm | 324 | 0.288 | **0.664** | 0.554 | 0.637 | internal | — |
| rlm | 39 | 0.176 | 0.109 | **0.298** | 0.078 | augmented | — |
| caco2 | 95 | 0.529 | **0.765** | 0.534 | **0.765** | internal / near-shell (tie) | internal_only (0 added, 5/5 folds) |
| ppb | 69 | 0.088 | 0.460 | **0.548** | 0.464 | augmented | — |

R2det (the selection metric) — with the augmented arm's calibration gap (= pearson_r2 - r2det):
| endpoint | internal CV | augmented CV | calib gap | near-shell (nested) | best | near-shell strategy (only when winner) |
|----------|-------------|--------------|-----------|---------------------|------|----------------------------------------|
| solubility | 0.678 | **0.731** | 0.007 | 0.688 | augmented | — |
| logd | **0.820** | 0.803 | 0.009 | **0.820** | internal / near-shell (tie) | knn_1 (128 added, 3/5 folds) |
| mdck | 0.474 | 0.134 | **0.305** | **0.539** | **near-shell** | dist060_agree (85 added, 3/5 folds) |
| hlm | **0.576** | 0.373 | 0.125 | **0.576** | internal / near-shell (tie) | internal_only (0 added, 5/5 folds) |
| mlm | **0.649** | 0.464 | 0.090 | 0.629 | internal | — |
| rlm | **0.107** | -0.185 | **0.483** | 0.057 | internal | — |
| caco2 | **0.757** | 0.285 | 0.249 | **0.757** | internal / near-shell (tie) | internal_only (0 added, 5/5 folds) |
| ppb | 0.435 | **0.537** | 0.011 | 0.455 | augmented | — |

**THE LAW — calib_gap splits endpoints by PUBLIC DATA TYPE, with no overlap:** gap ~0.01 for solubility/ppb/logd
(**experimental** EXP public) vs 0.09-0.48 for mdck/rlm/caco2/hlm/mlm (**predicted** NVS/ADM). **Augmenting with
EXPERIMENTAL public data works; augmenting with PREDICTED public data introduces systematic bias.** Pearson r2 is
affine-invariant so it HIDES this (the plot's augmented bars look harmless/good); R2det charges for the offset.

**Near-shell earns its place exactly ONCE.** Of 8 endpoints: **1 real win — mdck (0.134 -> 0.539 R2det** via
`dist060_agree`, ~85 added compounds, i.e. **0.026% of the 330,768-compound pool**; all 5 outer folds chose a DENOISED
shell, none a raw one); 2 self-declines to internal_only (hlm, caco2 — nested picked internal_only 5/5, so the "tie" is
near-shell voluntarily adding nothing); 1 tie of no practical value (logd, +0.002); 2 losses to full experimental
augmentation (solubility, ppb); 2 losses to internal-only (mlm -0.020, rlm -0.050).

**REVISED DEPLOY POLICY:** solubility + ppb = **full augmented** (experimental public — config already correct);
mdck = **near-shell `dist060_agree` (~85 cmpd)**, the one change vs the deployed `mdck:[NVS]` (all 330k);
logd = internal-only (near-shell ties, not worth complexity); hlm / mlm / caco2 / rlm = **internal-only**.
rlm needs real experimental data, not instance selection (n_int=39, internal R2det 0.107).

**Durable methodological conclusions (keep, do not re-test):** (1) **bias-correction is REFUTED** — `shift` and
`affine` recalibration of public labels HURT (matching medians conflates true population difference with label bias and
stamps a wrong offset; close labels are usable raw). (2) **mutual-kNN (`mnn_*`) and `knn_k>1` are OUT** — they top
Level-1 bake-offs then win ZERO nested folds (fold-noise overfitting). (3) **LightGBM is a valid 13x-faster screen**
(rankings track champion RF), but RF's internal-only baseline is much stronger, so gains are smaller in absolute terms.
(4) **Pure public->internal transfer is hopeless** for the predicted sources (R2det strongly negative). (5) Level-1
argmax over many strategies is optimistically biased — always quote the nested number (rlm: argmax 0.232 vs honest
0.057). **Open:** bootstrap CI on mdck's +0.065 before deploy.

**S5 bias-correction upgraded (2026-08-27).** The old `_bias_label` (affine on near-neighbour anchors, sim0=0.5) was
a no-op for mdck (no NVS that close). Rewrote `_bias_label(method, sim0, min_anchors)` — per-fold, train-only
(leakage-free): **`shift`** (default; match added-NVS MEDIAN to internal-train median — targets the constant offset,
always computable), **`affine`** (match median + IQR — offset + scale), **`anchor`** (near-neighbour affine, falls
back to `shift` when < min_anchors). Runner flag `--s5_methods shift,affine`; arms `S5<method>_tau*`. Decision metric =
whether any S5 arm's R²det clears the internal-only 0.474 line. Tests: `test_bias_correction_recalibrates_to_internal_scale`.

**Webapp switched to H237 + conf_recal (2026-08-26, `webapp/app.py`).** `_discover_champions` now gathers `adme_<ep>`
sklearn models keyed by features_type and **prefers H237 over H236 per endpoint** (so it works before/after deploy
completes). It `joblib.load`s each bundle for `model` + `feature_cols` + `calibration` in one read (`load_model`
dropped the extra keys). Confidence via new `_confidence(std, c)` = **conf_recal** `exp(-clip(recal_a+recal_b*std,0)/rmse_cv)`
when a calibration is bundled, else the training-label-std fallback `exp(-std/sigma)`. Featurizer switched to **H237**
(its columns cover H236 fallbacks, so one featurizer serves both; needs `descriptastorus`, present in `ML`). Eyebrow +
docstring updated. `_confidence` unit-tested (bounded, monotone, matches closed form, both fallbacks). Restart the app
after deploy finishes so it picks up the new H237 models.

**build_ML_data fully generic (2026-08-25).** The bespoke `build_ML_data_{solubility,logd,mdck}` are gone;
all 8 route through `DATA._endpoint_ML(endpoint)` (aliased for every endpoint). The only per-endpoint
difference was the solubility label cap — now config-driven: `ADME_ENDPOINTS[ep]['label_cap_raw']` (raw
units, applied in modelling space via the transform); solubility=15000 µM, others uncapped. `_endpoint_ML`
reads `self.params` (stored in `load_df_internal_exp_all`). Tests: `tests/test_build_ml_data.py` (synthetic
data — cap, feature merge, NaN/inf drop, SMILES dedup-prefers-internal, all-8-aliases).

**get_<k>_data also fully generic (2026-08-25).** The bespoke `get_{solubility,logd,mdck}_data` are gone;
all 8 route through `DATA._endpoint_dfs` (internal transform via `_TF`, cell-line `filter`, public-file
concat, `raw`=inverse). Added their public files to config `ENDPOINT_PUBLIC_FILES` (solubility:
[public_solubility], logd: [public_logd], mdck: [public_novartis_mdck, public_admetlab_mdck]). The alias
loop now sets BOTH `get_<ep>_data` and `build_ML_data_<ep>` for all 8. So the ONLY per-endpoint bespoke
code left is config (transform/unit/filter/label_cap_raw + the file lists). Test added for `_endpoint_dfs`
(transform/filter/multi-file-concat/raw).

**caco2 temporal split is degenerate (2026-08-25).** The newest 20% of INTERNAL caco2 compounds (the
temporal test slice, SRB-id order) all share ONE identical measured value (`test_unique_labels=1`), so
`real_y` is constant and Pearson/R²/linregress are mathematically undefined — this crashed
`assess_all_endpoints` at the caco2 `internal_temp` arm. The split LOGIC is correct; caco2's newest block
is genuinely constant (other 7 endpoints fine). Fix: `ML_Reg.get_reg_metrics_from_preddf` now guards
constant/`n<2` inputs — returns `nan` for pearson_r/r2/r2det/spearman_rho (RMSE/MAE still computed) instead
of raising. So caco2's temporal arms report `nan` correlations (honest); the run completes.

## Systematic deployment runs — vignette scripts (2026-07-18)

Two `PARAMS/DATA/OUTPUT/MAIN` runners in `python/` (user's preferred class shape) built this session,
scored on a **LOCAL per-endpoint temporal split** (newest 30% of *each endpoint's* compounds — fixes
the global split's solubility 29/91 train/test skew; also makes rlm/caco2 scorable). H236 features only
(DS ablation: mean Δ ≈ +0.018 r², mixed sign → not worth it; deployable via MLTrail's H236 featurizer).

**`run_RF_SingleTask_systematic.py`** (env `ML`) — champion RF, 8 endpoints × 4 arms (internal/augmented
× temporal/CV), pred_dfs → `output/predictions_runs/<ep>/`, registers deployable H236 models to MLTrail
(`adme_<ep>`). H236 cache in `output/features/`; `--resume` skips done endpoints. **Final temporal r²
(augmented, best datasets):** caco2 0.856 · mdck 0.321 · ppb 0.316 · logd 0.309 · mlm 0.221 · rlm 0.057 ·
sol 0.048 · hlm 0.002. **CV r² (robust):** logd 0.81 · sol 0.73 · mlm/rlm ~0.55/0.32 · caco2 0.55 · etc.

**Augmented-source policy (config `RF_SINGLETASK.augmented_sources`, config-vetted per endpoint):**
solubility=EXP · logd=EXP+NVS+ADM · hlm=EXP+NVS · mlm=NVS · rlm=EXP+NVS · caco2=EXP+NVS+ADM ·
**mdck=NVS · ppb=EXP+NVS**. Decided by:
- **ADMETlab (ADM) is PER-ENDPOINT, not uniformly bad** (2026-07-18 ablation, augmented-temporal): drop ADM
  → mdck **0.163→0.321**, ppb **0.149→0.316** (ADM HURTS); but ADM HELPS logd (0.31, −0.07 if dropped) and
  caco2 (0.86, −0.11 if dropped) → kept. solubility already EXP-only (ADMETlab predicted poisons it).

**`run_Chemprop_SystematicGroups.py`** (env `chemprop`, GPU) — multitask counterpart, **augmented+temporal
only** (no CV/internal — too small for a DNN). 3 groupings {sol,logd},{hlm,mlm,rlm},all-8 (autoresearch
best), each scored on the **same RF local-temporal tests** (leakage-safe: hold out the UNION of members'
tests, score each endpoint on its own newest-30%). Reads the SAME config-vetted augmented sources + the
HPO's `best_config.json` hyperparams at run time. Saves model dirs → `output/chemprop_models/<grp>/`;
**MLTrail deferred** (v1 can't predict chemprop — `backends.py` stub). Guarded launcher
`run_chemprop_groups.sh` waits for the HPO to fully exit, then runs on the finalized datasets.

**FINAL head-to-head (2026-07-19, DONE), same local-temporal tests, in-house Pearson r²** — RF internal-only
· RF augmented · Chemprop(best grouping) → deploy:

| endpoint | n | RF internal | RF augmented | Chemprop (best grp) | deploy → r² |
|---|---|---|---|---|---|
| solubility | 36 | 0.011 | 0.048 | **0.484** (all8) | Chemprop-all8 → 0.484 |
| logd | 96 | 0.141 | **0.309** | 0.288 (all8) | RF-aug → 0.309 (~tie) |
| hlm | 98 | 0.015 | 0.002 | **0.217** (clearance) | Chemprop-clearance → 0.217 |
| mlm | 98 | 0.023 | 0.221 | **0.323** (clearance) | Chemprop-clearance → 0.323 |
| rlm | 12 | 0.068 | 0.057 | **0.148** (clearance) | Chemprop-clearance → 0.148 |
| caco2 | 29 | **0.879** | 0.856 | 0.608 (all8) | RF-internal → 0.879 |
| mdck | 33 | 0.352 | 0.321 | **0.444** (all8) | Chemprop-all8 → 0.444 |
| ppb | 21 | 0.118 | **0.316** | 0.066 (all8) | RF-aug → 0.316 |

**Chemprop wins 5 (sol, hlm, mlm, rlm, mdck), RF wins 3 (logd, caco2, ppb).** Multitask sharing rescues
the fragile endpoints RF couldn't touch (sol 0.05→0.48, hlm 0.00→0.22 — biggest wins of the project).
caco2 is the only endpoint where augmentation doesn't help temporally (RF internal 0.879 > aug 0.856).
**Grouping matters:** hlm/mlm/rlm want the 3-task *clearance* block (collapse to ~0 in all8); sol/logd/mdck
want *all8*; the 2-task *sol_logd* grouping is worst for both its members (don't ship). **Deploy stack:**
clearance→chemprop-clearance · sol/logd/mdck→chemprop-all8 · caco2/ppb→single-task RF.

**Chemprop CV (2026-07-19, RUNNING)** — added a `--cv` path to `run_Chemprop_SystematicGroups.py`
(multitask analog of RF `eval_cv`): one shared **compound-level** K-fold split per grouping (a compound's
graph can't split train/test), **public always in train**, pooled out-of-fold predictions per endpoint →
`pred_<grp>_cv.parquet` + `summary_chemprop_cv.csv`. **⚠️ CORRECTED 2026-09-02 — the original claim here
("CV r² directly comparable to RF `internal_cv`/`augmented_cv`") is WRONG. It is NOT comparable.**
`cv_compound_ids` is `tgt.dropna(subset=endpoints, how='all')` = the **UNION** of internal compounds with
>=1 member endpoint measured, folded ONCE at compound level for the whole grouping. So a single endpoint's
OOF rows are whatever subset of each union fold happens to have that endpoint measured — a DIFFERENT
partition (and different train membership) from RF's per-endpoint 5-fold over only that endpoint's measured
compounds (e.g. caco2: RF folds 95 caco2 compounds; all8 folds every internal compound with any of the 8).
Train AND val membership differ, so grouping-CV vs RF numbers must not be compared. Running the 2 winning groupings via `run_chemprop_cv.sh` (detached): **clearance first
(~10h), then all8 (~20h)**; 5 folds each, same tuned HPO hyperparams + 50 epochs as the temporal run. Fold
models are throwaway (`persist=False`); the deploy artifacts remain the temporal `output/chemprop_models/`.

**Chemprop MLTrail deployment (2026-07-19) — NO LONGER DEFERRED.** MLTrail now predicts chemprop natively
(backend built + tested in the MLTrail repo — shells out to a chemprop CLI, works cross-env; see MLTrail
wiki 2026-07-19). Register the saved grouping models with `run_Chemprop_SystematicGroups.py --register`
(framework=chemprop, model_type=multitask_regression, target_columns=endpoints; idempotent `adme_mt_<grp>`;
runs a public-SMILES deploy sanity). Predict via `registry.predict(id, df, smiles_column=...)` → one column
per endpoint (modelling space, same as RF — no inverse transform). Smoke-verified end-to-end on the real
clearance model (hlm/mlm/rlm) from the `ML` env, CPU, ~6.5s. Not yet registered into the production vault
(awaiting go-ahead + which groupings).

**Metric panel sweep (2026-07-20) — temporal Pearson-r² was masking miscalibration.**
`python/compute_metrics_sweep.py` computes Pearson-r² + **R²_det (coeff of determination)** + RMSE + MAE +
Spearman + `calib_gap`(=Pearson-r²−R²_det) over all 63 saved pred_dfs → `output/predictions_runs/metrics_all.csv`.
Findings (settled):
- **CV is calibrated, temporal is NOT.** Every CV arm has calib_gap≈0 (R²_det≈Pearson-r²: e.g. logd
  internal_cv 0.809/0.801, sol 0.703/0.702). Temporal arms have hugely NEGATIVE R²_det (worse than the
  mean) — caco2 aug_temporal Pearson 0.856 but **R²_det −0.56, RMSE 0.725**; rlm temporal R²_det −120 (n=12).
  The small-n temporal Pearson-r² is correlation on a handful of points with terrible calibration → **trust
  CV for selection, not temporal.**
- **caco2 ADM decision FLIPS.** With-ADM aug_temporal is miscalibrated (R²_det −0.56, RMSE 0.725); **no-ADM
  is genuinely good (R²_det +0.607, RMSE 0.364, ≈ its CV 0.400/0.733).** The 0.856 Pearson was bias masked
  as correlation. → **caco2 should DROP ADM** (join mdck/ppb). logd holds up WITH ADM on every metric — keep.
- **Public-only is rank-good, calibration-poor:** transfers in Spearman (0.65–0.76) but negative R²_det
  (hlm clearance_publiconly −0.63 at Pearson 0.386) — absolute predictions on our compounds still need internal.
- Convention going forward: report R²_det + RMSE alongside in-house Pearson-r²; a large calib_gap = the
  "correlated but biased/flattened" failure.

**Public-only → internal experiment (2026-07-19, BUILT — run after CV).** External-validation /
domain-transfer baseline: train each endpoint's **winning** model on **public data ONLY** (zero internal
compounds in train) and predict **ALL** internal compounds. Isolates pure public→internal transfer (the
floor internal data lifts us above; every other run keeps internal in train). Arms mirror the deploy split:
- RF: `run_RF_SingleTask_systematic.py --public-only [--endpoints ...]` → `eval_public_only` (train=public
  ids, test=all internal via `K_fold_by_defined_IDs`) → `summary_public_only.csv` + `pred_public_only.parquet`.
- Chemprop: `run_Chemprop_SystematicGroups.py --public-only --groupings clearance all8` → `build_public_only`
  (all internal→test, public→train+10% val; verified 0 internal leakage) → `summary_chemprop_publiconly.csv`.
- Combine: `combine_public_to_internal.py` picks the winner per endpoint (config `PUBLIC_TO_INTERNAL.winners`)
  → `summary_public_to_internal.csv` (publiconly_r2 vs deploy_temporal_r2 = the transfer gap).
Launcher `run_public_to_internal.sh` waits for CV, runs both arms + combine. **Winners map = current
temporal head-to-head; REFRESH from CV before trusting the combined table.** Same tuned HPO hp + 50 epochs.

**RESULTS (2026-07-20, public→internal r², winner per endpoint, test = ALL internal):** logd 0.708 (RF) ·
caco2 0.536 (RF) · mlm 0.494 · hlm 0.386 · rlm 0.368 (clearance) · mdck 0.199 · solubility 0.181 (all8) ·
ppb 0.006 (RF). **Two tiers:** (a) public data alone already transfers well — logd + the clearance panel
(hlm/mlm/rlm) + caco2 (r² 0.37–0.71 with ZERO internal compounds); (b) genuinely need internal — ppb
(0.006, public useless), solubility (0.18), mdck (0.20). **CAVEAT:** public-only is scored on ALL internal
(n=317/324/…), the temporal deploy number on the newest-30% (n=96/98/…) — different/harder test, so
public-only ">" temporal for logd/clearance is largely a test-set artifact, NOT evidence internal hurts.
Clean with-internal reference = CV (also pooled over internal); recompute the gap vs CV when CV lands.

**Chemprop HPO** — `chemprop_hpopt.py` + `run_hpopt.sh`: Optuna TPE (offline, no ray/telemetry), stopped
early at trial 29/40 (plateaued 2026-07-19). **Best = trial 21, val_loss 0.36 vs stock-default 0.45 (−20%).**
Tuned config is much larger + regularized vs the autoresearch stock defaults: depth 6 (vs 3), message-hidden
1800 (vs 300), ffn 2×1200 (vs 1×300), dropout 0.15 (vs 0.0), batch 256 (vs 64), sum aggregation (vs norm).
`best_config.json` feeds the grouping run. `torch==2.13.0+cu126` for the A6000 GPU.

## Multitask ADME regression (2026-07-07, `autoresearch/predict_adme/`)

Extension of the solubility exercise to the full in-house ADME panel as **regression**. Goal:
per-endpoint single-task models + **one masked multitask Chemprop** over all endpoints, systematically
testing which public data helps. Features: MF fingerprints (`rdkit_tools.compute_H236_features`) +
Descriptastorus (`RDKit2DNormalized`). HARD RULE enforced: SMILES never viewed/printed.

**In-house data:** `data/20260707_all_adme.csv` (326 cmpd, CDD export). Endpoint spec in
`config/config.yaml → ADME_ENDPOINTS`; extracted by `python/extract_adme.py` to modelling space.
Compound id = `name` (SRB-XXXXXXX; digits = temporal recency). 8 endpoints (transform, n non-null):
solubility (log10 µM, 120) · logd (identity LogD7.4, 317) · hlm (log10 CLint, 324) · mlm (log10, 324) ·
rlm (log10, 39) · caco2 (log10 Papp A→B, 95) · mdck (log10 Papp A→B, 109) · ppb (logit of fu, 69).

**R² convention (2026-07-07): all reported R² = in-house `Statistics_tools.rsquared` = squared Pearson r
(offset/scale-invariant, always ≥0).** sklearn coeff-of-determination is kept as `r2_det` (penalizes
calibration, can go negative) for transparency. The two diverge sharply on the temporal split: strong
*correlation* (high Pearson r²) can coincide with poor *calibration* (very negative r2_det).

**Internal-only regression baseline — the metric to beat** (champion RF n200/md20/mf0.3/msl2, MF features;
`baseline_eval.py`). R² = Pearson r² (r2_det in parens where it diverges):
| endpoint | rand5 R² | rand5 Spearman | temporal R² | temporal Spearman |
|---|---|---|---|---|
| logd | 0.804 | 0.889 | 0.119 (det −1.11) | 0.475 |
| caco2 | 0.734 | 0.853 | **0.876** (det 0.227) | 0.578 |
| solubility | 0.706 | 0.777 | 0.012 (det −2.56) | 0.358 |
| mlm | 0.630 | 0.802 | 0.059 (det −10.4) | 0.206 |
| hlm | 0.567 | 0.705 | 0.004 (det −11.2) | 0.042 |
| mdck (MDR1) | 0.482 | 0.504 | 0.341 (det 0.294) | 0.369 |
| ppb | 0.435 | 0.611 | 0.088 (det −0.43) | 0.274 |
| rlm | 0.077 | 0.313 | 0.072 (det −174, n=12) | 0.054 |

- **Interpolation works** everywhere except rlm (n=39 too small): rand5 Pearson r² 0.44–0.80, Spearman 0.4–0.89.
- **Extrapolation, re-read under Pearson r²:** the earlier "catastrophic collapse" was a *calibration* failure
  (r2_det −9 to −174), NOT a correlation failure. By Pearson r², caco2 extrapolates well (0.88), permeability/mdck
  moderately (0.34), while clearance (hlm 0.004 / mlm 0.059 / rlm 0.072) and sol/ppb have genuinely **weak temporal
  correlation** (Spearman ≈0.04–0.27). So the newest-30% chemistry mainly breaks clearance *ranking*; where models
  keep the ranking (caco2/logd/mdck) only the absolute scale drifts. → public data still most needed for clearance.
- Caches: `internal_targets.parquet`, `internal_MF.parquet` (325×4270; 1 dup SMILES dropped). Descriptastorus
  (`internal_DS.parquet`) pending `pip install chemprop descriptastorus` into env `ML` (added to requirements.txt).
- Public-data search: deep-research run `wf_56ecaf77-357` (TDC ADMET group, Biogen-Fang, ChEMBL, AZ, Polaris).

**Public-data → in-house unit mapping (2026-07-07 deep-research, all HIGH-confidence/verified).**
Per-endpoint best public source and whether it merges directly, needs conversion, or has no matching-unit source:
| endpoint | public source | n | public unit | → in-house transform | tier |
|---|---|---|---|---|---|
| logd | Lipophilicity_AstraZeneca (TDC) | 4200 | logD@7.4 | as-is (identity) | **direct** |
| hlm | Clearance_Microsome_AZ (TDC) | 1102 | mL/min/g ≡ µL/min/mg | log10, no numeric change | **direct** |
| caco2 | Caco2_Wang (TDC) | 906 | log10 Papp (cm/s) | +6 (cm/s→1e-6 cm/s) | convert |
| ppb | PPBR_AZ (TDC) | ~1614 | **%bound** | fu=(100−%b)/100→logit | convert |
| hlm (aux) | Biogen-Fang HLM | ~3087 | **mL/min/kg** (bw-scaled) | ÷(MPPGL·LW) physiol. scaling→log10 | convert⚠️ |
| rlm | Biogen-Fang RLM | ~885+ | **mL/min/kg** (bw-scaled) | ÷physiol. scaling→log10 | convert⚠️ |
| mlm | — none — | | | multitask transfer from hlm/rlm only | **no direct** |
| mdck | — Biogen is efflux ratio (B-A/A-B), not Papp — | | | pretrain/secondary only; Papp unrecoverable from ER | **no direct** |

- Biogen-Fang (local `data/public_solubility/biogen_fang_adme/ADME_public_set_3521.csv`) cols: LOG HLM_CLint & LOG RLM_CLint (mL/min/kg), LOG MDR1-MDCK ER, LOG SOLUBILITY PH 6.8 (µg/mL), LOG PPB human/rat (%unbound). **No LogD, no Caco-2, no MLM.**
- HLM/RLM scaling ⚠️: mL/min/kg = µL/min/mg × MPPGL × LW /1000 (human MPPGL≈32 mg/g, LW≈20 g/kg → ÷0.64; rat ≈45×40 → ÷1.8). Constant offset in log space → ranking preserved; absolute calibration approximate. Cleaner HLM source = Clearance_Microsome_AZ (direct).
- TDC datasets pulled via PyTDC (`admet_group.get(...)`, scaffold split, CC-BY-4.0; downloads public data only). Added `PyTDC>=1.1.0` to requirements.txt.
- Also available (not primary): Half_Life_Obach (667, hr), VDss_Lombardo (1130), Clearance_Hepatocyte_AZ (1020, µL/min/10^6cells — different basis, not mergeable).

## Session progress log — multitask ADME (append-only, for crash/violation traceability)

Updated incrementally so a mid-session termination is traceable to the last safe step.
**Data-safety rule in force:** SMILES never read/printed. Notebook `.ipynb` files are NEVER `Read`
(their cell OUTPUTS embed SMILES + structure thumbnails — e.g. `df_all.head(3)` in cell 5 of
`Multitask_adme_preds.ipynb`); inspect only cell *sources* via a json script that strips `outputs`.
Public CSVs with a `smiles` column are passed to feature fns programmatically, never printed.

- **2026-07-07** — Prior session terminated by an API-side `violation` error (no local hook/log exists,
  so not a local guardrail). **Likely cause identified this session:** a subprocess/script error can dump
  in-house SMILES into stdout, which then crosses the wire. Concretely, a bug passed a test *DataFrame*
  where a file *path* was expected → `str(df)` (full SMILES table) went into a chemprop command and got
  echoed in the traceback. **Fix:** all chemprop subprocess stdout/stderr now redirect to LOCAL logfiles
  (`_run_quiet` in `run_chemprop_multitask.py`), never to our streams; errors raise a clean message only.
  General guardrail: any code that shells out over the in-house CSV must redirect child output to disk.
  Notebook `.ipynb` reads remain forbidden (sources-only parsing).
- ✅ Endpoint spec + `extract_adme.py` (8 endpoints → modelling space). Verified 325×8.
- ✅ In-house caches: `internal_targets.parquet`, `internal_MF.parquet` (325×4270).
- ✅ Internal-only baseline (table above).
- ✅ Deep-research public-data mapping (table above) + config `ADME_PUBLIC`/`ADME_SCALING`.
- ✅ `python/harmonize_adme.py` — per-endpoint public harmonizers to modelling space (config-driven
  `ADME_PUBLIC`/`ADME_SCALING`). Biogen path verified (rlm: 3054 cmpd, log10 µL/min/mg). TDC paths need PyTDC.
- ✅ `autoresearch/predict_adme/run_one.py` — regression experiment (modes internal/external/pooled ×
  splits random5/temporal × features MF/DS/MF+DS × model). Internal mode verified vs baseline
  (logd R²0.797, caco2 0.726/temporal 0.270, hlm 0.540); external fails gracefully w/o public cache.
- ✅ `autoresearch/predict_adme/build_public_features.py` — harmonize + attach MF/DS features to public parquets (needs PyTDC/DS).
- ✅ **Env ready (2026-07-07):** separate `chemprop` env (py3.11) created — chemprop 2.2.4, descriptastorus 2.8.0,
  PyTDC 1.1.15, torch 2.12.1, rdkit 2023.9.6. **NOT** the `ML` env (which keeps xgboost 3.2, rdkit 2025.9.3).
  Two-env split documented in README.md. build_public_features + Chemprop run in `chemprop`; XGB single-task
  arms run in `ML` (chemprop env lacks xgboost); parquet feature caches are portable between them.
  ⚠️ rdkit differs across envs (2025.9.3 vs 2023.9.6) — keep one model's features from a single env.
- ✅ **Campaign complete (2026-07-07).** Public features built (caco2 910, hlm 4189, logd 4200, ppb 1808,
  rlm 3054; MF+DS, 4474 cols). Single-task campaign = 168 experiments (`logs/autoresearch.jsonl`,
  `logs/summary.md`). Chemprop multitask temporal+random @50 epochs (`chemprop_run/metrics_*.json`). See Results below.

## Evaluation splits — how public data enters training (single-task, `run_one.py`)

Public data (**B**) only ever AUGMENTS TRAINING; the test set is ALWAYS held-out in-house (**A**). So every
mode is scored on the identical in-house labels → directly comparable. Three modes × two splits:

**random5** — `KFold(5, shuffle, seed=42)` over in-house A only:
- `internal` (baseline): fold i trains on `A\Aᵢ`, predicts held-out `Aᵢ`. (e.g. fold1 train A₂A₃A₄A₅ → predict A₁)
- `pooled`: **B fixed in every fold's train**, only A rotates — fold1 train `(A₂A₃A₄A₅ + B)` → predict A₁;
  fold2 train `(A₁A₃A₄A₅ + B)` → predict A₂; … B is never in the test fold.
- `external`: train on **B only** (no A in training) → predict held-out `Aᵢ` ("can public alone predict us?").
The 5 held-out predictions are concatenated out-of-fold; the metric is computed once over all of A.
It is a TEST fold (no per-fold hyperparameter tuning, no early stopping → no tuning leakage).

**temporal** — replaces the 5-fold with a single split: A sorted by SRB id, oldest 70% → train, newest 30% →
test; B still fixed in train (pooled/external). Tests prospective extrapolation to newer chemistry.

Leakage guard: experimental B is InChIKey-deduplicated against A, so a B twin of a test compound can't leak into train.
(Novartis stacking surrogate is trained on Novartis only, so its prediction-as-feature for A is also leakage-free.)

## Results — multitask ADME regression (2026-07-07)

**Single-task: does experimental public data beat the in-house-only baseline?** (champion RF, in-house
Pearson r² on the same test; `logs/summary.md`). Δ = best-public − baseline (both random5 and temporal):
| endpoint | rand5 baseline→best (Δ) | temporal baseline→best (Δ) | verdict |
|---|---|---|---|
| logd | 0.821→0.848 (+0.026) | 0.141→0.355 (**+0.214**) | public HELPS (pooled) |
| hlm | 0.590→0.664 (+0.074) | 0.015→0.100 (+0.085) | public HELPS |
| rlm | 0.154→0.526 (**+0.372**) | 0.068→0.217 (**+0.149**) | public HELPS (pooled) |
| ppb | 0.509→0.628 (+0.119) | 0.118→0.328 (**+0.210**) | public HELPS |
| caco2 | 0.744→0.726 (−0.018) | 0.879→0.833 (−0.046) | baseline wins (internal already strong) |
| solubility | 0.703→0.787 (+0.085) | 0.044→0.313 (**+0.269**) | public HELPS (thermo+kinetic exp) |
| mlm | — no experimental public — | — | multitask/pseudo-label only |
| mdck (MDR1) | — no experimental public — | — | multitask/pseudo-label only |

- **Under in-house Pearson r², public data still HELPS logd/hlm/rlm/ppb** — most on the temporal split
  (+0.15 to +0.21). caco2 is the exception: internal is already strong (0.74/0.88), so public slightly dilutes it.
- (Earlier sklearn-R² framing showed huge temporal "rescues"; those were calibration fixes — the correlation
  gains are the more modest, honest numbers above.) Best public config is usually **pooled** (public fixed in
  train + internal CV) — external-only ranks well but has a calibration offset (esp. caco2/rlm) that pooling
  corrects. DS (Descriptastorus) helps logd temporal; MF+DS best at random.

**Multitask Chemprop D-MPNN (8 masked endpoints).** exp-only vs all-sources (+Novartis+ADMETlab) pooled as
train; in-house Pearson r² on internal test (`run_chemprop_multitask.py <split> 50 <exp|all>`; metrics_<split>_<mode>.json).
Temporal split (reliable test coverage n=62–98):
| mode | logd | mlm* | hlm | solubility | mdck* | ppb |
|---|---|---|---|---|---|---|
| exp-only | 0.131 | 0.350 | 0.047 | **0.272** | **0.243** | **0.070** |
| all-sources | **0.430** | 0.360 | **0.109** | 0.105 | 0.132 | 0.001 |
(rlm/caco2 temporal n/a: 0 / all-constant test compounds under the global split.)
- **Random/interpolation: all-sources beats exp for nearly every endpoint** (logd 0.88→0.91, hlm 0.59→0.73,
  mlm 0.72→0.86, caco2 0.80→0.84, mdck 0.46→0.66) — but random per-endpoint n is tiny (3–33), directional only.
- **Temporal: mixed.** all-sources hugely helps **logd (0.13→0.43, best logd temporal seen)** and hlm, ties mlm,
  but HURTS solubility/mdck/ppb (pseudo-label noise dominates on newest compounds). → one giant all-8/all-sources
  model is NOT uniformly best; motivates endpoint-grouping + per-group source selection.
- ⚠️ Chemprop metrics use a single 20% (random) / newest-30% (temporal) holdout over ALL compounds, so per-endpoint
  test n is small (9–33 random) and NOT directly comparable to single-task OOF; sparse endpoints (rlm n=3, ppb n=6,
  sol n=9) are noisy. Temporal R² all negative (extrapolation hard), Spearman positive for logd (0.54)/mlm (0.23).
- ⚠️ Global temporal split leaves sparse endpoints uncovered: caco2 temporal test = 14 compounds ALL at one value
  (assay ceiling) → unscorable; rlm temporal test = 0. Single-task per-endpoint temporal split covers these better.

## Full-dataset re-run (2026-07-13, `run_full_campaign.sh`) — RF results VALID, Chemprop PENDING re-run

Re-ran the campaign with UNCAPPED public data: solubility 10K→**106K**, Novartis 6K→**273K** (full),
ADMETlab 10K→**63K** (full); config `NOVARTIS_SUBSAMPLE`/`ADMETLAB_SUBSAMPLE: full`. Experimental
TDC/Biogen sources were already full (logd/hlm/caco2/ppb/rlm) → those single-task numbers unchanged.
Capped run preserved in `logs/capped_backup/`. RF `n_jobs` capped at 32 (256 gave NO speedup —
RF tree-parallelism saturates ~32 on the 4.5k-feature matrix; ~7 min/fit on 273K, benchmarked).

**Full vs capped, TEMPORAL (in-house Pearson r²) — where full data moved the needle (RF, valid):**
| endpoint | capped best | full best | source of the gain |
|---|---|---|---|
| ppb | 0.305 | **0.496** | full Novartis+exp (source_contribution EXP+NVS); +0.19 |
| solubility | 0.313 | **0.426** | full 106K experimental (single-task external/all); +0.11 |
| mlm | 0.211 | **0.326** | full Novartis (novartis_experiments nvs_pooled); +0.115 |
| mdck | 0.414 | 0.441 | full Novartis (nvs_external); +0.03 |
| logd | 0.416 | 0.417 | ~unchanged (ADMETlab-full negligible; exp already full) |
| caco2 | 0.882 | 0.886 | internal still wins; pooling public dilutes |
| hlm / rlm | 0.031 / 0.129 | 0.018 / 0.116 | weak either way (small n / weak temporal signal) |

- **Confirms the size hypothesis at scale:** full public data most helps EXTRAPOLATION (temporal) on the
  data-hungry endpoints — **ppb, solubility, and the gap endpoint mlm**. Interpolation (random5) already
  saturated at the cap (e.g. solubility 0.703→0.778, ≈cap level) → full sets buy prospective, not interpolative, accuracy.
- **Gap endpoints (mlm, mdck) confirmed reliant on full Novartis pseudo-labels** (mlm temporal 0.21→0.33).
- Provenance: `logs/summary.md`, `logs/source_contribution.json`, `logs/novartis_experiments.json`.

**⚠️ Chemprop multitask + Chemeleon (Phase 3) results from this campaign are INVALID — stale-checkpoint bug.**
`run_chemprop_multitask.py` / `task_transfer_gain.py` selected the prediction checkpoint via
`sorted(rglob('best*.ckpt'))[0]` (LEXICOGRAPHIC), which picked a prior capped run's checkpoint
(`best-epoch=14`, Jul 7) over the full-data one (`best-epoch=24`, Jul 12) left in the same model_dir →
the "full" Chemprop metrics matched capped to 8 sig figs. **Fixed 2026-07-13** (select newest ckpt by
mtime). Phase 3 (multitask ± Chemeleon + grouping_validation, temporal+random) must be RE-RUN with the
fix; do NOT trust `chemprop_run/metrics_*` from the 2026-07-10 campaign. Capped Chemprop/Chemeleon
numbers in the 2026-07-07 results below remain valid (they were self-consistent within that run).

**Chemprop combined-CSV redesign (2026-07-13): multi-endpoint pseudo-label sources now WIDE.** Previously
`build_combined` appended each public source per-endpoint, so a Novartis compound (predicts all 7 endpoints)
became 7 single-endpoint rows → 2,351,939-row combined CSV, Novartis 81%, and the D-MPNN re-encoded each
Novartis molecule 7× per epoch. Now Novartis (273,638×7) and ADMETlab (63,136×5) are consolidated to ONE
wide row per compound (merge on the unique synthetic `compound` id — NOT smiles, which is non-unique in
ZINC/ChEMBL and explodes the join to 18M rows). Experimental sources stay per-endpoint (each is a distinct
single-endpoint dataset). Combined CSV: **2,351,939 → 457,567 rows (5.1×)**, same ~2.35M supervised label
cells, each molecule encoded once/epoch (≈5× faster, correct per-epoch weighting). Shared helper
`run_chemprop_multitask.public_rows(endpoints, mode)`; `task_transfer_gain.build` reuses it (target-restricted).

## Endpoint associations for multitask grouping (2026-07-07, data-driven)

Spearman correlation between endpoints on in-house co-measured compounds → hierarchical clustering
(cheap proxy for "which tasks belong together"; rigorous = Standley 2020 pairwise transfer-gain). Clusters:
- **Metabolic clearance {hlm, mlm, rlm}** — strong & robust: mlm–rlm 0.80, hlm–mlm 0.70, hlm–rlm 0.53 (large n).
- **Lipophilicity axis {solubility, logd}** — logd–sol −0.58 (anti-corr but linked); logd also bridges clearance
  (logd–hlm 0.42, logd–rlm 0.52).
- **Isolates: caco2, mdck, ppb** — weak/no correlation with others. **caco2–mdck ρ=0.01** (n=28): grouping the two
  "permeability" endpoints is NOT data-supported here; mdck is essentially an isolate (also weakest single-task).
- Groupings to test in multitask: {hlm,mlm,rlm} (endorsed), {sol,logd}, {caco2,mdck} (hypothesis test), all-8, singletons.

## Dataset SIZE effect — solubility 10K vs full 106K (2026-07-07, `solubility_size_experiment.py`)

Public solubility (thermo+kinetic exp), champion RF MF+DS, in-house Pearson r² on internal test:
| split | internal | pooled 10K | pooled full(106K) | external 10K | external full |
|---|---|---|---|---|---|
| random5 | 0.691 | 0.733 | 0.731 | 0.418 | 0.544 |
| temporal | 0.009 | 0.091 | **0.214** | 0.095 | **0.227** |
- **Interpolation saturates at 10K** (0.733≈0.731) but **temporal extrapolation ~doubles with the full set**
  (pooled 0.091→0.214). More diverse public data helps prospective prediction. → for the BEST deployable model,
  use FULL public sets; subsampled pseudo-labels (Novartis 6K, ADMETlab 10K) likely leave temporal gains on the table.

## Standley pairwise transfer-gain — which endpoints to multitask together (2026-07-07)

`task_transfer_gain.py`: train Chemprop on each single task + each pair, gain[A][B]=R2(A|{A,B})−R2(A|{A}),
in-house Pearson r² on internal test. Modes: internal / exp (+experimental public) / all (+Novartis+ADMETlab).
- **internal-only is UNRELIABLE** (confirmed the ~325-compound concern): matrix dominated by small-n artifacts —
  rlm (n=39) shows absurd +0.5–0.7 gains from any partner; most pairs negative from diluting tiny data. Only
  robust signal: (hlm,mlm) on temporal (the clearance pair). → not usable for grouping decisions.
- **exp / all modes** pool public data so each task has thousands of TRAIN points (decision-relevant; matches
  the deployed model). ⚠️ augmentation fixes TRAIN volume, not TEST — internal test still small for sparse
  endpoints, so trust logd/hlm/mlm/solubility (n 120–324) most. Matrices still noisy/mode-dependent; robust signals:
  - **mlm gains most from multitasking** (single 0.28→ +0.26–0.34 paired with clearance/lipophilicity in random/exp);
    strongest partners rlm/sol/logd/hlm → supports putting mlm in the clearance/lipophilicity bloc.
  - **solubility gains broadly** (random/all: +0.13–0.29 from many partners; weak single→transfer helps).
  - **logd is self-sufficient** (single ~0.88, partners ~neutral).
  - **mdck & ppb unstable/mostly-negative** → likely better ALONE (or noise-limited).
  - Conclusion: transfer-gain is directional, not decisive at this test size → settle grouping by DIRECT validation
    (below). Artifacts `task_transfer_gain_<split>_<mode>.json`.

## Endpoint-grouping validation — direct multitask test (2026-07-08, `grouping_validation.py`)

Chemprop all-sources, per-endpoint in-house Pearson r² on internal test. Candidate groups vs single-task
& all-8 references. **Temporal (deployment):**
| endpoint | single | all-8 | clearance{hlm,mlm,rlm} | metab_lipo{+logd,sol} | best grouping |
|---|---|---|---|---|---|
| hlm | 0.20 | 0.11 | **0.33** | 0.29 | **clearance group** (≈3× all-8) |
| mlm | 0.30 | 0.36 | 0.39 | **0.42** | clearance/metab group |
| logd | 0.18 | **0.43** | — | 0.23 | all-8 |
| solubility | **0.21** | 0.11 | — | 0.05 | **single-task** (grouping HURTS) |
| mdck | 0.08 | **0.13** | — | — | all-8 (perm-pair 0.12 = no better) |
- **Focused clearance multitask {hlm,mlm,rlm} is the standout** — hlm 0.11→0.33, mlm best-or-tied — a small
  biologically-coherent group beats the giant all-8. **solubility is best ALONE**; **logd best in all-8**;
  **{caco2,mdck} permeability pairing does NOT beat all-8** (confirms corr ρ≈0 — mdck wants broad transfer, not caco2).
- Random/interpolation: all-8 ≈ best (more tasks/data help interpolation); grouping matters mainly at temporal.
- **Design implication:** no single architecture wins all endpoints → deploy a **clearance-specific {hlm,mlm,rlm}
  model**, **solubility single-task**, and logd/mdck/caco2/ppb from all-8 or single-task per the tables.
- Artifacts: `grouping_validation_<split>.json`.

## Source-contribution factorial — which dataset helps most, per endpoint (2026-07-07)

`source_contribution.py`: per endpoint × split, champion RF on MF+DS, pools internal + every non-empty
subset of the available sources {EXP experimental, NVS Novartis, ADM ADMETlab}, in-house Pearson r² on
the same internal test. Winner per cell (temporal = deployment-relevant):
| endpoint | internal | best source(s) | r² (Δ) |
|---|---|---|---|
| logd | 0.22 | **EXP+ADM** (combo) | 0.42 (+0.20) |
| ppb | 0.06 | **ADM** | 0.31 (+0.25) |
| mlm* | 0.08 | **NVS** | 0.23 (+0.15) |
| solubility | 0.01 | **EXP** | 0.12 (+0.11) |
| mdck* | 0.30 | **NVS** | 0.40 (+0.10) |
| rlm | 0.07 | **NVS** | 0.13 (+0.06) |
| hlm | 0.00 | NVS | 0.05 (+0.05) |
| caco2 | **0.88** | none (internal best) | — |

- **No single best dataset — sources specialize:** NVS → gap endpoints mlm/mdck (+rlm/hlm); ADM → ppb & (with
  EXP) logd; EXP → solubility. caco2 needs nothing (internal already 0.88).
- **More data ≠ better.** Pooling all three usually DILUTES: caco2 EXP+NVS+ADM 0.60 vs internal 0.88;
  logd EXP+NVS+ADM 0.33 vs EXP+ADM 0.42. Best = one well-chosen source or a specific pair.
- **Interpolation (random5):** internal wins/ties almost everywhere (only solubility+EXP, ppb+NVS, rlm+EXP+NVS
  help) — in-house interpolates its own chemistry; public/pseudo-labels pay off at temporal extrapolation.
- **Gap endpoints rescued by pseudo-labels** (their only signal): mdck 0.30→0.40, mlm 0.08→0.23 (Novartis).
- Artifact: `logs/source_contribution.json` (r2 + spearman per config).

## Novartis/NIBR predictions — 3-approach study (2026-07-07)

`data/protacdb2.0_zinc_chembl_dataset.csv` = Novartis/NIBR **in-silico ADME predictions** (not experimental)
on 273,706 public compounds (ZINC 200k, ChEMBL 70k, PROTAC-DB 3269). Columns `pred(...)` incl. the giveaway
`pred(Direct NIBR LogD7.4)`. Covers our two GAP endpoints (mlm via `pred(mLM LogCLint)`, mdck via
`pred(LE-MDCKv2_LogPapp)` — LE-MDCK proxy, not MDR1). Config `NOVARTIS_PUBLIC`; subsampled to 6000
(PROTAC-DB fully + ChEMBL/ZINC) with MF+DS features → `public_novartis_<ep>.parquet`. Modules:
`build_novartis_features.py`, `novartis_benchmark.py`, `novartis_experiments.py`.

**A1 — Benchmark (Novartis pred vs EXPERIMENTAL public, InChIKey overlap):** pseudo-labels RANK experimental
values well; Spearman / Pearson-r² / r2_det(calib), n: ppb 0.80/0.67/0.66 (168) · caco2 0.74/0.60/0.52 (100) ·
rlm 0.73/0.59/0.40 (41) · hlm 0.70/0.46/**−0.63** (171) · logd 0.69/0.51/0.43 (369). hlm ranks/correlates well
but absolute scale biased (r2_det<0). caco2 r2_det>0 confirms the identity unit-map (NIBR Caco-2 LogPapp is
log10(1e-6 cm/s), no offset — unlike Wang).

**A2/A3 — using the pseudo-labels (champion RF, MF+DS, same internal test as campaign).** Configs: `nvs_only`
(train ALL Novartis → predict every in-house cmpd, pure transfer), `nvs_pooled`/`expnvs_pooled` (distillation),
`stack`/`stack_exp` (Novartis-surrogate prediction as an extra feature). **R² = in-house Pearson r².**
Temporal split (deployment-relevant), R² per config:
| endpoint | internal | best Novartis config | its R² | verdict |
|---|---|---|---|---|
| mdck* | 0.30 | nvs_external / nvs_pooled | **0.41 / 0.40** | **Novartis win** (gap endpoint) |
| mlm*  | 0.08 | nvs_pooled (distill)      | **0.21** | **Novartis win** (gap endpoint) |
| ppb   | 0.06 | stack_exp                 | **0.28** | **win** (Novartis+exp) |
| logd  | 0.22 | stack                     | **0.30** | win (stacking) |
| caco2 | 0.88 | stack                     | 0.89 | tie (already high; pooling HURTS → 0.70) |
| rlm   | 0.07 | nvs_pooled                | 0.13 | marginal |
| hlm   | 0.00 | (all ≈0.03)               | 0.03 | none (weak temporal signal) |

- **Re-read under Pearson r², the picture inverts vs the earlier sklearn-R² report.** The old "big wins"
  (rlm, caco2) were *calibration* fixes: caco2 correlation is already 0.88 internally, and raw pooling actually
  *lowers* it (0.70). The GENUINE correlation gains from Novartis are on the **gap endpoints mdck (0.30→0.41)
  and mlm (0.08→0.21)** — where it's the only signal — plus **ppb (0.06→0.28, stack_exp)** and **logd (0.22→0.30, stack)**.
- **Stacking (A2)** is the safe default: at random5 stack ≈ internal everywhere (never hurts); at temporal it wins
  logd and ties caco2. **Distillation (A3)** is what helps the gap endpoints (mdck/mlm) and ppb, but can lower
  caco2. **Pure transfer (`nvs_only`)** correlates decently for logd 0.66 / caco2 0.44 / mdck 0.42 / mlm 0.26
  (Pearson r²), poorly for rlm/ppb — usable for ranking gap endpoints, not for absolute values.
- **Bottom line:** use Novartis mainly for the **gap endpoints (mlm, mdck)** via distillation/pooling, and as a
  **stacking feature** (stack/stack_exp) elsewhere where it's low-risk. It does NOT improve caco2 (internal already strong).
- Artifacts (both carry `r2` Pearson + `r2_det` sklearn): `logs/novartis_benchmark.json`, `logs/novartis_experiments.json`.

**Decisions (both RESOLVED):** (1) mdck **restricted to MDR1-MDCK** (2026-07-07) via config
`ADME_ENDPOINTS.mdck.filter {col: mdck_Cell line, contains: MDR1}` — drops 2 MDR2/MDR3 compounds
(n 109→107). Cell-line labels: `MDR1-MDCKⅡ` (106, unicode Ⅱ) + `MDR1-MDCK II` (3). PgP-inhibitor columns
excluded. Cleaner single-assay signal slightly *improved* the baseline: RF random5 0.421→**0.479**, temporal
0.254→**0.288**. `extract_adme` now supports an optional per-endpoint `filter` (contains-match, nulls the rest).
(2) solubility `…Thermodynamic Solubility (1)` — **RESOLVED**:
confirmed identical to the column used in `Solubility_sticky_cmps.ipynb` (cell 6: `Thermodynamic Solubility:
Thermodynamic Solubility (1) (μM)`), so consistent with prior solubility work. That experiment was classification
(label ≥ CUTOFF_SOL 10 µM); this ADME work models the same column as regression (log10 µM).

## Public solubility datasets (2026-06-25 deep-research + download)

Downloaded to `data/public_solubility/` (23 MB). Provenance: deep-research workflow `wf_842b6508-728`.

| Folder | Set | Rows | Measures | Units | License | Merge tier |
|---|---|---|---|---|---|---|
| `aqsoldbc_solcuration/clean,cure/` | SolCuration 7-set (aqsol, aqua, chembl, esol, ochem, phys = thermo; kinect = kinetic) | clean+cure each | 6 thermo + 1 kinetic | **logS** (unified `smiles,logS,weight`) | CC-BY 4.0 | **Core mergeable** (exclude kinect) |
| `aqsoldb/` | AqSolDB curated | 9,982 | aqueous (mixed types) | logS (mol/L) | CC0 1.0 | Pretrain (curate) |
| `llompart_curated/` | AqSolDBc (8,047) + OChemCurated (7,463) | — | thermo, quality-assessed | logS | Etalab/CC-BY | **Core mergeable** |
| `pharmabench/` | PharmaBench water-sol (final 11,701; preproc 14,818) | 11,701 | water, equilibrium-filtered (pH 7.0–7.6, HPLC) | **log10 nM** | open (Nature data) | **Core mergeable** (unit convert) |
| `esol_delaney/` | ESOL/Delaney benchmark | 1,128 | water solubility | logS (mol/L) | open (DeepChem) | Subset of above |
| `biogen_fang_adme/` | Biogen Fang 2023 (Polaris source) | 3,521 | aqueous @ pH 6.8 + 5 other ADME | µg/mL (log) | open | Multi-task |

**Already local (not re-downloaded):** PROTAC-PatentDB = `data/PROTAC_Patent_Compounds.xlsx` (63,136 PROTACs, mean MW 920 Da, **predicted props only, no experimental solubility**, CC-BY-NC-ND).

**Wiki-pS0 bRo5 anchor — partially recovered (2026-06-25):** the paper (Avdeef 2020, ADMET DMPK, DOI 10.5599/admet.794, PMC8915605) gives **no SMILES** (Table 1 = name + logS0 + MW for 31 bRo5 cmpds; full 3,065-cmpd DB is unreleased/book-only). Recovered **28/31** by resolving names→SMILES via PubChem (3 paper-specific paclitaxel analogs have no public structure). MW agreement 28/28 within 5%. Saved `data/public_solubility/wiki_ps0_bigmol/wiki_ps0_31_bigmol.csv`; wired into harmonizer as origin `Wiki-pS0`. NOTE: logS0 is **intrinsic** solubility (neutral form) — differs from target's apparent thermo solubility at fixed pH; close for these mostly-nonionizable big molecules. Resolver script: `scratchpad/wiki_ps0_resolve.py`.

**Solubility Challenge 2 — added (2026-06-25):** user supplied SI `data/public_solubility/solubility_challenge/ci0c00701_si_001.xlsx` (Llinàs 2020, JCIM, DOI 10.1021/acs.jcim.0c00701). Gold data in sheet `SET1 and SET2` (SET1=100 CheqSol train, SET2=32 shake-flask test); names + logS0, **no SMILES**. Recovered **129/132** (SET1 97, SET2 32/32) via PubChem. Saved `solchallenge_gold.csv`; wired into harmonizer as origins `SolChallenge-SET1`/`SolChallenge-SET2` (keep SET2 as clean hold-out). intrinsic S0 (same caveat as Wiki-pS0). Resolver: `scratchpad/solchallenge_resolve.py`.

**PROTAC-patent files moved** (2026-06-25) to `data/public_solubility/protac_patent/` (Compounds + ADMET_Overview + Patent_information). Harmonizer `PROTAC-PatentDB` source path updated accordingly.

**Manual-download remainder** (not auto-fetchable):
- **Wiki-pS0** full DB (3,065 cmpds, book-only); **PROTAC-DB 3.0** (cadd.zju.edu.cn/protacdb, structures only, no solubility, SPA).

## OpenADMET / Polaris ADMET challenge — takeaways (2026-06-25 deep research, run wf_d9b09bc4)

ASAP×Polaris×OpenADMET Antiviral (2025) + OpenADMET-ExpansionRx (2026, 370+ teams). Endpoints: KSOL, LogD, HLM, MLM, MDR1-MDCKII, potency. Winner: **Inductive Bio** (Beacon; data-centric, not novel architecture).

- **#1 lever = external/task-specific ADMET data**, far above architecture. 8/10 top teams added ADMET data; 4/5 top used proprietary. Best pretrained DL model *without* extra data had 23% higher error than winner. Data eng/augmentation > HPO ("HPO took a back seat").
- **Architecture secondary, no single winner:** XGBoost (55 descriptors) best on 4/5 ADME endpoints (SystemsCBLab); GNNs dominated the ExpansionRx top (Chemprop, multitask); Simulations Plus 3rd with descriptor-first **TabPFN/CatBoost** (TabPFN −44% MAE vs CatBoost, no HPO). → our XGBoost is well-justified; benchmark TabPFN.
- **Foundation models inconsistent** except tabular (TabPFN). Non-task-specific pretraining = mixed (MolMCL 5th, MolE 10th).
- **Validation was a differentiator:** temporal + difficulty-based holdouts, not tuning. Multitask learning helped.
- ⭐ **Per-endpoint difficulty:** LogD + protein binding easiest (R² .92–.98); clearance (HLM/MLM) hardest (R² .36–.54); **KSOL solubility = decent RMSE but POOR ranking — models act as binary soluble/insoluble classifiers, can't resolve within the soluble cluster.** → for our solubility model, **evaluate with Spearman/Kendall ranking, not just RMSE**; hold out SolChallenge-SET2.

## Solubility classifier autoresearch (2026-06-25, `autoresearch/predict_solubility/`)

Task: classify soluble (≥10 µM) vs insoluble on the 121 unique in-house thermo-solubility
compounds; max ROC-AUC. Modes: test_only (baseline CV, no public), external (public→in-house),
pooled (public + 4/5 in-house). 109 experiments, dataset-selection-first, then cut short by user.

**Verdict depends on the evaluation — interpolation vs extrapolation:**
- **Random 5-fold (interpolation):** in-house-only ≈ **0.893–0.925** ROC-AUC; public-augmented ≈ 0.906–0.927 → lift ≈ 0 (public data unnecessary within the series; random splits leak series self-similarity).
- **Temporal / prospective (extrapolation, SRB-ordered, predict newer):** public data **clearly helps**. Rolling expanding-window (73 newer cmpd, 13 pos, champion HistGB lr0.05/md6/balanced): internal-only ROC **0.745** / PR 0.38 → public+internal ROC **0.874** / PR **0.68** (+0.13 ROC, +0.30 PR). Single 30% split (4 pos) directionally agrees (0.55→0.73).
- Best public subset = `thermodynamic_experimental + kinetic_experimental` (115,848 cmpd); predicted (PROTAC-PatentDB) **hurts** (−0.04); more public data dilutes the random-CV signal.
- Tuned champion `min_samples_leaf=100` **degenerates** on the ~85–121-cmpd internal-only training (can't form a leaf → ROC ~0.5); use size-robust params for internal-only.
- At 0.5 decision threshold MCC≈0 under prevalence drift despite ROC 0.87 → **deploy with a tuned/lower threshold**; PR-AUC is the honest metric.
- **Deployable recommendation: public-augmented (pooled, thermo+kinetic, HistGB) for predicting NEW chemistry; in-house-only suffices only for within-series interpolation.**
- Notebook cells `sol_eval_*` (random5 + temporal, internal vs public+internal). Scripts: `temporal_split_eval.py`, `rolling_temporal_eval.py`. Campaign: `logs/summary.md`, `logs/dataset_selection.md`. Not reached: cutoff/feature/ensemble sweep, Chemprop (not installed).

**Regression confirms the same story (2026-06-26, RF n_est200/max_depth20/max_feat0.3/msl2/mss4; target = log10 solubility µM; 4 ID-set scenarios, in-house n=120, public thermo+kinetic_exp n=109,287, bounded 0<sol≤1e6):**
- **Random 5-fold (interpolation):** internal-only R²**0.710** / RMSE**0.643** / Spearman**0.740**; public+internal R²0.638 / RMSE0.718 / Spearman0.752 → public **does not help, slightly hurts** R²/RMSE (series dilution), ranking a wash. In-house alone interpolates fine.
- **Temporal (extrapolation, newest 30%, n=36):** internal-only R²**−2.598** / RMSE0.795 / Spearman0.326 → public+internal R²**−0.750** / RMSE**0.555** / Spearman**0.401**. Public **clearly helps** (RMSE −0.24 log, Spearman +0.07, R² +1.85) — same direction/magnitude as the classifier lift.
- ⚠ Temporal R² stays **negative even with public** (−0.75): can't beat the mean on variance-explained for genuinely new chemistry, but **ranks** (Spearman 0.40) at RMSE ~0.55 log ≈ interlab noise floor (~0.6) → useful for triage/ranking, not precise log-S. **Trust Spearman, not R²/RMSE** (matches OpenADMET KSOL takeaway). n=36 → directional.
- Script: `scratchpad/reg_eval.py` (lean float32, positional folds; no InChIKey leakage mask, fine for bRo5-vs-small-molecule). Uses the `ML_reg.K_fold_by_defined_IDs` ID-set idiom (run lean to avoid OOM on the 109k block).

## Key findings

- **Thermo vs kinetic is the mergeability rule** (Llompart 2024, s41597-024-03105-6): three thermo measures (water, apparent@pH, intrinsic S0) vs kinetic (DMSO→PBS precipitation). Don't mix assay types. AqSolDB & OChem are *undefined mixtures* needing curation.
- **bRo5 transfer is hard:** small-molecule models predict bRo5 solubility at only R²≈0.42, RMSE≈1.06 log. Public experimental bRo5 solubility is scarce (~31 molecules ≥800 Da total) → in-house fine-tuning is the only viable route.
- **Noise floor:** interlab solubility reproducibility ~0.6 log S — bounds achievable RMSE.
- **Training-size estimate:** ~15k–45k unique small molecules after dedup (depends on curation strictness); only ~31 public large molecules. Exact unique count needs InChIKey dedup (not yet run).

## Harmonizer — `python/harmonize_sol.py` (2026-06-25)

`harmonize_solubility(data_dir='data', include=, exclude=, collapse_per_type=, add_inchikey=, out_csv=)`
→ tidy long table `[smiles, origin, type, solubility(µM)]`. Converts every source to µM to match the
in-house target. Uses fresh ChEMBL API pull (not the stale SolCuration ChEMBL 26) + SolCuration `cure/`
for AQUA/PHYS/ESOL/OChem/AqSolDB/KINECT + PharmaBench + Biogen-Fang + PROTAC-PatentDB (ADMETlab predicted).
Conversions: logS→`10**logS*1e6`; log10(nM)→`10**v/1e3`; nM→`v/1e3`; µg/mL→`v*1e3/MW`; log10(µg/mL)→`10**v*1e3/MW` (MW via RDKit).

**Output (2026-06-25):** 237,702 labelled rows, 10 origins. Types: kinetic_exp 93,851 · thermo_predicted 63,136 ·
mixed 57,936 · **thermo_experimental 22,779**. `collapse_per_type=True` → 214,107 unique (InChIKey,origin,type).

**Decisions:** ProtacDB2.0 **dropped** (no solubility column, only predicted clearance/perm/CYP).
Predicted rows (PROTAC-PatentDB) kept in the same table, `type='thermodynamic_predicted'` — filter via `type`.
**Open caveat:** ~413 rows > 1e7 µM (>10 M, physically impossible source values) — add an outlier bound before training.

## Conventions / decisions

- Censored solubility (`< X`, `> X`) → float via `.str.extract(r'(\d+\.?\d*)').astype(float)` (in `Main.ipynb`).
  Harmonizer keeps censored values at their reported bound (same convention).
- Datasets organized one-folder-per-source under `data/public_solubility/`.
- Conda env for this work: `ML` (`~/miniconda3/envs/ML/bin/python`, pandas 3.0.3, rdkit 2025.09.3).
- **Property-prediction eval idiom (2026-06-25):** for any property model, evaluate with explicit train/test
  ID sets via `ML_Class.K_fold_by_defined_IDs_Classification(ML_data, ID='compound', ID_sets=[[train, test], ...],
  model=champion, col_to_rm=['compound','label','smiles'], v=True, ctf=0.5)` (regression: `ML_reg.K_fold_by_defined_IDs`).
  Build one `ML_data = concat([public, internal])` with H236 features (`rdkit_tools.compute_H236_features`), binarize
  `label` locally per cell, then express each scenario purely as `ID_sets` — keeps train/test membership explicit and
  auditable (vs. random shuffling). Patterns: **random 5-fold** = `KFold` over in-house IDs, public IDs pinned into
  every fold's train; **temporal** = sort in-house by SRB digits (`sort_values('compound', key=...)`, bigger=newer),
  oldest 70%→train / newest 30%→test, public pinned into train. Same held-out test across with/without-public arms so
  the public-data lift is directly measurable. Notebook cells `sol_eval_1a/1b/2a/2b` are the reference implementation.
  Caveat: no InChIKey leakage mask between public and internal (fine for bRo5 in-house vs small-molecule public).

## Prediction webapp — LiveDesign-style drag-drop scorer (2026-08-24, `webapp/`, v1 built)

Local-only FastAPI webapp in `ADME_ML/webapp/` (mirrors `../CDD_Vault_API/webapp` skeleton). Drag-drop an
SDF or CSV of compounds + SMILES; it scores every compound with the 8 champion RF models in the
MLTrail vault (`/data2/MLTrail_vault`) and shows a LiveDesign-style grid. (Started on **H236**; since
2026-08-26 the app prefers **H237 + `conf_recal`** per endpoint — see the H237 note below.)

**Files:** `webapp/app.py` (FastAPI backend), `webapp/static/{index.html,app.js}` (drop zone + grid),
`webapp/requirements.txt`. **Run:** `conda run -n ML python webapp/app.py` -> http://127.0.0.1:8050.
The `ML` env has mltrail/rdkit/sklearn/pandas; **fastapi+uvicorn are installed** (verified 2026-08-31:
fastapi 0.141.1, uvicorn 0.52.4). Core predict path verified on public SMILES
(2026-08-24): all 8 champions load, H236 = 4269 features, per-tree std -> confidence, inverse transforms sane.

- **Model backend:** MLTrail. Champions = registry entries with `experiment_name` starting `adme_`,
  `features_type='H236'`, `framework='sklearn'`, `model_type='single_task_regression'`.
  `registry.predict(mid, df, smiles_column='smiles', compound_id='compound')` returns modelling-space
  predictions; SDF/CSV both handled by MLTrail's `read_dataset` (H236 featurizer is RDKit-only, offline).
- **Efficiency:** featurize H236 **once**, run all 8 models on the shared matrix (avoids 8× re-featurize).
- **Predictions are in modelling space** → webapp inverse-transforms with `_TF` (ADME_build_ML.py) to raw units.
- **Grid columns:** structure (RDKit SVG, server-side) · compound_id · score (user-defined, wired later) ·
  **MPO** (client-side weighted formula, see below) · one column per endpoint. **Each endpoint cell is
  diagonally split:** bottom triangle = predicted raw value colored by cutoff (favorable/unfavorable); top
  triangle = RF confidence, diverging gradient centered at 0.5 (`SERAC_C.azure #0EA5CE` for >0.5,
  `SERAC_C.ember #E65D32` for ≤0.5).
- **Sortable columns + MPO formula (2026-08-26, app.js v2, `?v=2026-08-26`).** All work **client-side** (rows kept
  in `ROWS`; no re-scoring, no data leaves the browser). Click any header to sort (numeric high-first, blanks last;
  toggle direction). The **MPO** column reads an editable formula field that recomputes live per keystroke and
  re-sorts if MPO is the active column. Formula scope: a bare endpoint name (e.g. `logd`) = raw predicted value;
  `d('logd'[, slope])` = **desirability** in [0,1] = a sigmoid at the triage cutoff in the model transform space
  toward the favorable side (default slope 2, d=0.5 at the cutoff); `c('logd')` = confidence; helpers
  `sigmoid('logd'[, center, slope])` = desirability, center defaults to that endpoint cutoff (2nd arg overrides it in raw
  units), favorable inequality sets the direction so every term is 1=good/0=bad (== `d`); `sigmoid(x,center,slope)` =
  manual numeric form; `mean(...)` `clamp min max exp log abs pow`. Default formula shows cutoffs explicitly
  (`mean(sigmoid('solubility',10), sigmoid('logd',3), ...)`). Eval = `new Function` + `with(scope)`,
  blocked tokens (`=>`, `function`, backtick, `window/document/fetch/this`) — safe enough for a localhost single
  user. Default formula = equal-weight `mean(d(ep)...)` over all endpoints. `/api/models` now also returns each
  endpoint `transform` (needed to build `d()`). Logic tested in `scratchpad/test_mpo.js` (14 checks: cutoff→0.5 in
  each transform space, favorable direction, `sigmoid(logd,3)` literal, weights, invalid-row→null, token guard, sort).
- **Hover preview + per-row CSV selection (2026-08-27, `?v=2026-08-27b`).** Hovering a structure cell shows a
  floating high-resolution preview. It is a FRESH RDKit render (`svg_hi`, 400×300, absolute `bondLineWidth=1.2`,
  `scaleBondWidth=False`) carried per row — NOT the 150×100 thumbnail scaled up (that magnified strokes ~4.8px;
  the fresh render is ~1.1px, thin + clean). `_svg` gained a `bond_line_width` arg.
  Each row has a checkbox (+ a header select-all, with indeterminate state) that flags it for download; `r.selected`
  lives in `ROWS` and survives sort/re-render. **Download is now client-side**: `toCSV(selected rows)` builds the CSV
  in-browser (columns compound, smiles, mpo, score, then `<ep>_pred`/`<ep>_confidence`) and saves via a Blob — so it
  respects the checkboxes and adds MPO+Score. The server `/api/download` endpoint is now unused (left as-is).
- **Collapsible panels + row filters (2026-08-31, `?v=2026-08-31`).** The MPO block is now a `<details class="panel">`
  and is **collapsed by default** (its `✓ applied` / `✗ error` status moved into the `<summary>`, so a bad formula is
  visible while closed). A second panel, **Filters**, holds a LiveDesign-style term builder: one row per term =
  `property` · `operator` (`> >= < <= = ≠`) · `value`, with "⊕ Add a term" / "⊖ Remove term" and an all-vs-any
  (AND/OR) selector. Filterable properties = every endpoint (raw value), every `<ep>_conf` (RF confidence),
  plus `MPO` and the manual `Score`. Everything is client-side: `activeTerms()` drops incomplete terms,
  `passRow()` tests a row, and `renderRows()` now renders `VISIBLE` (= ROWS that pass) while keeping the ROWS index
  in each cell's `data-i`, so sort, the Score boxes and the hover preview stay correct. A missing/unparsed value
  fails a term. Selection follows the filter: select-all and the CSV download act on the VISIBLE rows only.
  Filtering never re-scores — it only hides. Logic tested DOM-free by slicing the filter section out of `app.js`
  (`scratchpad/test_filters.js`, 15 checks on synthetic rows: AND/OR, `_conf` vs value, all 6 operators,
  incomplete terms inert, null-value rows excluded, mpo/score fields, negative thresholds, field list).
  Static files are read per request, so a running server picks the change up without a restart.
- **Column show/hide, an extra model column, and a color menu (2026-08-31, `?v=2026-08-31b`).** Three additions:
  (1) **Columns panel** — a checkbox per column (Structure / Compound / Score / MPO / every model column) with
  "show all" and "hide all endpoints". `HIDDEN` is a key set; `renderHeader()` (which replaced the old in-place
  arrow patcher `refreshHeader`) and `renderRows()` skip a hidden key. Hiding is display-only: the column is still
  scored, still filterable, and **still written to the CSV** (`toCSV` iterates `MODELS.columns`, never `HIDDEN`).
  (2) **Extra (non-ADME) model column** — new config list `webapp.extra_models`, loaded by `_load_extras()`.
  First entry = **MLTrail id 19 `Px_activity_1_12_rf_H237`** (experiment_measure `proteomics_activity`,
  `single_task_classification`, H237, roc_auc 0.645 / pr_auc 0.761, n_train 4859, classes 3271/1588, positive =
  `1 <= ndown <= 12`, i.e. the single/low-activity class). The column shows **P(positive)** with `favorable` at a
  config `threshold` (0.5), and its **confidence = the decision margin |2p−1|** — a per-tree std is useless for a
  binary forest (trees vote 0/1, so std ≈ sqrt(p(1−p)) adds nothing to p). It reuses the H237 matrix already
  featurized for the ADME champions, so it costs one extra `predict_proba`. It is **excluded from the MPO**:
  the MPO scope is built from `MODELS.endpoints`, while the grid/filters use `MODELS.columns` = endpoints + extras
  (`_byKey` vs `_byCol`). It is filterable (`px_activity`, `px_activity_conf`) and exported to the CSV.
  (3) **Colors panel** — four pickers (favorable value, unfavorable value, confidence above/below the split) over a
  live `PAL` copy, with a reset to the SERAC config defaults (olive/azure/ember; the MPO column follows the
  favorable color, and the legend swatches track the pickers). The config hex is upper-case, so it is lower-cased
  at load — `<input type=color>` rejects `#0EA5CE`. The choice lasts for the page load only.
- **Value color is a diverging FADE, not a switch (2026-08-31, `?v=2026-08-31c`).** The lower-left triangle used a
  boolean `favorable` flag, so 9.9 and 10.1 µM looked opposite. New `gradPos(col, v)` puts the value on a 0–1
  favorable axis = sigmoid of the distance to the triage cutoff **in modelling space** (log units for a log
  endpoint), with the favorable inequality setting the direction — the same desirability the MPO uses. `predColor(t)`
  then fades: palest at the cutoff (alpha 0.10) and saturating to alpha 0.90 far from it, olive above / red below.
  Steepness = the column's `color_slope` × a `value fade` slider in the Colors panel (0.25–4, default 1).
  `color_slope` is config: `webapp.color_slope: 2.0` for the endpoints (one log unit past the cutoff ≈ 88% of the
  color) and **8.0 for the classification column**, whose probability moves at most 0.5 from its threshold. The
  legend's two hard swatches became one gradient bar. Tests: `scratchpad/test_colors.js` (19 checks: 0.5 exactly at
  the cutoff, palest fill there, monotone with no jump, direction flip for lower-is-better endpoints, alpha
  saturation, the sharpness knob, the steeper classification slope, grey for null/uncomputable values).
  Tests: `scratchpad/test_filters.js` now 20 checks (adds the extra column in the filter fields, MPO-scope
  exclusion, and CSV-keeps-hidden-columns), plus a live end-to-end run on **public SMILES only** (ethanol/benzene/
  aspirin/caffeine + a bad SMILES) against a throwaway instance on port 8051: 9 prediction columns, unparsed row
  null. **CAUTION: a running server must be restarted to pick up `app.py`** — static files reload on their own.
- **Confidence:** per-tree std across `rf.estimators_` → `ML_Reg.uq_std_to_confidence`. **sigma (v1) =
  per-endpoint training-label std**, taken from the champion's archived training set
  (`registry.load_training_set(mid)['label'].std()`, modelling space — consistent with the std units).
- **CUTOFFS (raw units) + signs** (favorable when): solubility 10 (≥), logd 3 (<), caco2 10 (≥), mdck 10 (≥),
  ppb 1 (<, % unbound), hlm/mlm/rlm 12 (<, µL/min/mg — WEAK: measurement-floor convention, no verified triage cutoff).
- **Privacy:** binds `127.0.0.1` ONLY. Predictions/SMILES/ids render in the LOCAL browser (same as the CDD
  app's `/api/summary`); nothing crosses to any cloud. Claude must never Read/echo the prediction outputs.
- **Confidence calibration — 4-way comparison implemented (2026-08-25).** `ML_Reg.calibrate_confidence_params(cv_pred_df)`
  learns per-endpoint params from the **augmented_cv** arm (has tree-std + true residual): `rmse_cv`, `label_std`,
  a nonneg linear fit `|resid| ~ a + b*std` (recalibrates the under-dispersed RF tree-std into error units), and
  the sorted split-conformal nonconformity scores `|resid|/std`. `ML_Reg.apply_confidences(pred_df, calib)` then
  adds 4 comparison columns to every arm's pred_df: **conf_labelstd** (v1, `exp(-std/label_std)`), **conf_rmse**
  (`exp(-std/rmse_cv)`), **conf_recal** (`exp(-clip(a+b*std,0)/rmse_cv)`), **conf_conformal**
  (`frac(nonconf <= rmse_cv/std)` = split-conformal P(|err|<=RMSE_cv)). `OUTPUT.assess_predictions` computes the
  calibration once (from augmented_cv) and applies it to all 6 arms; params stored under
  `metrics_results[k]['_calibration']` for the webapp. `OUTPUT.predict_and_record` no longer writes the old inline
  `confidence`. Tests: `tests/test_confidence.py`. Pick a winner later, then wire that one into the webapp
  (replacing the v1 training-label-std path). NOTE: cached pickles from the earlier run predate these columns —
  delete `output/results/20260825_metrics/*.pkl` to recompute with the 4 conf_* columns.
- **Leakage fix — leave-one-fold-out calibration (2026-08-25).** The v1 above calibrated AND scored the same
  `augmented_cv` residuals (in-sample) — biases the variant comparison toward the flexible calibrations. Fixed:
  `K_fold_by_defined_IDs` now returns a **`fold`** column (1-indexed test fold; single split -> all 1).
  `ML_Reg.apply_confidences_lofo(pred_df)` does **cross-conformal / CV+**: each fold scored by a calibration fit
  on the OTHER folds (no extra model fits; needs >=2 folds, else None). `OUTPUT.assess_predictions`: **CV arms**
  (internal_cv, augmented_cv) use LOFO; **single-block arms** (ext_->_internal, both temporals, ext_->_temp)
  calibrate on `augmented_cv` EXCLUDING that arm's test compounds (fully honest), falling back to the pooled
  deploy calibration when <30 rows remain (notably `ext_->_internal`, whose test = ALL internal, so nothing is
  left — augmented_cv OOF is internal-only because public is train-only in fold_ids_aug). Pooled augmented_cv
  stays as `_calibration` for the webapp (no leakage at deploy: new compounds are unseen). conformal kept as a
  free 4th column under the same scheme (user deprioritized it). Tests cover LOFO order/bounds/monotonicity + the
  <2-fold None path.
- **InChIKey-grouped CV folds — anti-leakage (2026-08-26, `DATA._grouped_folds`, config `FOLD_GROUP_BY_INCHIKEY: true`).**
  The confidence-vs-residual plot looked "too clean" (all 4 variants Spearman ≈ −0.71). **That equality is a math
  identity, not leakage:** every conf variant is a strictly monotone transform of one number (`uq_std`), and Spearman
  is invariant under monotone transforms, so all four = `−Spearman(uq_std, |resid|)`; calibration only rescales the
  x-axis. Code audit of `ML_Reg.K_fold_by_defined_IDs` confirms `pred_y`/`uq_std`/`real_y` are genuine OOF (train/test
  ID-disjoint; public added to TRAIN only; public InChIKey-twins of internal already dropped in
  `get_internal_public_sets`). The one real exposure: `_endpoint_ML` dedups by SMILES only, so internal InChIKey twins
  (same molecule, different SMILES) could split across random KFold folds and inflate the signal. Fix:
  `select_best_combo_and_update` now builds the 5 folds **grouped by InChIKey** (unique groups KFold-split with
  seed 42, each compound inherits its group's fold; missing `_ik` -> singleton) so twins never straddle a split.
  Deterministic; a no-op when there are no twins. Toggle off with `FOLD_GROUP_BY_INCHIKEY: false`. Test:
  `tests/test_build_ml_data.py::test_grouped_folds_no_inchikey_twins_across_folds`. **NOTE:** this changes CV +
  conf_recal calibration numbers, so cached metrics pickles must be deleted to recompute, and models must be
  **re-deployed** for the new calibration to reach MLTrail/the webapp.

## NVS negative-transfer subset search (2026-08-26, `python/nvs_subset_search.py`, mdck pilot — results pending)

**Motivation.** The grouped-fold `augmented_cv` R² plot (all 8 endpoints, transfer/internal-CV/augmented-CV) shows
augmentation HELPS logd/ppb/rlm/solubility but HURTS the NVS-only endpoints (mdck/hlm/mlm/caco2): augmented < internal.
Consistent with the 2026-07 cleaning sweep (drop predicted NVS/ADM for mdck/mlm/caco2) — NVS = Novartis-NIBR
**predicted** labels with a **systematic upward bias** (mdck: wrong assay variant, +1.6–1.9). New question: is there a
predictive SUBSET of NVS that beats internal-only? `NVSSubsetSearch(data, output, params, endpoint='mdck')` runs in the
user's kernel on a built DATA/OUTPUT and tests four levers vs the internal-only + all-NVS baselines:
- **S1 distance** (`distance_curve`): augment with NVS within a swept Tanimoto distance of the internal TRAIN fold
  (leakage-free — distance to train rows only, per fold; quantile grid). Expect an inverted-U if a near subset helps.
- **S2/S4 scaffold** (`scaffold_greedy`): cluster NVS by Bemis-Murcko GENERIC scaffold (top-K frequent + 'other'),
  forward/backward greedy group selection maximizing augmented CV R².
- **S5 bias-correction** (`biascorrect_curve`): per train fold, affine-calibrate NVS labels toward internal on
  near-neighbour pairs (max-sim ≥ sim0; fit a+b·nvs on nearest internal-train label), then augment.
- **S3 weighting** (`weighted_r2`): within-NVS scaffold-grouped CV → per-compound tree-variance std → RF
  `sample_weight = exp(-std/scale)` on NVS rows. (Targets variance, not the systematic bias — expected weakest.)
**Honesty:** `nested_distance` selects the knob on an inner CV and scores on a held-out outer fold; the naive
selection-maximized R² is reported alongside so the optimism gap is visible. All internal folds InChIKey-grouped.
R² = squared Pearson (matches the plot). Mechanics unit-tested on synthetic public SMILES
(`tests/test_nvs_subset_search.py`, 6 checks — no real data).

**mdck pilot RAN and finished (2026-08-28 02:40) → `output/results/20260827_NVS_cellab/`** (levers
`baseline,s1,s5`; taus 0.5/0.6/0.65/0.7/0.768/1.0; `s5_methods shift,affine`; seed 42; 107 internal,
273,236 NVS). Artifacts: `summary.csv` (20 arms), `metrics_dict.pkl`, `preddfs/<arm>.parquet`, `folds.pkl`,
`nvs_fold_distance.parquet`, `train_membership.pkl`, `arms.json`, `README.txt`. Verdict is written up in the
deploy section above: **S1 τ=0.60 wins** (R²det 0.528 vs internal-only 0.474), S5 `shift`/`affine`
bias-correction both HURT. S2/S3/nested were NOT part of this run.
**CAUTION — `summary.csv` bookkeeping on `--resume`:** an arm whose `preddfs/<arm>.parquet` is reused gets an
empty `record_list`, so its `n_train` falls back to 107 and `n_nvs_median` to 0 (see `S1_tau0.700/0.768/1.000`).
The metrics in those rows are still correct (they come from the cached OOF pred_df); only the two count columns
are wrong. Read the true counts from `train_membership.pkl` / `nvs_fold_distance.parquet`.

## Model-family benchmark at NVS scale — LightGBM is the fast option, ElasticNet is not (2026-08-31)

Question: which model family makes a full-NVS subset search affordable (the champion RF needs ~7 min per full
fit, so a tau sweep is expensive)? Two scripts:
- **`python/bench_rf_vs_en.py`** — pure TIMING probe on a **synthetic** sparse-binary matrix of the same shape
  (no chemistry loaded; fit time depends on shape, not values). Times RF / ElasticNet / SGD-elasticnet at
  growing row counts and extrapolates to 273,241 rows.
- **`python/bench_models_transfer.py`** — the REAL measurement, transfer arm: train on the ENTIRE NVS pool,
  predict internal (`--endpoint mdck`). Reports fit seconds + R² (Pearson²) + R²det per family.

**Result (mdck, 273,236 NVS train → 107 internal test; `output/results/bench_models_transfer_mdck.csv`):**
| model | fit_time_s | R²_pears | R²det |
|-------|-----------:|---------:|------:|
| RF champion (200 trees) | 440.5 | 0.407 | −3.569 |
| RF small (50 trees) | 109.9 | 0.412 | −3.719 |
| ElasticNet (scaled) | 1397.1 | 0.283 | −1.456 |
| LightGBM (400×63 leaves) | **33.1** | 0.350 | −3.327 |

Two conclusions:
1. **Pure NVS→internal transfer is bias, not rank** — every family holds R²_pears ≈ 0.28–0.41 while R²det is
   ≈ −1.5 to −3.7. This is the same failure mode the subset search targets, now measured without any internal
   training rows at all. It confirms the 2026-07 source audit (NVS mdck is the wrong assay variant, shifted +1.6–1.9).
2. **For search throughput use LightGBM** — 33 s, ~13× faster than the champion RF, with the same ranking
   quality. **ElasticNet is refuted as the "cheap" option**: on the real dense 273k×4469 matrix it took 1397 s
   (~3× SLOWER than the RF) and ranked worst. The synthetic timing extrapolation in `bench_rf_vs_en.py` does not
   survive contact with the real matrix — trust `bench_models_transfer.py`.
New dependency: `lightgbm==4.7.0` in `requirements.txt` (installed in `ML`; offline, no telemetry).

## Open / next

- **mdck τ=0.60 is not banked yet** — run `python python/run_nvs_cellab.py --levers nested
  --taus 0.5,0.55,0.6,0.65,0.7` for an honest (nested-CV) number + a fold-spread/bootstrap error bar.
  Adopt "internal + nearest-shell NVS (dist<~0.6, ~100 cmpd, RAW)" only if honest R²det ≳ 0.50.
- Run the S2 (scaffold) and S3 (weighting) levers for mdck; then repeat the whole search on the other
  NVS-hurt endpoints (hlm, mlm, caco2).
- Consider swapping the subset-search fitter to **LightGBM** for throughput (13× faster, same ranking).
- **Re-deploy** the 8 RF champions after the InChIKey-grouped folds change — CV metrics and `conf_recal`
  both move; delete the cached metrics pickles first, then restart the webapp so it reads the new bundles.
- Write InChIKey-dedup loader to harmonize core sets to one logS table + report true unique count.
- Convert PharmaBench log10 nM → logS (mol/L) for merge.
- Decide intrinsic-S0 vs apparent-pH handling (pKa conversion vs model intrinsic).
- Manually fetch Wiki-pS0 SI (bRo5 anchor).


## ★ LEAN CONFIG — three consumers only (2026-09-08)

**DECISION (user):** `python/run_RF_SingleTask_systematic.py` will never run again. `config/config.yaml` now
serves exactly THREE consumers — `python/ADME_build_ML.py`, `vignettes/Multitask_adme_preds.ipynb`, and
`webapp/app.py`. Every key is read by at least one of them, verified by grep.

**Top-level keys: all 13 KEPT** (nothing was removable). The map is now in the config header:
- `ADME_build_ML.py` — ADME_ENDPOINTS, ENDPOINT_PUBLIC_FILES, BEST_PUBLIC, RF_SINGLETASK,
  BEST_CHEMPROP_GROUPINGS, CHEMPROP_TRANSFER, MF_features_all_path, METRICS_PKL_RF_DIR, METRICS_PKL_CP_DIR,
  FOLD_GROUP_BY_INCHIKEY, DEPLOY
- the notebook — ADME_ENDPOINTS, CHEMPROP_TRANSFER, METRICS_PKL_RF_DIR, METRICS_PKL_CP_DIR, SERAC_C, webapp
- `webapp/app.py` — ADME_ENDPOINTS, SERAC_C, webapp (exactly three; nothing else)

**`RF_SINGLETASK` trimmed 9 keys -> 4:** kept `seed`, `n_jobs`, `cv_folds`, `champion`. Removed
`output_dir`, `features_type`, `register_mltrail`, `archive_public_in_trainset`, `augmented_sources` — all
read only by the retired runner. `cv_folds` + `seed` were made LIVE at the same time:
`select_best_combo_and_update` used to hardcode `_grouped_folds(n_splits=5, seed=42)` and now reads
`RF_SINGLETASK['cv_folds']` / `['seed']` (same values, so no result changes).

**★ THE PUBLIC-SOURCE POLICY MOVED, AND THAT FIXED A BUG.** `RF_SINGLETASK.augmented_sources` held the vetted
per-endpoint policy but the LIVE path never read it — only the retired runner did. Meanwhile
`ENDPOINT_PUBLIC_FILES`, which is what actually builds `df_all`, CONTRADICTED it: it pulled in
`public_admetlab_mdck.parquet` and `public_admetlab_ppb.parquet` (63,136 rows each, origin
`ADMETlab-PROTAC`) that the policy says to drop.
- RF was PROTECTED: `select_best_combo_and_update` filters to `BEST_PUBLIC[k]` origins (mdck ->
  `Novartis-NIBR`, ppb -> `TDC:PPBR_AZ`), so ADMETlab never entered an RF arm. RF numbers are unaffected.
- CHEMPROP WAS NOT: `build_ML_data_CP` takes every public row (`wide.source != 'internal'`) with NO origin
  filter, so the notebook path pretrained mdck and ppb on those 63k ADMETlab rows — the ablations say
  dropping them lifts mdck 0.163 -> 0.321 and ppb 0.149 -> 0.316. The archived runner DID filter, so the
  notebook was also not comparable to the recorded mdck_perm 0.467 / ppb_fu 0.022.
FIX: the two files were removed from `ENDPOINT_PUBLIC_FILES`, which is the only key the live path reads for
public sources, and the ablation numbers moved into its comment. caco2 KEEPS ADMETlab — it is the one endpoint
where that source helps (`BEST_PUBLIC` lists it). One edit removed the duplication AND enforced the policy.
CAUTION: mdck and ppb chemprop results MUST be recomputed; their `df_all` public pool is now smaller.

**Notebook repair:** cell 38 (the superseded temporal-fraction chemprop cell) read
`params.TEMPORAL_FRACTIONS`, a key dropped in the 2026-09-03 trim, so it would have raised. It now reads
`CHEMPROP_TRANSFER['hp']` / `['epochs_finetune']` / `['chemprop_bin']` — values VERIFIED identical to the
retired ones (hp dict equal, 30 == 30, same binary path), so nothing changes behaviourally.

**VERIFIED end to end:** every `params.<KEY>` in `ADME_build_ML.py` and in every notebook cell resolves;
`OUTPUT` builds the champion RF; `--help` works; the webapp was STARTED on a scratch port and `GET /`
returned **200, 16,709 bytes**, having loaded its 8 RF champions plus the extra Px model. Suite: 37/37 pass.
`tests/test_rf_systematic.py` and `tests/test_chemprop_systematic.py` test the retired scripts and will fail
once those are deleted — delete the tests with them.

**BEST_CHEMPROP_GROUPINGS TRIMMED + `endpoint_grouping` DELETED (2026-09-08).** Audit of which fields the
live code reads:
- `CHEMPROP_TRANSFER.groupings` / `.clusters` are the CATALOGUE (a grouping name -> its task list, or ->
  target + cluster parquet). `DATA.build_ML_data_CP` resolves every task list from here.
- `BEST_CHEMPROP_GROUPINGS` is the VERDICT (which catalogue entry won each endpoint). The code reads exactly
  ONE field from it: `['grouping']` (ADME_build_ML.py:273).
REMOVED from each verdict: `kind`, `tasks`, `target`, `file` — all UNREAD and all duplicates of the catalogue,
so they could drift into a lie. Verified the catalogue resolves to the identical task lists the deleted
`tasks:` fields had claimed. KEPT: `grouping` (functional), `r2det` (the measured honest score) and
`beats_rf` (the deploy gate — NOTHING honours it yet; a deploy step must, because chemprop wins only 5/8).
`kind` became unnecessary when `build_ML_data_CP` gained its cluster branch: a grouping is a cluster exactly
when its name is in `CHEMPROP_TRANSFER.clusters`.
**`CHEMPROP_TRANSFER.endpoint_grouping` DELETED — it was dead AND WRONG.** Read by nothing (zero references
in code, notebook or webapp), and it CONTRADICTED the verdicts: it mapped caco2/logd/mdck/ppb all to `all8`,
the pre-sweep default, while the verdicts say permeability / sol_lipo / mdck_perm / ppb_fu. Dead-and-wrong is
the worst combination, because a reader takes it for the live mapping.
New guard test `test_real_config_verdicts_resolve_to_a_catalogue_entry` reads the LIVE config and asserts the
invariant that replaced the duplication: every verdict names a real catalogue entry, all 8 endpoints have a
verdict, each verdict holds exactly {grouping, r2det, beats_rf}, and `endpoint_grouping` is gone.
Re-verified: webapp `GET /` -> 200 (16,709 bytes, 8 champions + the Px extra), every `params.<KEY>` in
`ADME_build_ML.py` resolves. Suite: 38/38 pass.

**BEST_CHEMPROP_GROUPINGS IS NOW A BARE MAP (2026-09-08).** `r2det` and `beats_rf` were removed: a measured
score in a config goes stale in silence, and both are already in the champion table above. The block is now
`endpoint -> grouping name` (8 scalar lines), and `DATA.build_ML_data_CP` reads
`params.BEST_CHEMPROP_GROUPINGS[k]` directly instead of `[k]['grouping']`.
CAUTION for a future deploy step: `beats_rf` was the only machine-readable gate saying chemprop wins just 5/8
(solubility, mdck and ppb still go to RF). A deploy step must now compare the LIVE numbers in
`METRICS_PKL_RF_DIR` vs `METRICS_PKL_CP_DIR` — which is the better design anyway, because those cannot go
stale — and must never read this mapping as "ship chemprop". The caution is written into the config header.
The guard test paid for itself immediately: a truncated search pattern mangled the ppb line into
`ppb: ppb_fud wins (0.537) ...`, and `test_real_config_verdicts_resolve_to_a_catalogue_entry` failed on it at
once. Repaired; the test now also asserts every value is a plain string.
Re-verified: all 8 endpoints resolve to the same task lists as before, webapp `GET /` -> 200 (16,709 bytes),
suite 38/38 pass.

**README — how to run the models (2026-09-08).** New section `## Running the models —
python/ADME_build_ML.py` documents the single entry point: the two assess commands, the arm table
(RF 6 arms vs chemprop 3, and which chemprop arm mirrors which RF arm), the flag table, the deploy
command, and the notebook equivalent. Every flag was checked against `--help`; every method in the
notebook snippet was checked to exist; the output directories are named by CONFIG KEY
(`METRICS_PKL_RF_DIR` / `METRICS_PKL_CP_DIR`), never hardcoded, because those paths get re-dated.
**RECORDED THERE AS AN ORDERING RULE:** run `--assess_RF_all_endpoints` BEFORE
`--assess_CP_all_endpoints`. Chemprop recovers its folds from `<METRICS_PKL_RF_DIR>/<k>.pkl`; if that
file is absent it silently falls back to an independent InChIKey-grouped split (printed as
`NOT FOUND -> INDEPENDENT`, and `cp_fold_source == 'independent'`), which is NOT comparable to RF fold
by fold. Also recorded: a fresh RF run draws NEW folds, so every chemprop number measured on the old
folds stops being comparable and both must be re-run.
NOTE on the current state: the config keys were re-pointed to `output/results/20260909_metrics_rf` and
`..._cp`, which do NOT exist yet, while the existing pickles sit at `20260825_metrics` (8 RF) and
`20260907_metrics_cp` (8 CP). So the next run recomputes BOTH from scratch on new folds — consistent
with the ENDPOINT_PUBLIC_FILES policy change (mdck/ppb lost their ADMETlab rows), which invalidated the
old mdck/ppb numbers anyway.
Also corrected in the README: the old instruction to run the vignette notebook from the `chemprop` env.
The module path runs in `ML` and shells out to `CHEMPROP_TRANSFER.chemprop_bin`.


## ★ CHEMPROP DEPLOY — built 2026-09-08

**`ML_Reg.chemprop_fit_transfer(df, chemprop_bin, df_pretrain, target, targets, ...)`** — fits the
DEPLOYABLE chemprop model: public pretrain (cached per grouping) then frozen-encoder finetune on EVERY row
of `df`, no folds and no held-out block, so the shipped model sees every internal label. Returns
`{model_dir, checkpoint, pretrain_checkpoint, n_train, tasks, descriptor_cols}`. `df_pretrain=None` ships a
from-scratch model. Both stages pass `--pytorch-seed`, so a shipped model is reproducible.

**`OUTPUT.deploy_endpoint_cp` / `OUTPUT.deploy_all_endpoints_cp`** — the twins of `deploy_endpoint` /
`deploy_all_endpoints`, plus CLI `--deploy_CP_all_endpoints` (honours `--endpoints`, `--leak`, `--dry_run`).
Registers `adme_<k>_cp` with `framework='chemprop'`, `features_type='smiles+DS'`, `target_columns=<tasks>`,
passing the model DIRECTORY — the convention already in the vault for `adme_mt_*` (ids 15, 16), where MLTrail
stores a directory rather than a joblib bundle. Idempotent: it overwrites the existing `adme_<k>_cp` version.

**A `deploy_meta.json` is written INSIDE the model dir**, because a directory artifact cannot carry a Python
bundle the way the RF joblib does. It holds everything a predictor needs: `tasks`, `target_index` (the scored
task's position — a multitask model returns one column per task), `descriptor_cols` (the DS_ list, which MUST
match at predict time because chemprop v2 stores only the scaler), `transform`, `unit`, `n_train`,
`freeze_encoder`, `seed`, `pretrain_checkpoint`, and `confidence: 'from the RF model of this endpoint'`.

**NO confidence calibration on the chemprop side** — a plain `regression` head returns no per-row std. This
is why RF must stay deployed for ALL 8 endpoints even where chemprop supplies the value: `conf_recal` comes
from RF tree variance. The user's own framing, and it is recorded in the meta file and the model comment.

`deploy_all_endpoints_cp` still calls `build_ML_data_CP`, so it prints a fold report it does not use; the
deploy fit ignores `cp_folds` entirely. `n_splits` / `seed` are passthroughs for that report only.

Tests: 2 added to `tests/test_assess_predictions_cp.py` (stub binary, `dry_run`): the deploy fit is exactly
2 trainings — one pretrain WITHOUT `--checkpoint`, one finetune WITH it and `--freeze-encoder` — no fold
splitting, `n_train == len(cp_int)`, `deploy_meta.json` self-describing, and a shared grouping pretrains once
across two endpoints. Suite: 40/40 pass.

## Internal set — 326 NAMES but only 325 unique STRUCTURES (2026-09-09)

Symptom: after `--assess_RF_all_endpoints`, the union of internal compounds over the 8
`internal_cv_preddf` frames is **325**, not the 326 rows of the CDD pull
(`data/20260707_all_adme.csv`).

Cause: **two internal compound names carry one identical SMILES string.**
`DATA._endpoint_ML` ends with `drop_duplicates('smiles', keep='first')`, so one of the pair
always goes away. The rule was written for an internal-vs-public clash, and it also fires
internal-vs-internal. 325 is therefore the correct row count for a structure-keyed model:
identical SMILES give identical H237 features, so keeping both would put the same molecule in
two CV folds.

**`build_MF_features` is NOT the cause.** The public-cache / internal-recompute split works:
`internal ids with features = 326/326`, `internal feature rows with any NaN = 0`, and the log
line reads `public 368812 cached | internal 326 recomputed`.

The twin pair disagrees on the measured value for solubility, logd, mlm and mdck, and it agrees
for hlm. `keep='first'` therefore picks one measurement at random. **DECIDED 2026-09-09: keep the
current behaviour.** One compound of 326 is not worth a change to the dedup rule. Do not report 326
as the internal count; 325 is correct for a structure-keyed model. A mean over duplicate SMILES
(`groupby('smiles').label.mean()`) stays available if the duplicate count ever grows.

Separate, smaller loss: mdck goes 109 labelled -> 108 finite -> 107 unique (one non-finite
label plus the twin).

## ★ WEBAPP CHAMPION SPLIT — value from the winner, confidence always from RF (2026-09-09)

**Deployed.** The 8 chemprop transfer models reached MLTrail as `adme_<ep>_cp`
(`framework='chemprop'`, `features_type='smiles+DS'`), ids **28–35**:

| id | endpoint | grouping | tasks | n_train |
|----|----------|----------|-------|---------|
| 28 | hlm | clearance | 3 | 325 |
| 29 | mlm | clearance | 3 | 325 |
| 30 | rlm | clearance | 3 | 39 |
| 31 | logd | sol_lipo | 2 | 318 |
| 32 | solubility | all8 | 8 | 121 |
| 33 | caco2 | permeability | 2 | 95 |
| 34 | mdck | mdck_perm | 6 | 108 |
| 35 | ppb | ppb_fu | 11 | 69 |

CAUTION on the pretrain cache: 4 of the 6 cached stage-1 checkpoints were built BEFORE the
63,136 ADMETlab mdck/ppb rows left `ENDPOINT_PUBLIC_FILES`. `all8`, `permeability`, `mdck_perm`
and `ppb_fu` were therefore retrained with the new `--force_pretrain` flag (27, 25, 17, 17 min);
`clearance` and `sol_lipo` never held an mdck/ppb task, so they reused the cache. **Rule: after any
change to `ENDPOINT_PUBLIC_FILES`, deploy with `--force_pretrain`.**

### The split, in `config/config.yaml` under `webapp.value_model`

The **VALUE** comes from whichever model wins the augmented arm. The **CONFIDENCE** always comes
from `adme_<ep>_h237`, because a chemprop `regression` head returns no per-row std. RF therefore
stays deployed for all 9 endpoints regardless of the map.

**★ CURRENT MAP (2026-09-24), from the 2026-09-23 retrain. Supersedes the 2026-09-09 map below.**
Augmented-arm r², read from `output/results/20260923_metrics_rf` vs `output/results/20260923_metrics_cp`.
Near-shell wins logd (0.824), mdck (0.542) and caco2 (0.765) but still has no deploy path, so each
falls to the best model that ships. Chemprop now takes 8 of 9; only ppb stays RF.

| endpoint | value model | chemprop r² | RF r² | note |
|---|---|---|---|---|
| solubility | chemprop (all8) | **0.707** | 0.704 | +0.003, inside the noise |
| logd | chemprop (sol_lipo) | **0.798** | 0.792 | +0.006, inside the noise |
| hlm | chemprop (clearance) | **0.635** | 0.493 | |
| mlm | chemprop (clearance) | **0.671** | 0.558 | |
| rlm | chemprop (clearance) | **0.537** | 0.303 | |
| mdck | chemprop (mdck_perm) | **0.456** | 0.357 | FLIPPED from rf |
| mdck_inh | chemprop (permeability_inh) | **0.693** | 0.669 | first measurement of this arm |
| caco2 | chemprop (permeability) | **0.669** | 0.539 | FLIPPED from rf |
| ppb | rf (all public) | 0.146 | **0.481** | RF wins outright |

**OPEN — `BEST_PUBLIC` now HURTS three endpoints.** RF's internal-only CV beats its own augmented CV
for caco2 (0.763 vs 0.539), mlm (0.682 vs 0.558) and logd (0.802 vs 0.792). caco2's internal-only RF
would beat the chemprop model we are about to ship. `DATA.select_best_combo_and_update` always trains
the deployed RF on internal + `BEST_PUBLIC`, and an empty list falls back to ALL origins, so there is
no "internal only" setting today. Re-scan `BEST_PUBLIC` for these three before the next deploy.

The earlier map, kept for provenance:

| endpoint | value model | r² | note |
|---|---|---|---|
| solubility | chemprop (all8) | 0.755 | vs RF 0.680 |
| logd | chemprop (sol_lipo) | 0.842 | vs RF 0.822 |
| hlm | chemprop (clearance) | 0.616 | vs RF 0.587 |
| mlm | chemprop (clearance) | 0.662 | RF internal 0.664 — a 0.002 margin, inside the noise |
| rlm | chemprop (clearance) | 0.527 | vs RF 0.109 |
| mdck | **rf** | — | near-shell `dist060_agree` 0.542 WINS but has no deploy path |
| caco2 | **rf** | — | near-shell `dist060_agree` 0.765 WINS but has no deploy path |
| ppb | rf (all public) | 0.548 | RF wins outright |

Selection ran on **r²** (squared Pearson) at the user's instruction, not on the project's usual
r²det. r² is affine-invariant, so a champion picked this way can carry a constant offset in raw
units. Re-derive on r²det before trusting the raw displayed value near a triage cutoff.

### How it works — `webapp/app.py`

- `_discover_champions()` unchanged: loads the RF bundle for every endpoint (value + confidence).
- **`_discover_cp_values()`** (new): for every endpoint the config sends to chemprop, finds
  `adme_<ep>_cp`, resolves its checkpoint with `mltrail.backends.resolve_checkpoint`, and reads
  **`deploy_meta.json`** from the model directory for the task list, target index and DS_ columns.
- `_predict_all()`: after the RF loop, a 6-line block replaces `ep_out[ep][0]` (the value) and
  keeps `ep_out[ep][1]` (the RF confidence) untouched.
- MLTrail's own `backends.chemprop_predict` is **NOT** used — it sends SMILES only, and these
  models need their 200 DS_ descriptor columns. `ML_Reg.chemprop_predict_from_checkpoint` is used
  instead, the same call the assess arms use, so the webapp and the metrics agree.
- `/api/models` now returns `value_model`, `value_model_id` and `confidence_model_id` per endpoint.

Verified 2026-09-09 by an A/B run on 5 public reference SMILES (ethanol, benzene, toluene,
caffeine, naphthalene), flipping solubility from chemprop to rf and holding everything else:
solubility's value changed, every other value stayed bit-identical, and **every confidence stayed
bit-identical across both runs** — proof the confidence never depends on the value model.
Cost: ~34 s for 5 compounds, because each of the 5 chemprop endpoints is its own CLI subprocess.

**Open:** chemprop extrapolates past the assay range. On ethanol it returned 1.4e7 µM solubility,
while RF stopped at 1.48e4 µM — the `label_cap_raw: 15000` winsorization ceiling a tree cannot pass.
Real input is bRo5, so this is unlikely in practice, but a display clip to the assay range is worth
adding. Also still open: a **near-shell deploy path**, needed before mdck and caco2 can use their
actual champions.

## Webapp cell — curved gradient split + a streamed progress bar (2026-09-09)

**1. Tunable gradient split — CURVED by default.** The endpoint cell no longer meets at a hard
edge. The confidence color fills the cell as the base layer, and the value layer is masked out
across the boundary. Two shapes, chosen by `cell split` in the Colors panel:

```css
/* DEFAULT — curved: a quarter-ellipse arc centred on the bottom-left corner */
.epcell .pred{mask-image:radial-gradient(80% 80% at 0% 100%,
    #000 calc(100% - var(--blend,10%)*2.4), transparent calc(100% + var(--blend,10%)*2.4))}
/* override — straight: the classic corner-to-corner diagonal */
.shape-straight .epcell .pred{mask-image:linear-gradient(to top right,
    #000 calc(50% - var(--blend,10%)), transparent calc(50% + var(--blend,10%)))}
```

**Radius 80% is not arbitrary.** A quarter ellipse of normalized radius r covers (pi/4)r^2 of the
box, so r=0.8 gives **50.3%** — the value keeps half the cell, exactly as the diagonal gave it, so
the two readings stay balanced and both numbers sit in unambiguous regions up to blend ~18%.
The x2.4 factor matches the straight mask's perceived band width, so one slider serves both shapes.

`--blend` is the band half-width; a `blend` slider (0–40%, default 10%) drives it, plus `--divop`,
which fades the straight split's hairline as the band widens (`1 - blend/12`). **Blend 0% on the
straight shape reproduces the original hard two-triangle split exactly**, so nothing is lost.
Everything lives in CSS custom properties plus one `.shape-straight` class on `<html>`, so changing
either control needs no row re-render — only `renderColors()`.

CAUTION: the CURVED mask is the bare `.epcell .pred` rule, NOT a `.shape-curved` rule. If it were
class-gated and the class went missing, the value layer would render unmasked and cover the
confidence half completely. The default must be a masked state.

CAUTION on the corner keyword: **`to top right`** puts the band's 50% line on the top-left ->
bottom-right diagonal, matching the old `clip-path` triangles. `to bottom right` uses the OTHER
diagonal. Verified 2026-09-09 with headless Chrome, rendering the clip-path reference beside
`to top right`, `to bottom right` and an explicit `30.62deg`: `to top right` and the explicit angle
match the reference exactly, `to bottom right` does not. **This also found a pre-existing bug** —
the old `.divider` used `to bottom right`, so its hairline sat on the wrong diagonal. Now fixed.

Headless-Chrome gotcha: `--window-size` is CSS pixels and `--force-device-scale-factor` multiplies
the output image. A window too short silently clips the page and makes cells look collapsed —
size the window to the CSS layout, not to the wanted image.

**2. Scoring progress bar (a spinner first, then replaced).** A spinner cannot show progress, so
`/api/predict` now **streams**. It returns newline-delimited JSON: one `{"label","done","total"}`
line per finished stage, then a final `{"result": {...}}` line (or `{"error": ...}`). `_predict_all`
became the generator **`_predict_iter`**, which yields `("step", label, done, total)` after each
model and `("done", rows, flat_df)` once; `_predict_all` is now a thin drain of it, so any other
caller is unchanged. Stages = 1 featurize + 1 per RF model + 1 per chemprop override + 1 per extra
+ 1 render = **16** at the current config. The response carries
`Cache-Control: no-transform` and `X-Accel-Buffering: no` so nothing buffers the stream away.

The front end reads the stream with a `ReadableStream` + `TextDecoder` line splitter
(`readNdjson`) and drives a tqdm-style striped pill: pale-azure track, `var(--azure)` fill with
45-degree white stripes drifting on a 0.7 s loop, plus a percent readout. `prefers-reduced-motion`
stops the drift.

Measured 2026-09-09 on 5 public reference SMILES — the bar is real, not a guess:
`featurizing` + all 8 RF stages land inside **0.3 s** (9/16), then each of the 5 chemprop stages
takes **~6.2 s**, total **31 s**. That shape is exactly why per-column progress was worth the change.

**The stale-cache trap (hit 2026-09-09).** `index.html` carried a HAND-EDITED cache-bust token
(`app.js?v=2026-08-31c`). Changing app.js without bumping it left the browser running the OLD
app.js against the NEW streaming API, which failed as
`SyntaxError: Unexpected non-whitespace character after JSON at position 49` — `res.json()` choking
on the second NDJSON line — and showed no progress bar at all. **Fixed for good:** the `/` route
now reads index.html, rewrites `v=` to app.js's own **mtime**, and returns `Cache-Control:
no-store`. The token on disk reads `?v=auto` so nobody hand-edits it again.

Verification without a CDP client (no websocket lib in env `ML`, and installing one needs
permission): the `readNdjson` splitter was extracted from app.js with a regex and run in node
against the REAL streamed bytes at chunk sizes [1e9], [7], [49], [1,2,3,5,8,13] and [199,3] —
16 steps and the result recovered in every case, including a split at byte 49, the exact position
in the reported error. A self-driving same-origin copy of the page under headless Chrome did NOT
work: `--virtual-time-budget` fast-forwards timers but not the server's real work, so the shot
lands before the bar turns on.

CAUTION for anyone editing the bar markup: `.fill` is a `<span>` inside `.track`, which is a plain
block, **not** a flex container. A non-replaced inline element ignores `width` and `height`, so the
fill painted nothing until `display:block` was added. `.track` itself only works because
`.prog.on` is `inline-flex`, which blockifies its own children.

The page lede also changed: it said "the 8 champion single-task RF models", which stopped being
true when 5 endpoints moved to chemprop values.

## Round-trip deployment check — notebook cells + tests (2026-09-09)

Purpose: prove the DEPLOYED models are wired correctly end to end. The internal set went through
the webapp, and the 22-column export landed at `tmp/20260909_pred_internal.csv` (326 rows, one per
internal compound; columns `compound, smiles, mpo, score, <ep>_pred, <ep>_confidence` x8, plus
`px_activity_*`).

CAUTION: this is **NOT a generalization estimate.** Every deployed model was fitted on EVERY
internal row, so a high R² only proves the plumbing — the id join, the raw units, the transform,
and the chemprop task index. The value of the check is a LOW number: that means something broke.

Two cells in `vignettes/Multitask_adme_preds.ipynb`:

- **`01a26a07`** joins the export to `data.df_internal_exp_all` on `name` == `compound` (the webapp
  carries the uploaded id column through), then per endpoint applies the SAME steps the training
  path applies — the config `filter` (mdck keeps MDR1 only) and `label_cap_raw` winsorization — and
  scores in **MODELLING space** with `ML_Reg.get_reg_metrics_from_preddf`, so the numbers are
  directly comparable to every other arm. It leaves a tidy `rt_long`
  `[compound, endpoint, real_y, pred_y, conf, resid]` and prints `rt_metrics`:
  `unit | value_model | bias | R2_det | R2_pears | RMSE | N`. `value_model` comes straight from
  `webapp.value_model`, so the table says which model produced each column. `bias =
  mean(pred - real)` is included because it is exactly what R²_pears cannot see.
- **`eb77e860`** draws the 4x2 panel, one endpoint per panel: RF confidence vs |residual|, with a
  Spearman rho in each title and a binned-mean trend line. The confidence always comes from RF even
  where chemprop supplies the value, so this asks whether ONE confidence ranks the residuals of
  BOTH model families.

Tables use `print(df.round(3).to_string())`, matching the notebook's existing convention.
`.style` is NOT available — `jinja2` is absent from env `ML`, and it was not installed.

`tests/test_roundtrip_cells.py` (5 tests) execs those two cells **by cell id** against synthetic
frames that mimic the real column names — the raw CDD columns from
`ADME_ENDPOINTS[<ep>]['col']` plus the webapp's 22 columns. No real structure or value is ever
read. Fixtures deliberately inject 5 non-MDR1 mdck rows, one `hlm` value of 0 (log10 -> -inf) and
three saturated solubility values, so the filter, the non-finite drop and the cap are each proven
to reach the metric. The truth is drawn in MODELLING space and inverted to raw, because a raw-space
draw left `logit_pct` almost no spread and made a correct cell look broken. Suite is now 45/45.

## Round-trip result — why confidence is NOT high on training data (2026-09-09)

Round-trip metrics on the internal set (326/326 matched, all 8 endpoints, MODELLING space):
R²det 0.71–0.89, bias |0.002|–0.224, largest bias caco2 +0.224. As expected for predicting on
training data. But the confidences sit mid-range (0.4–0.7), not near 1. **That is correct, for
three separate reasons.**

**1. Tree variance measures DISAGREEMENT, not memorization.** The champion RF keeps sklearn's
default `bootstrap=True`, so each tree draws n rows with replacement and a given row is absent from
a tree with probability (1-1/n)^n -> **0.367**. Of 200 trees, about **73 never saw any given
training compound**. `min_samples_leaf: 2` also stops a tree that DID see it from reproducing it
exactly. So the per-row std stays well above 0 for a training compound: observed p10 of `uq_std`
runs 0.16–0.35 across endpoints. Tree-variance UQ is a chemical-space-support score, not a
training-membership flag.

**2. The calibration is anchored to HELD-OUT error, so it has a hard ceiling.**
`conf_recal = exp(-clip(a + b*std, 0) / rmse_cv)`, and `a`, `b`, `rmse_cv` are all fitted on the
augmented-CV arm. Even at std = 0 the confidence cannot exceed `exp(-a/rmse_cv)`. Deployed
calibration (from MLTrail metrics) against the observed std spread:

| endpoint | recal_b | ceiling (std=0) | best real (p10 std) | typical (median std) |
|---|---|---|---|---|
| solubility | 0.89 | 1.00 | 1.00 | 0.60 |
| logd | 0.81 | 1.00 | 0.73 | 0.50 |
| mlm | 1.13 | 1.00 | 0.69 | 0.43 |
| hlm | 0.75 | 0.80 | 0.58 | 0.44 |
| mdck | 0.67 | 0.77 | 0.55 | 0.49 |
| caco2 | 0.64 | 0.72 | 0.56 | 0.51 |
| ppb | 0.33 | 0.71 | 0.54 | 0.47 |
| **rlm** | **-1.24** | **0.22** | 0.37 | 0.40 |

A confidence of 1 on a compound the model trained on would make the score useless at deploy time,
which is the whole purpose. Pessimism here is by design.

**3. For 5 of 8 endpoints the internal rows are a rounding error in the training set.** Deployed
RF `n_train`: hlm 276,975 | mlm 273,948 | rlm 276,659 | caco2 330,862 | mdck 273,348 vs
logd 4,516 | solubility 5,008 | ppb 1,520. The 325 internal hlm compounds are **0.1%** of that
model's training data, so it never "memorized" them in any useful sense. This also explains caco2's
+0.224 bias: a forest fitted on 330k mostly-public rows shrinks the internal predictions toward the
public mean.

### ★ rlm's confidence is UNVALIDATED (corrected 2026-09-09)

An earlier version of this entry called rlm's confidence "anti-calibrated". **That overstated the
evidence.** The measured facts:

- `rlm` is the only endpoint with a **negative** recal slope (`recal_b = -1.24` deployed, -1.34 in
  the assess pickle), so its `conf_recal` RISES as tree disagreement rises — backwards from the
  mechanism's intent.
- But the underlying relationship it fits is **not measurable**:
  `spearman(uq_std, |resid|)` on the augmented-CV arm is **-0.19 with p = 0.24, n = 39.** The slope
  is a noise fit to a non-relationship, not a real inversion.
- Every other endpoint has a positive and mostly significant association, so the mechanism works
  there: solubility +0.80 (p=5e-28) | mlm +0.44 | logd +0.42 | mdck +0.35 (p=2e-4) |
  caco2 +0.27 (p=0.009) | hlm +0.25 (p=5e-6) | **ppb +0.20 (p=0.1, borderline, n=69)**.
- Both rlm readings are non-significant in either direction — CV rho -0.17 (p=0.3), round trip
  rho +0.11 (p=0.5) — and only **4** rlm compounds land above the 0.5 split in the CV arm.

CAUTION on a trap this exposed: the 5 per-fold rlm slopes are ALL negative (-0.96 to -1.52), which
looks like confirmation but is NOT independent evidence — each fold's fit shares ~31 of the same 39
rows. Consistency across LOFO folds says nothing when n is this small.

Conclusion: **rlm's confidence carries no validated information, in either direction.** With 39
measurements it cannot be settled. Root cause of the slope itself:
`ML_Reg.calibrate_confidence_params` uses plain `np.polyfit(s, resid, 1)` with NO non-negativity
constraint, although its own docstring says "nonneg least-squares fit"; `apply_confidences` clips
the PRODUCT `a + b*std` at 0, never the slope.

**Preferred fix** (better than blindly clamping `recal_b >= 0`, which would impose a prior):
fall back to `conf_rmse` — which uses no slope at all — when the std/|resid| association is not
significant. `ML_Reg.py` is outside this repo, so this waits for explicit permission.

### The CV arm CANNOT see a deploy-calibration defect — only the round trip can

`assess_predictions` gives the CV arms their `conf_*` via `ML_Reg.apply_confidences_lofo`, so each
fold is scored by a calibration fitted on the OTHER folds. The DEPLOYED confidence instead uses the
single pooled `_calibration` bundled into the model. They are different fits, so a fault in the
pooled fit is invisible in the CV panel. On the augmented-CV arm all 8 endpoints split the right way
(bigger RMSE on the low-confidence side), rlm included:

| endpoint | rho | RMSE low / n | RMSE high / n |
|---|---|---|---|
| solubility | -0.79 | 0.917 / 50 | 0.206 / 70 |
| logd | -0.41 | 0.672 / 158 | 0.336 / 159 |
| mlm | -0.43 | 0.567 / 232 | 0.248 / 92 |
| mdck | -0.34 | 0.656 / 55 | 0.398 / 52 |
| caco2 | -0.27 | 0.748 / 39 | 0.571 / 56 |
| hlm | -0.24 | 0.473 / 253 | 0.277 / 71 |
| rlm | -0.17 (p=0.3) | 0.787 / 35 | 0.364 / **4** |
| ppb | -0.11 (p=0.4) | 0.338 / 57 | 0.269 / 12 |

**That is the argument for keeping the round trip.** It is the only check that exercises the
confidence a user actually sees.

### What the round trip can and cannot prove

- CAN prove: the plumbing is right — id join, raw units, transform, chemprop task index.
- CAN prove: the confidence RANKING works, and works across model families. 5 of the 8 endpoints
  take their VALUE from chemprop while the confidence comes from RF, and rho is still strongly
  negative there (solubility -0.46, mlm -0.47, logd -0.34). **RF confidence is substantially
  model-agnostic** — it scores chemical-space support, which both families share.
- CANNOT prove: the confidence's absolute SCALE. These residuals are training-set residuals, so
  they are smaller than the held-out errors the calibration targets.

Minor: caco2's binned trend line turns back up in the top bin — that bin holds very few compounds.

### Panel upgrade — a split at the config confidence cut (2026-09-09)

Cell `eb77e860` now draws a dashed vertical rule at `webapp.confidence_split` (0.5, the SAME cut
the webapp colours on, read from config rather than hardcoded) and boxes the **RMSE + n of each
half** in the upper corners: left = least confident (`conf < cut`), right = most confident
(`conf >= cut`). This turns the eyeballed trend into a number a person can quote.

Read it as a pass/fail: a working confidence puts the BIGGER RMSE on the LEFT. On the CV
arm all 8 endpoints pass, rlm included — see the corrected rlm entry above for why that does NOT
clear the deployed rlm calibration.

`tests/test_roundtrip_cells.py` grew to 7 tests: the cut must come from config, exactly one
vertical rule must sit at it, both halves must be annotated, the two n values must partition the
panel's points exactly, and each printed RMSE must equal sqrt(mean(resid^2)) over its own half.
A third panel cell (`560d161e`) runs the same view on the CV pred_dfs, topping up
`output.metrics_results` from `METRICS_PKL_RF_DIR` so it never depends on which endpoint ran last,
and switching a panel off with a 'not available' title when an arm is missing. Suite 50/50.

## How the DEPLOYED confidence is built — the 6-fit recipe (2026-09-09)

Worked example: 1000 internal compounds, plus whatever public rows `BEST_PUBLIC` selects.
`OUTPUT.deploy_endpoint` does **6 model fits**, not 1.

**Fits 1-5 — the calibration run.** Split the 1000 internal compounds into 5 folds of 200 (grouped
by InChIKey). Each fit trains on 800 internal + **ALL** public rows, then predicts its held-out 200
internal compounds. For each held-out compound, record the tree spread (`uq_std`) and the true
error. Every compound is held out exactly once, so this yields **1000 rows and leaves nobody out.**
The 5 fold models are then DISCARDED — only their predictions matter.

**Learn 3 numbers from those 1000 rows** (`calibrate_confidence_params`):
- `recal_a`, `recal_b` — a straight line `|error| ~ a + b*std`
- `rmse_cv` — the RMSE of the 1000 held-out predictions

**Fit 6 — the shipped model.** One new forest on ALL 1000 internal + the public rows, nothing held
out. The joblib bundle stores the forest AND those 3 numbers together.

**At predict time** the 200 trees each score the new compound:
`value = mean(trees)`, `std = spread(trees)`,
`confidence = exp(-clip(recal_a + recal_b*std, 0) / rmse_cv)`.

### No compound is set aside for calibration

There is NO separate calibration hold-out. Every internal compound is used TWICE — once to learn
the std/error rule through its held-out prediction, and once to train the shipped forest. That is
the point of using CV rather than a single hold-out split.

### What a conf_recal number means

It is the expected error expressed relative to the endpoint's own typical CV error:

| conf | expected error |
|---|---|
| 0.37 | 1.00 x rmse_cv — *typical* |
| 0.50 | 0.69 x rmse_cv |
| 0.61 | 0.49 x rmse_cv |
| 0.80 | 0.22 x rmse_cv |

In modelling-space units, from the DEPLOYED calibrations (updated 2026-10-20 to the pinned
`MLTRAIL_IDS.rf` ids 20-27 and 36; the 2026-09-09 values came from an earlier deploy):

| endpoint | rmse_cv | err @ conf 0.37 | err @ conf 0.50 | err @ conf 0.80 |
|---|---|---|---|---|
| solubility | 0.641 | 0.641 | 0.444 | 0.143 |
| logd | 0.554 | 0.554 | 0.384 | 0.124 |
| hlm | 0.421 | 0.421 | 0.292 | 0.094 |
| mlm | 0.482 | 0.482 | 0.334 | 0.108 |
| rlm | 0.755 | 0.755 | 0.523 | 0.168 |
| caco2 | 0.650 | 0.650 | 0.451 | 0.145 |
| mdck | 0.597 | 0.597 | 0.414 | 0.133 |
| mdck_inh | 0.318 | 0.318 | 0.220 | 0.071 |
| ppb | 0.395 | 0.395 | 0.274 | 0.088 |

**The natural neutral point is exp(-1) = 0.37, not 0.5.** A compound in ordinary chemical space
scores near 0.37 by construction, which is why so many webapp cells sit just under the 0.5 colour
split. `webapp.confidence_split: 0.5` therefore means "expected error <= 0.69 x typical" — a
defensible cut, but arbitrary relative to the mechanism. Use **0.37** for a split that means
"better than this model's usual performance".

CORRECTION (2026-10-20): "near 0.37 by construction" is too strong. The least-squares line makes the
MEAN expected error equal to the mean |error|, and the mean |error| is less than `rmse_cv` (about
0.8 x for normal errors). So a typical CV compound scores about exp(-0.8) = 0.45. The audit below
measured 13-62% of the CV compounds above 0.5.

### The one real limitation

Public rows never enter a test fold (`fold_ids_aug` puts them in every train block), so they
contribute ZERO calibration rows. That is correct — `rmse_cv` must describe error on internal bRo5
chemistry, not on public small-molecule space. But it caps the calibration's power at the internal
count: 324 (hlm, mlm) | 317 (logd) | 120 (solubility) | 107 (mdck) | 95 (caco2) | 69 (ppb) |
**39 (rlm)**. Calibration rows as a share of the shipped model's training data run from 7.02% (logd)
down to **0.01% (rlm)**. Proposed remedy if more power is wanted: repeated CV over several fold
seeds (a `calib_repeats` knob), which multiplies the calibration rows without changing the
population described. NOT out-of-bag predictions — an OOB prediction averages only the ~37% of trees
that missed the row, so its variance is ~2.7x a full-forest prediction and `rmse_cv` would come out
pessimistic.

### Audit of the deployed calibrations (2026-10-20)

Question: does the webapp show `conf_rmse`? **No. It shows `conf_recal` for all 9 endpoints.**
`webapp/app.py::_confidence` computes `exp(-clip(recal_a + recal_b*std, 0)/rmse_cv)` from the
calibration in each bundle. All 9 bundles carry a calibration, so the label-std fallback never runs.
The notebook cells use `conf_recal` too (cell `b4b4d803` compares all 4 variants on purpose).

Provenance: the bundles of `MLTRAIL_IDS.rf`, and the tree spread (`uq_std`) of the `augmented_cv` arm
in `output/results/20260923_metrics_rf/`. The last 4 columns apply the DEPLOYED calibration to that spread.

| endpoint | id | trees | rmse_cv | recal_a | recal_b | conf = 1.0 below std | n CV | CV at 1.0 | CV > 0.5 | CV > 0.5 with conf_rmse |
|---|---|---|---|---|---|---|---|---|---|---|
| solubility | 20 | 200 | 0.641 | **-0.097** | 0.836 | 0.116 | 162 | 9.3% | 61.7% | 45.7% |
| logd | 21 | 200 | 0.554 | **-0.100** | 0.799 | 0.125 | 359 | 0.0% | 50.4% | 13.1% |
| mdck | 26 | 200 | 0.597 | 0.222 | 0.587 | — | 148 | 0.0% | 18.9% | 46.6% |
| mdck_inh | 36 | 200 | 0.318 | 0.067 | 0.567 | — | 152 | 0.0% | 52.0% | 34.9% |
| hlm | 22 | 200 | 0.421 | 0.059 | 0.840 | — | 364 | 0.0% | 30.2% | 32.7% |
| mlm | 23 | 200 | 0.482 | **-0.044** | 1.263 | 0.035 | 364 | 3.0% | 33.2% | 42.3% |
| rlm | 24 | 200 | 0.755 | 1.188 | **-1.342** | — | 39 | 0.0% | 12.8% | 94.9% |
| caco2 | 25 | 200 | 0.650 | 0.249 | 0.535 | — | 95 | 0.0% | 58.9% | 81.1% |
| ppb | 27 | 200 | 0.395 | **-0.026** | 0.836 | 0.031 | 113 | 0.0% | 53.1% | 20.4% |

Findings:
- **Saturation (`recal_a < 0`) is real but small for new compounds.** 4 endpoints have a negative
  intercept. Only solubility (9.3%) and mlm (3.0%) put CV compounds at exactly 1.0. Compounds in the
  training set have a smaller tree spread, so the round trip can saturate more (not measured).
- **rlm stays inverted** (`recal_b = -1.342`). See "rlm's confidence is UNVALIDATED".
- **A change to `conf_rmse` is not neutral.** It moves the share above the 0.5 split by up to 82
  points (rlm 13% -> 95%, logd 50% -> 13%). Use it only where the std/error association fails, as
  the preferred rlm fix says.
- **All 9 deployed forests have 200 trees.** The 1000-tree run (2026-10-19) only assesses. The webapp
  gets 1000 trees only after a redeploy.
- **8 of 9 endpoints show a chemprop VALUE with the RF confidence** (`webapp.value_model`). That
  confidence uses the RF tree spread and the RF `rmse_cv`, not the chemprop error. Cell `ace52c94`
  tests whether the RF confidence also ranks the chemprop error.

## External benchmark — the intern's public-only models on our internal set (2026-09-10)

Source audited and cleared: `/home/justasm/Project/serac-intern-project` (see the audit note below).
`predict.py` emits raw assay units in the SAME units as `ADME_ENDPOINTS` — he converts Biogen's
`LOG HLM/RLM_CLint (mL/min/kg)` to uL/min/mg with `HUMAN_MICROSOME_SCALING = 1.157` — so no unit fix
is needed. His models are LightGBM on Morgan-2048 + 217 RDKit descriptors, trained on PUBLIC data
only (n_train 4,677-11,509): TDC, the Biogen ADME 3521 release, OpenADMET, and ChEMBL for mdck.

Run (input needs `id,smiles`; keep both paths OUTSIDE his repo — see the audit caution):

```bash
cd /home/justasm/Project/serac-intern-project
./.venv/bin/python predict.py --input  /home/gtamo/ADME_ML/tmp/20260910_intern_input.csv \
                              --output /home/gtamo/ADME_ML/tmp/20260910_intern_preds.csv
```

Scored through `score_round_trip` (notebook cell `01a26a07`, now a reusable function) so both
prediction sets pass the IDENTICAL truth pipeline — mdck MDR1 filter, solubility cap, non-finite
drop, config transform to modelling space:

| endpoint | N | ours R²det | intern R²det | ours bias | intern bias |
|---|---|---|---|---|---|
| solubility | 121 | 0.833 | 0.287 | +0.028 | -0.119 |
| logd | 318 | 0.891 | 0.493 | +0.013 | -0.393 |
| hlm | 325 | 0.766 | **-0.153** | +0.012 | -0.149 |
| mlm | 325 | 0.775 | 0.290 | +0.017 | -0.105 |
| rlm | 39 | 0.844 | 0.126 | +0.002 | +0.128 |
| caco2 | 95 | 0.712 | **-0.274** | +0.224 | +0.506 |
| mdck | 108 | 0.759 | **-0.356** | +0.090 | +0.479 |
| ppb | 69 | 0.884 | **-0.089** | -0.006 | +0.192 |

CAUTION: this is NOT a like-for-like contest. Our models trained on every one of these 326
compounds, so our column is an upper bound, not a held-out score. His models never saw them, so his
column IS an honest external score. The comparison that matters is **his R²det vs OUR held-out CV
numbers**, not vs this row.

Even so, the finding is real and useful: **a public-only model transfers poorly to our bRo5 series.**
Four endpoints go NEGATIVE on R²det (hlm, caco2, mdck, ppb) — worse than predicting the mean — while
their Pearson r² stays positive (0.085-0.344). That gap is the calibration offset: his caco2 and mdck
carry a +0.48 to +0.51 log-unit bias, i.e. a systematic ~3x over-prediction of permeability on our
chemistry. **This is the cleanest evidence yet for why internal data is needed**, and it is an
independent confirmation of the project's R²det-over-r² rule: r² alone would have called caco2
(0.344) and mdck (0.328) "weak but working", when both are in fact worse than a constant predictor.

## ★ LIKE-FOR-LIKE transfer: our public->internal arms vs the intern's public-only models (2026-09-10)

Notebook cell `f7e1632f`, self-contained (it needs no other cell to have run). **This is the fair
contest**, unlike the round-trip table: all three bars
are public->internal, so NO internal compound was in ANY training set. Our arms are
`ext_->_internal_metrics` from `output.metrics_results` (RF) and `output.metrics_results_cp`
(chemprop); the intern's are his public-only LightGBM scored through the identical truth pipeline
via **`fn.score_round_trip`**, which moved from a notebook cell into `python/functions.py` on
2026-09-10 — a notebook-local definition made the figure depend on the round-trip cell having been
run (NameError otherwise) and dragged round-trip wording into a transfer-only figure. It takes
`truth` and `endpoints` as arguments instead of reaching for notebook globals, and `v=False`
silences its match-count line.

The figure plots TWO bars per endpoint: our BEST arm of the two (SERAC `paper`) against the
intern (SERAC `ember`), with the x tick naming which of ours won. The table below the figure
keeps both of our arms. `CLIP01 = True` clips the DRAWN bars into [0, 1] so both metrics share one
frame (the house `CLIP0` convention from cell `5dc3198e`); a floored bar keeps its TRUE value in the
label, prefixed `↓`, and the y-label says "floored at 0" — so "worse than the mean" is still
readable off the figure, not hidden by it.

**R²det — the intern wins 6 of 8:**

| endpoint | n | ours RF | ours chemprop | ours best | intern | gain |
|---|---|---|---|---|---|---|
| solubility | 120 | **0.422** | -0.119 | 0.422 | 0.287 | **+0.135** |
| logd | 317 | 0.254 | **0.476** | 0.476 | 0.493 | -0.017 |
| caco2 | 95 | -0.217 | **0.241** | 0.241 | -0.274 | **+0.515** |
| mlm | 324 | -0.533 | -0.191 | -0.191 | **0.290** | -0.481 |
| rlm | 39 | -0.724 | -0.302 | -0.302 | **0.126** | -0.428 |
| hlm | 324 | -1.047 | -0.851 | -0.851 | **-0.153** | -0.698 |
| ppb | 69 | -0.949 | -3.353 | -0.949 | **-0.089** | -0.860 |
| mdck | 107 | -3.468 | -1.506 | -1.506 | **-0.356** | -1.150 |

**R² (squared Pearson) — WE win 8 of 8:**

| endpoint | ours best | intern | gain |
|---|---|---|---|
| solubility | 0.577 | 0.430 | +0.147 |
| logd | 0.620 | 0.614 | +0.006 |
| mdck | 0.402 | 0.328 | +0.074 |
| hlm | 0.329 | 0.085 | +0.244 |
| mlm | 0.457 | 0.315 | +0.142 |
| rlm | 0.337 | 0.192 | +0.145 |
| caco2 | 0.529 | 0.344 | +0.185 |
| ppb | 0.087 | 0.086 | +0.001 |

### The conclusion, and it is not the flattering one

**Our public-only models RANK better; his are better CALIBRATED.** We beat him on ranking at every
single endpoint, and he beats us on absolute scale at six. The two metrics disagree completely,
which is the sharpest demonstration of the R²det-over-r² rule this project has produced: on r²
alone we would have declared an 8-0 win, while more than half of our transfer arms are in fact
worse than predicting the mean in raw units.

Likely cause: our transfer arm trains on the narrow `BEST_PUBLIC` origins picked to optimise the
AUGMENTED arm, not standalone transfer. His trains on a broad merged public pool (TDC + Biogen 3521
+ OpenADMET + ChEMBL) with an explicit unit harmonisation, which lands the mean and spread closer to
our assay scale.

**What this reframes:** the big win from augmentation is mostly a CALIBRATION fix, not a ranking
fix. Public data already ranks our compounds fairly well (r² 0.09-0.62); what internal data buys is
the correct absolute scale. Corollary worth testing: a cheap affine recalibration of the transfer
predictions (fit a + b*pred on a small internal set) may recover most of the augmented arm's R²det
at a fraction of the internal-data cost.

CAUTION for anyone quoting the earlier round-trip benchmark (2026-09-10, section above): its
conclusion "a public-only model transfers poorly to our bRo5 series" still holds in absolute terms
for BOTH parties, but it must NOT be read as "ours transfer better". On R²det ours transfer worse.

## ★ WHY the intern's R²det beats ours on transfer — it is the OFFSET, not the transform (2026-09-10)

Question asked: is his R²det better because he trained on raw values rather than log10?
**Answer: no.** He trains in log10 for 7 of 8 endpoints, exactly as we do (his `train.py` ENDPOINTS
spec: caco2/mdck/solubility are STORED as log10 with `log10: False`; hlm/mlm/rlm use `log10: True`;
logd is identity). The single difference is **ppb** — his log10(% unbound) vs our `logit_pct` — and
even there his ranking is identical to ours (r² 0.086 vs 0.087), so the transform explains nothing.

### The decomposition that settles it

For predictions `p` and truth `y`, the R²det achievable after an OPTIMAL affine rescale `a + b*p`
is exactly **r²** (squared Pearson). So r² is the ranking ceiling, R²det is what you get as shipped,
and **`r² - R²det` is the pure calibration penalty.**

| endpoint | ours arm | ours r² | ours R²det | ours calib loss | his r² | his R²det | his calib loss |
|---|---|---|---|---|---|---|---|
| solubility | RF | **0.577** | 0.422 | 0.156 | 0.430 | 0.287 | 0.143 |
| logd | cp | 0.520 | 0.476 | 0.044 | **0.614** | 0.493 | 0.121 |
| hlm | cp | **0.329** | -0.851 | **1.180** | 0.085 | -0.153 | 0.239 |
| mlm | cp | **0.457** | -0.191 | 0.648 | 0.315 | 0.290 | **0.025** |
| rlm | cp | **0.337** | -0.302 | 0.639 | 0.192 | 0.126 | **0.066** |
| caco2 | cp | **0.511** | 0.241 | 0.271 | 0.344 | -0.274 | 0.618 |
| mdck | cp | 0.329 | -1.506 | **1.835** | 0.328 | -0.356 | 0.684 |
| ppb | RF | 0.087 | -0.949 | 1.036 | 0.086 | -0.089 | 0.175 |

**We rank better on 7 of 8. His calibration loss is smaller on 6 of 8 — the same 6 he wins.**
The whole gap is calibration.

### Where the mis-calibration sits: a systematic POSITIVE bias in our transfer arms

Fitting `y ~ a + b*pred` (perfect = slope 1, bias 0):

| endpoint | ours slope | **ours bias** | his slope | his bias |
|---|---|---|---|---|
| solubility | 1.390 | **+0.394** | 0.643 | -0.119 |
| logd | 1.212 | -0.201 | 1.184 | -0.393 |
| hlm | 0.938 | **+0.603** | 0.417 | -0.149 |
| mlm | 1.223 | **+0.538** | 0.969 | -0.105 |
| rlm | 1.089 | **+0.555** | 0.709 | +0.128 |
| caco2 | 1.480 | **+0.360** | 0.574 | +0.506 |
| mdck | 0.813 | **+0.795** | 0.792 | +0.479 |
| ppb | 1.671 | **+0.477** | 0.749 | +0.192 |

Our transfer arms over-predict on **7 of 8** endpoints, by a mean of about **+0.44 log units — a
~2.8x over-prediction in raw units.** The direction is coherent with domain shift: a model trained
on public, mostly Ro5-compliant chemistry predicts "typical drug-like" values — more soluble, more
permeable, faster-cleared — than our bRo5 series actually shows.

Our slopes also sit above 1 for 6 of 8 (predictions under-dispersed, the usual RF regression to the
mean), but the offset dominates the penalty.

### The probable root cause, and it is our own selection criterion

`BEST_PUBLIC` was chosen to maximise the **AUGMENTED** arm, where internal rows are present to
absorb any offset. That selection therefore never penalised a biased public source. His pool is a
broad merge (TDC + Biogen 3521 + OpenADMET + ChEMBL) with explicit unit harmonisation and no such
selection pressure, so it happens to land nearer our assay scale.

### Actionable: affine recalibration should reverse the result

Fitting just 2 parameters (`a`, `b`) on a small internal subset lifts each transfer arm from its
R²det to its r² ceiling — hlm -0.851 -> 0.329, mdck -1.506 -> 0.329, ppb -0.949 -> 0.087. Since we
win r² on 7 of 8, **a recalibrated transfer arm would beat his on 7 of 8.** This is the cheapest
open win on the board: it needs a handful of internal measurements, not a full augmented training
set. It also refines the earlier claim that augmentation's benefit is mostly calibration — the
benefit is specifically removing a positive offset.

## ★ The transfer figure is scored in MODELLING space — and the space FLIPS the verdict (2026-09-10)

Question asked: are the predictions converted back to actual assay units before r² and R²det?
**No. Both bars are scored in MODELLING space** (log10, or logit for ppb), never in raw units.

Two different routes, same destination:
- **Ours** — `ext_->_internal_preddf.real_y/pred_y` hold the `label` column, which `_endpoint_ML`
  already built in modelling space via the config `fwd()`. Raw units never appear.
- **His** — `predict.py` emits RAW units, then `fn.score_round_trip` applies the config transform to
  BOTH his prediction and the truth. Raw -> back to log10.

Verified: hlm's raw truth mean is 109.9 uL/min/mg while the scored `real_y` mean is 1.454, i.e.
log10 scale, for both paths. And the truth vectors are **bit-identical** on shared compounds
(max|difference| = 0.00e+00 at all 8 endpoints), so the contest is genuinely apples-to-apples.

### CAUTION: the choice of space reverses the result

The SAME predictions, scored both ways:

| endpoint | ours LOG R²det | his LOG R²det | ours RAW R²det | his RAW R²det |
|---|---|---|---|---|
| solubility | 0.422 | 0.287 | **0.425** | **-1.481** |
| logd | 0.476 | 0.493 | 0.476 | 0.493 |
| hlm | -0.851 | -0.153 | **0.081** | -0.044 |
| mlm | -0.191 | 0.290 | **0.196** | -0.033 |
| rlm | -0.302 | 0.126 | **0.273** | -0.050 |
| caco2 | 0.241 | -0.274 | **0.564** | **-2.570** |
| mdck | -1.506 | -0.356 | -0.807 | 0.210 |
| ppb | -0.949 | -0.089 | -0.130 | 0.046 |

**Intern wins R²det 6/8 in log space, but only 3/8 in raw units.**

The mechanism is the slope from the calibration decomposition above. In `y ~ a + b*pred`, OUR slopes
sit above 1 (predictions under-dispersed, RF's regression to the mean) and HIS below 1
(over-dispersed). Exponentiating an over-dispersed log prediction explodes: his solubility and caco2
go to -1.48 and -2.57 in raw units. Our compressed predictions are conservative and survive the
back-transform.

Which space is right depends on the question. Modelling space stays the project default (the assays
are log-normal, so the error is multiplicative, and a raw-space metric is dominated by a handful of
large values — see the 2026-07-20 entry). But the **webapp displays raw units and triages on a raw
cutoff**, so for the deployed decision the raw column is the relevant one — and there our models are
already ahead at 5 of 8.

Minor bookkeeping: `fn.score_round_trip` joins on `name` without a SMILES dedup, so the intern is
scored on ONE extra compound at solubility, logd, hlm, mlm and mdck (the internal SMILES-twin pair,
see the 2026-09-09 entry). 1 row in 107-324 does not move a metric, but the figure's `n=` label is
taken from OUR arm and therefore under-reports his n by 1 at those five endpoints.

## Webapp — colour defaults + SDF export (2026-09-10)

**Colours.** `cell split` defaults to **curved**. The two sliders now open at the ends the user
asked for: `blend` = **soft 20%** (`#c_blend`, range hard 4% .. soft 20%) and `value fade` =
**harder 4** (`#c_sharp`, range smoother 0.25 .. harder 4). Each reset value lives in ONE place in
`app.js` (`BLEND_DEFAULT`, `SHARP_DEFAULT`), used by the reset button AND the "N changed" badge, so
the two can no longer disagree. The CSS fallback `var(--blend,20%)` matches the default, so the
cells never flash a narrower band before `renderColors()` runs. At blend 20% the hairline opacity
`--divop` computes to 0; that is by design (the hairline fades as the band widens) and the curved
default draws no hairline anyway.

CAUTION — the test suite command in CLAUDE.md collects nothing. 8 of the 10 files in `tests/` hold
plain `test_*` functions (pytest style), which `python -m unittest discover -s tests` cannot
collect; the 2 files that DO use `unittest.TestCase` (`test_rf_systematic`,
`test_chemprop_systematic`) now fail at `setUpModule` because commit 0886a5b removed the config
keys they read (`CHEMPROP_SYSTEMATIC`, `PARAMS.features_type`). So `discover` reports
"Ran 0 tests ... FAILED (errors=2)". The 55 function tests all pass when a runner calls them
directly. Open item: either convert the 8 files to `TestCase`, or repair the 2 stale files and
agree on a runner. **RESOLVED 2026-10-19:** all files are `TestCase` now, and the CLAUDE.md command
runs 63 tests; see "Test suite under unittest" at the end.

**SDF export.** New `Download SDF` button beside `Download CSV`, and a `POST /api/download_sdf`
route. The CSV export is built client-side; the SDF cannot be, because the browser never holds the
molblock — so the client posts only the row selection and the server emits the file.

The contract: **if the input was an SDF, every record is re-emitted VERBATIM** — same atoms,
coordinates, charges, stereo flags and original data fields — with only the prediction fields
appended. A csv input has no original record, so a 2D depiction is generated from the SMILES
(`AllChem.Compute2DCoords`) and the export says which path it took.

CAUTION — the alignment trap this exposed. `mltrail.readers._read_sdf` **skips** records RDKit
cannot parse, so the surviving rows no longer line up with the file's record order. Splitting the
file separately to recover the molblocks would therefore attach predictions to the WRONG molecule.
`webapp/app.py:_read_sdf_keep_blocks` parses and splits in ONE pass, so blocks are aligned to rows
by construction. Second trap, found in testing: after `text.split("$$$$")` every record but the
first inherits the separator's newline, which shifts the molblock header (title/program/comment/
counts) and makes RDKit fail — only 1 of 4 records parsed until `.lstrip("\n")` was applied BEFORE
the parse, not just before storing.

Verified 2026-09-10 on a public 5-record SDF (ethanol, aspirin, L-alanine with a stereocentre,
a glycine zwitterion, plus one deliberately corrupt record):
- 4 good records parsed, the corrupt one skipped, and **4 exported**;
- the connection table (everything up to `M  END`) is **byte-for-byte identical** for all 4;
- the original user data field survived, 20 prediction fields were added;
- canonical SMILES unchanged for every record;
- csv input path: 5 records, all RDKit-readable, 2D coords present;
- a subset selection exports only those rows in the requested order; an out-of-range index and an
  empty selection both return HTTP 400 rather than silently exporting the wrong thing.

NOTE for testing the webapp from a shell: a multi-line Bash tool command can be collapsed onto one
line, which silently chains the commands and leaves a STALE uvicorn answering. That produced a
false "only 1 of 4 records parsed" result here. Put webapp test sequences in a script file and run
`bash script.sh`.

## ★★ SEGFAULT LANDMINE — `rdkit.Chem.Draw` must be imported AFTER `seaborn` (2026-09-15)

```
from rdkit.Chem import Draw
import seaborn            # <-- SEGMENTATION FAULT, core dumped, no traceback
```
Reverse the two lines and it is fine. Deterministic, 3/3 runs each way, in the `ML` env
(rdkit 2025.09.3, seaborn present). Nothing is printed — the process dies at import, so a notebook
shows only a dead kernel with no error.

`python/ADME_build_ML.py` imports seaborn at module level (line 28), so
`from rdkit.Chem import Draw; from python.ADME_build_ML import PARAMS` crashes too, and that is how
this was found: the whole `Visualize_fingerprints` harness died with zero output. PIL, matplotlib
offsetbox and `ML_Class` are INNOCENT — an early bisect blamed PIL only because
`matplotlib.offsetbox` pulls PIL in regardless, leaving `Draw` still ahead of seaborn.

**Rule for every notebook and script here: import seaborn (or anything that imports it, such as
`ADME_build_ML`) BEFORE `rdkit.Chem.Draw`.** `Rdkit_tools.py` no longer trips this (fixed
2026-09-15 — its `Draw` / `rdMolDraw2D` imports are now function-local), but a notebook importing
`Draw` directly still must order it after seaborn. `Visualize_fingerprints.ipynb` now imports `Draw` on
the line after `import seaborn as sns`, with a CAUTION comment. `FP_preds.ipynb` does not import
`Draw` at all, so it is unaffected. Verified on the live notebook: seaborn at char 1563, Draw at
1585.

## Tree figure with bits drawn in place (cell 9e13d372, 2026-09-15)

`fn.draw_bit_on_molecule(mol, bit, info, size=..., mol_color=, bond_width=, center_color=,
env_color=, alpha=, bead_radius=)` -> PNG bytes: the WHOLE molecule drawn
(`updateAtomPalette` recolours every element), the bit's radius-N environment in `env_color`, the
central atom in `center_color`. This is the complement to `Draw.DrawMorganBit`, which crops to the
fragment and marks cut bonds with `*` — useless for showing WHERE a bit sits.

**★ Style follows andersle.no, and the trick is what NOT to do (2026-09-15).** The reference is
https://www.andersle.no/posts/2022/drawfingerprint/drawfingerprint.html. Two things make it clean:

1. **Do not recolour the skeleton.** Keeping RDKit's ELEMENT palette (red O, blue N, black C) is
   what reads well. Earlier passes forced the whole molecule grey and then black; both looked worse
   than leaving the palette alone. `mol_color=None` (the default) now skips `updateAtomPalette`
   entirely; pass `BIT_BLACK` / `BIT_GREY` only to override.
2. **Bead colour says what KIND of atom it is**, not merely centre-vs-environment. `BIT_COLORS`
   holds the Okabe & Ito (colour-blind safe) palette the post uses:
   `center (0.337,0.706,0.914)` | `aromatic (0.941,0.894,0.259)` | `ring (0.835,0.369,0.0)` |
   `other (0.8,0.8,0.8)` | `bond (0.8,0.8,0.8)`. An atom is classed centre, then
   `GetIsAromatic()`, then `IsInRing()`, else other — the post's `get_atom_colors` logic.

Signature: `draw_bit_on_molecule(mol, bit, info, size, occurrence, mol_color=None, bond_width=2.0,
colors=None, alpha=1.0, bead_radius=0.3)`; `colors` overrides any `BIT_COLORS` key.
**RDKit accepts an RGBA 4-tuple in `highlightAtomColors` / `highlightBondColors`** (verified), so
`alpha` needs no compositing of our own; `bead_radius` -> `drawOptions().highlightRadius`,
`bond_width` -> `bondLineWidth`, and `fillHighlights=True` gives the solid beads.
Cell 5 surfaces `MOL_C / BOND_W / BEAD_A / BEAD_R / BIT_PAL` and uses element colours at width 2.6,
opaque beads, radius 0.36. The subtitle names the BEAD colours only, never the skeleton colour, so
switching `MOL_C` cannot make it lie.

**`fn.plot_decision_tree_MF_bits(tree, ML_df, mols, radius=2, ...)` -> figure** (moved out of the
notebook 2026-09-15, now that the look is settled). Cell 5 is three lines: fit the tree, call it.

**The tree alone is NOT enough input, and this is the reason.** `tree.tree_.feature[n]` holds a
column INDEX, not a bit id, so the feature names must come from `ML_df`; choosing a molecule to
show a bit on needs both `decision_path` (which rows reach the node) and the `B<id>` columns; and
the STRUCTURES are in neither, since `ML_df` carries no smiles/mol — hence the third argument,
`mols` (an id -> RDKit mol mapping, e.g. `dict(zip(logd.compound, logd.mol))`).

Internals: leaves spread evenly with each parent centred over its children; per split it picks a
molecule from the PRESENT child's population that carries that child's MAJORITY label, smallest
first (see "Which molecule a split box shows", 2026-09-16); split
boxes hold the bit picture plus `n cpds / P`; boxes are shaded by P(positive) on a two-point
SERAC ramp, paper `#E3E0DA` at P = 0 to olive `#74B24A` at P = 1 (2026-09-16); edges read `ABSENT`
in red `#C62828` and `PRESENT` in green `#2E7D32`, both bold and upper case. The four colours are
arguments — `c_low` / `c_high` / `c_absent` / `c_present` — and `cmap='Oranges'` still overrides the
ramp, so the earlier figures reproduce. Pass `SERAC_C['paper']` / `SERAC_C['olive']` from
`config.yaml` to keep the palette in config rather than in the library defaults. Depth comes from `tree.get_depth()`, so it is not tied to the
notebook's `VIZ_DEPTH` — verified at depth 2 (7 nodes, 20.8 x 18.5 in) and depth 4 (23 nodes,
62.4 x 31.8 in). Style and geometry are all keyword args (`col/row/dpi/img/zoom/ygap`,
`mol_color/bond_width/alpha/bead_radius/colors`, `pos_label`, `title`), defaults matching the figure
that was signed off.

**The UNHASHED bits IGNORE stereochemistry; the HASHED ones do not (2026-09-16).** A gap found
by the user's question. `Rdkit_tools.unhashed_morgan` (line 458) and `morgan_bit_info` (line 521)
build `GetMorganGenerator(radius=radius)` with no `includeChirality`, whose default is False.
Both hashed siblings pass `includeChirality=True`: `get_MF_bits_from_df` (line 379) and the H237
block (line 2821). So FP_preds section 2 (H237) separates stereoisomers and section 3 (the
unhashed-bit tree) does NOT.

Verified on public pairs: L/D-alanine, R/S-2-butanol and E/Z-2-butene each give IDENTICAL unhashed
bits and DIFFERENT hashed bits. At the generator level, alanine's two enantiomers share 13 of 13
bits with the flag off and 11 of 13 with it on. Consequence: two stereoisomers with different IC50
carry identical features in section 3 and must land in the same leaf, which caps that tree's
accuracy on any stereo-driven SAR.

**FIXED the same day** (user: "Please add include_chirality = True on both"). `unhashed_morgan`,
`morgan_bit_info` and `plot_decision_tree_MF_bits` now take `include_chirality=True`. The plotter
carries the flag too, because it calls `morgan_bit_info` for the picture and the pair must not
drift. Verified: the three stereo pairs now give DIFFERENT rows at the default and SAME rows at
False; two copies of ethanol stay SAME; and on 8 public molecules with `dedup=False` a MISMATCHED
flag loses 16 of 63 columns from the info map, so the flag must match on both calls exactly as the
radius must.

CAUTION: the bit ids CHANGED. Section 3 of FP_preds must be re-run, and any `B<id>` written down
from an earlier run no longer names the same environment.

**Which molecule a split box shows (2026-09-16, `Rdkit_tools.plot_decision_tree_MF_bits.example`).**
The rows that reach a split AND carry its bit are exactly the rows the split sends right, so the
candidates ARE the PRESENT child's population. That was already true before this change; the user
asked for it after my earlier wording ("the smallest molecule") hid the restriction.

The change is the tie-break. It was the smallest candidate by atom count. It is now the smallest
candidate whose own label equals the PRESENT child's MAJORITY class. Reason: at a child with
P = 0.92, the smallest candidate can easily be one of the 8% that carry the bit and still miss, so
the box showed a structure that contradicted the probability printed above it. The majority class
holds at least half of the candidates, so the filter never empties and needs no fallback branch.
It gives nothing at a near-0.5 child, where "majority" is close to a coin toss.

Verified on 24 public molecules (no internal structure was drawn, saved or read): `draw_bit_on_molecule`
intercepted per split; every box drew from its PRESENT child, carried that child's majority label,
and was the smallest kept; one of four splits changed molecule. `Scripts` suite unchanged at 181
tests / the same 3 pre-existing failures (`test_check_ML_data`, `test_ml_class`, `test_ml_reg`).

**Bit ids are NOT shown** (user, 2026-09-15: "I won't be reading this"). The picture is the label.

**Layout is TWO-PASS, and it has to be.** Guessing a box's half-height from
`px * zoom / (inches * dpi)` is wrong, because `tight_layout` rescales the axes afterwards — the
first attempt put captions across the molecules and arrows inside the boxes. Pass 1 places the
images and leaf rectangles; then `fig.tight_layout()`, `fig.canvas.draw()`, and
`artist.get_window_extent().transformed(ax.transData.inverted())` give each box's REAL data-space
edges; pass 2 hangs the captions and arrows off those. Knobs that matter: `COL`/`ROW` inches per
column and per level, `IMG`/`ZOOM` for the molecule, and `YGAP = 1.28` — row spacing must EXCEED the
box height or the arrows have nowhere to go. Split captions carry a white bbox at `zorder=6` and the
arrows `zorder=1`, so a parent's arrow does not strike through the child's caption.

CAUTION: with 8 leaf columns a molecule can only ever be about 1/9 of the figure width. If the
pictures must be bigger, drop to `VIZ_DEPTH = 2` (4 leaves) — no amount of figure resizing helps,
since the notebook scales the whole figure to the cell width.

**No graphviz.** There is no `dot` binary on this machine and no apt package, and `pip install
graphviz` supplies only the Python wrapper (it shells out to `dot`), so it would fail at render time.
A balanced binary tree needs no automatic layout, so matplotlib + PIL do the job with no new
dependency. `ipywidgets==8.1.9` WAS installed (pip, `ML` env) for the interactive version and is
recorded in `requirements.txt` — with the caveat that it must also be installed where the Jupyter
SERVER runs, since `jupyterlab`/`notebook` are absent from `ML`.

Depth 3 is a deliberate choice: the champion depth-20 tree defines its leaves mostly by ABSENT bits
(its biggest leaf: 20 tests, 1 present), and an absence has no substructure to draw.

## ★★ STRUCTURE-FREE tree figure — the ONLY mode allowed for internal compounds (2026-09-15)

`plot_decision_tree_MF_bits` draws molecules by default. **That is forbidden for internal
compounds**: a structure in an image is a structure leaked, and an image is exactly what gets pasted
into a slide or a ticket. The function therefore takes two independent brakes:

- `mols=None` (now the default) — with no structures supplied, none can be drawn.
- `draw_bits=False` — forces the text-only figure even when `mols` IS available.

`draw_bits=None` (the default) follows `mols`, so simply omitting `mols` is already safe. In the
structure-free mode a split box is a shaded rectangle carrying the bit id in monospace, and the
subtitle reads "split boxes name the unhashed bit; no structures shown". `assert not (draw_bits and
mols is None)` catches the opposite mistake.

`Visualize_fingerprints.ipynb` uses the picture version legitimately: its logD set is PUBLIC
(TDC Lipophilicity_AstraZeneca).

**FP_preds section 3 now draws the structures — the USER's decision (2026-09-15).** They switched
`draw_bits=True`, so the cell builds `MOL_UB = dict(zip(UB.compound, UB.smiles.map(
Chem.MolFromSmiles)))` and passes it. The figure therefore contains INTERNAL structures. The CAUTION
comment on the cell says to keep it on this machine and names the two ways back to the
structure-free version. Claude did NOT run that cell: the edit was verified statically instead —
the cell parses, and an AST read of the call confirms `mols=MOL_UB` (not None) and
`draw_bits=True`, so the `assert not (draw_bits and mols is None)` cannot fire. Parsing is safe
because `unhashed_morgan` reported 0 all-zero rows over all 2067 UB compounds, i.e. every SMILES
parses, so no `mols[cpd]` is None.

Verification is an assertion, not an eyeball: the harness checks the finished figure holds **zero
`AnnotationBbox` and zero `AxesImage` artists** and fails loudly otherwise. Claude did not render or
view this figure at any point.

**Result, FP_preds section 3** (unhashed bits, radius 2, min_compounds 2 over all 2067 UB compounds
-> 6359 bits found, **2476 kept**; radius split 35 / 632 / 1809). Labelled frame 148 compounds
(62.2% hits — UB1 coverage, see the two-target section), section 2's folds reused after an
`assert` that the compound sets match:

| model | ROC-AUC | PR-AUC | MCC | F1 |
|---|---|---|---|---|
| depth-3 tree on UNHASHED bits | 0.918 | 0.951 | 0.713 | 0.891 |

Confusion: TN 46, FP 10, FN 10, TP 82. The depth-3 tree grows to only **7 nodes / 4 leaves**, because
`min_samples_leaf=20` against 148 labelled compounds stops it early — not a bug, and it makes the
figure trivially readable.

Bit filtering by `min_compounds` runs over the WHOLE library, not just the labelled rows. That is
label-free (fingerprints are unsupervised), so it leaks nothing into the folds.

### `nb_edit` can now convert a cell's kind (2026-09-15)

`apply` carries `cell_type` across when it differs, fixing up `outputs` / `execution_count` so the
JSON stays legal. Needed because the "## 3." header was followed by an EMPTY MARKDOWN cell, and the
code had to go there. Tested on a throwaway notebook: a markdown placeholder became a code cell
while a neighbouring cell kept its output.

## ★ Unhashed Morgan code LIVES IN `Scripts/Rdkit_tools.py` (moved 2026-09-15)

`unhashed_morgan`, `morgan_bit_info`, `draw_bit_on_molecule`, `plot_decision_tree_MF_bits` and the
`BIT_COLORS` palette now sit next to their HASHED siblings (`get_MF_bits_from_df`,
`compute_H236_features`, `compute_H237_features`), so all chemistry and depiction is one module.
Call them as **`rdkit_tools.<name>`**, not `fn.<name>`. `python/functions.py` keeps only a pointer
comment; it still owns the InChIKey / leak-control / round-trip helpers.

`unhashed_morgan` now MIMICS `get_MF_bits_from_df`: positional `df_` with `|compound|smiles|`, and it
returns the fingerprint frame `|compound|B<id>|...`. The bit index is opt-in via `return_bits=True`
(the notebook uses it, to print the radius spread). One deliberate divergence: `get_MF_bits_from_df`
DROPS an unparseable-SMILES row, `unhashed_morgan` returns an all-zero row instead — a silent drop
de-aligns the matrix from its labels.

Verified after the move: 4200 logD compounds -> 5957 bits (unchanged), `return_bits` tuple shapes
(4200, 5958) + (15872, 5), the depth-3 figure identical, and `compute_H237_features` /
`compute_H236_features` / `get_MF_bits_from_df` all still build (so `FP_preds.ipynb` is unaffected).

`Scripts/docs/documentation.md` now carries the full reference — the function table, the five defects
of the retired `get_unique_MFs_from_df` family, and the gotchas.

**FIXED 2026-09-15: the `Rdkit_tools` half of the segfault is gone.** It used to import
`rdkit.Chem.Draw` and `rdMolDraw2D` at module level, so `import Rdkit_tools; import seaborn` was
fatal for every caller. `Draw` was referenced only in docstrings and `rdMolDraw2D` only inside
`draw_bit_on_molecule`, so both module-level imports were removed and `rdMolDraw2D` is now imported
inside that one function, with a CAUTION comment where the imports used to be. Verified:
`import Rdkit_tools; import seaborn` is clean 3/3, `draw_bit_on_molecule` still renders with
Rdkit_tools imported FIRST, and the Scripts suite is unchanged (181 tests, the same 3 pre-existing
failures, 4 skipped, 4 expected failures, 1 unexpected success).

STILL LIVE: a notebook that writes `from rdkit.Chem import Draw` itself must keep that line AFTER
`import seaborn` — see the landmine section above. Only the library's half is fixed.

## UNHASHED Morgan fingerprints — `fn.unhashed_morgan` (2026-09-15, `vignettes/Visualize_fingerprints.ipynb`)

New workstream: make a decision tree's splits INTERPRETABLE by mapping each split back to the atom
environment it tests. Hashed H237 bits cannot do this (collisions), so the notebook builds UNHASHED
Morgan bits, where one column IS one environment. Target for the walk-through is PUBLIC logD 7.4.

**Data (cell a02ec8a5).** `autoresearch/predict_adme/public_logd.parquet` via
`params.ADME_CACHE` + `params.ENDPOINT_PUBLIC_FILES['logd'][0]`: 4200 compounds, one origin
`TDC:Lipophilicity_AstraZeneca`, logD -1.50 to 4.50 (mean 2.19, sd 1.20), no nulls, all SMILES parse.
Only `compound/smiles/value/origin` are read — that parquet also carries 4470 pre-built HASHED H237
columns, which are the wrong kind here.

**The old code was incomplete — measured, not assumed.** `Rdkit_tools.get_unique_MFs_from_df` and its
helpers `get_all_bits` / `draw_unique_MFs` / `get_colinear_features` had the right core
(`AllChem.GetMorganFingerprint(..., bitInfo=info)`) but five defects, shown on public molecules:

1. `MF[MF['r'] == r]` kept only bits whose FIRST-SEEN radius equalled r, discarding radius 0 and 1 —
   **59 unique bits in, 6 out** on 6 molecules.
2. It silently dropped molecules with no bit at that radius (ethanol vanished; 6 in, 5 pivoted rows).
3. `bit_info` was populated ONLY with `drawBits=True` (0 vs 59 entries), and held just the first
   molecule per bit — so the bit->atom map, the whole point, was off by default.
4. Dedup compared only ADJACENT columns after sorting: identical `F0`/`F3` -> flagged nothing;
   the same pair made adjacent -> correctly flagged.
5. It returned the tall-skinny frame; the pivoted matrix was built internally and thrown away.
Minor: `draw_unique_MFs` has a bare string where a `print` was meant, so its DANGER path returns
None in silence; `drawMol` is accepted and unused; several bare `except:`.

**Replacement: `python/functions.py`.**
- `unhashed_morgan(df, radius=2, keep_radii=None, min_compounds=2, dedup=True)` -> `(X, bits)`.
  `X` is `|compound|B<id>|...` int8, ONE ROW PER INPUT ROW (an unparseable SMILES gives an all-zero
  row, never a dropped row). `bits` is `|bit|radius|n_compounds|kept|duplicate_of|` for every bit
  found before filtering, so an absorbed duplicate names the column that took it over.
- `morgan_bit_info(mol, radius=2)` -> `{bit: ((atom_idx, radius), ...)}` for ANY molecule, which
  feeds `Draw.DrawMorganBit(mol, bit, info)` directly.
- Both go through `_bit_info_map(gen, mol)`, which uses **`rdFingerprintGenerator.GetMorganGenerator`
  + `GetSparseFingerprint(additionalOutput=ao)`**, not the retired `AllChem.GetMorganFingerprint`.
  RDKit 2025.09.3 prints `DEPRECATION WARNING: please use MorganGenerator` once per molecule from the
  old call, which floods a 4200-compound run. `GetSparseFingerprint` IS the unhashed fingerprint:
  bit ids and atom environments verified identical to the old call on public molecules, and every
  logD number below is unchanged after the switch. The generator is built once per call, not per
  molecule. `Draw.DrawMorganBit` / `DrawMorganEnv` accept the new map and emit no warning.
- **Column names keep RDKit's raw bit id (`B<id>`).** The old code renumbered to F0..Fn, which
  destroys bit identity across datasets. Never renumber.

**On the 4200 logD compounds (cell 01e07fa0):** 15,872 bits found; at `min_compounds=2` and dedup,
**5957 kept** (radius 0/1/2 = 45 / 1233 / 4679), 1999 absorbed as duplicates, 7916 dropped as rare.
25 MB, 3.7 s, 0 all-zero rows, median 46 bits per compound. `min_compounds` trades width for
coverage: 1 -> 8092 bits / 34 MB, 10 -> 2071 / 8.7 MB, 25 -> 1029 / 4.3 MB.

**Step 3 — classification on the unhashed bits (cell 38488032, 2026-09-15).** Binarize logD at
**LOGD_HI = 3.0** (the medchem "too lipophilic" line; 2.36, the median, is the balanced
alternative): **1163 high / 3037 low (27.7%)**. Folds and model copy FP_preds exactly —
`StratifiedGroupKFold` on skeleton InChIKey, and one `DecisionTreeClassifier(**TREE_KW)` where
`TREE_KW = champion minus n_estimators`.

| metric | value |
|---|---|
| ROC-AUC | 0.73 |
| PR-AUC | 0.54 |
| MCC | 0.305 |
| F1 | 0.48 |
| accuracy | 0.73 |
| balanced accuracy | 0.644 |
| recall / precision | 0.442 / 0.524 |

Confusion: TN 2571, FP 466, FN 649, TP 514.

**This is a genuinely HARD task, unlike the U2 hit call — and that is the useful contrast.**
Plain accuracy 0.73 barely clears the **0.723 majority-class** bar, so read MCC (0.305) and balanced
accuracy (0.644) instead. Recall is only 0.44: the tree misses more lipophilic compounds than it
finds. A label shuffle returns ROC-AUC **0.500**, so the signal is real but weak. logD is a
whole-molecule property, and a single tree on sparse substructure bits is the wrong shape of model
for it — which is exactly why it makes a good interpretability subject: the tree has real, non-
trivial structure to inspect, instead of the one dominant bit that U2 collapsed onto.

The tree emits **69 distinct probabilities** here (vs 5 on U2), so its ROC curve has usable
resolution for once.

**Step 4 is now ONE LINE (trimmed 2026-09-15).** Cell 5 referenced exactly one name from it —
`FEAT_logd`, the bit-column list — so cell 4 is just that, and `plot_decision_tree_MF_bits`
re-derives the same list internally anyway. The exploration that used to live there (`splits_logd`,
`parent_logd`, `leaf_tests`, the single-bit `DrawMorganBit` demo) was removed at the user's request;
what it FOUND is recorded below and stays true.

*Superseded description of the old cell 4:* `ML_Class` returns only the LAST
fold's model and fits on `.to_numpy()`, so bit names are lost there; step 4 therefore fits ONE tree
on all 4200 rows with the same `TREE_KW`, keeping `FEAT_logd` as the column list.

- `splits_logd`: `node | bit | n_samples | radius | n_compounds`, one row per internal node, joined
  to `bits_logd`. **388 split nodes testing 309 distinct bits.**
- `leaf_tests(node, parent, tree, feat)`: the root-to-node path as `[(bit id, must be PRESENT), ...]`.
  Every split threshold is **0.5** (the columns are 0/1), so LEFT = bit absent, RIGHT = bit present.
- `parent_logd`: child -> (parent, side), built once and reused per leaf.
- Placement verified: `fn.morgan_bit_info(mol, MF_RADIUS)` -> `Draw.DrawMorganBit(mol, bit, info)`
  returns a valid depiction (blue central atom, yellow neighbours, dashed bonds + `*` for the
  attachment points).

CAUTION: `Draw.DrawMorganBit(..., useSVG=True)` returns **different types by environment** — an
IPython `SVG` object inside Jupyter, a plain `str` in a headless process. Wrapping it in
`SVG(...)` therefore raises `TypeError: a bytes-like object is required, not 'SVG'` in the notebook
while working fine in a script. The cell handles both:
`_svg = Draw.DrawMorganBit(...); display(_svg if hasattr(_svg, 'data') else SVG(_svg))`.
A headless subprocess CANNOT reproduce the Jupyter branch: `from rdkit.Chem.Draw import
IPythonConsole`, and even `from IPython.display import SVG` next to rdkit, SEGFAULT in this env.
Test such branches with a stub object carrying `.data`, and treat any display-path check done
headless as unverified.

Tree at champion knobs: **777 nodes, 389 leaves, depth 20, 309 bits used.**

**★ The depth-20 tree is the wrong tree to visualize, and the reason is structural.** Its biggest
leaf (node 515, 537 compounds, P(logD>3) = 0.09) is defined by **20 tests of which only 1 is
PRESENT** — the other 19 are absences. An absence names no substructure, so there is nothing to
highlight for it. Deep trees define leaves mostly by what a molecule LACKS. A depth-4 tree gives 23
nodes / 12 leaves / 11 bits and leaves defined by a handful of tests, which is what the interactive
plot needs. The cell prints the PRESENT count per leaf so this is visible rather than surprising.

OPEN for step 5: `Draw.DrawMorganBit` crops to the environment fragment. To show a bit's LOCATION on
the whole structure (the user's actual ask) use `Chem.FindAtomEnvironmentOfRadiusN` + `rdMolDraw2D`
with `highlightAtoms`, the approach the retired `draw_unique_MFs` used. Import cell now also carries
`Draw` and `SVG`.

CAUTION: `Visualize_fingerprints.ipynb` has NO `globals().update(...)` shim, unlike
`FP_preds.ipynb` — config is reached as `params.RF_SINGLETASK`, `params.SERAC_C`. Its import cell
also now carries `importlib.reload(fn)`, because `%autoreload` did not add a newly created
module-level helper (`_bit_info_map`) to the already-imported module, which raised a NameError from
inside a reloaded function.

**The four old functions are REMOVED from `Scripts/Rdkit_tools.py`** (user asked, 2026-09-15, for
module separation): 198 lines replaced by a 10-line pointer to the new home. Verified no caller
existed in any of the 7 repos or any notebook. `compute_H237_features` / `compute_H236_features` are
untouched and still build (the FP_preds path is unaffected). `Rdkit_tools.py` was clean in git, so
`git checkout -- Rdkit_tools.py` in `../Scripts` reverts it.

CAUTION: `python -m unittest discover -s tests` — the command CLAUDE.md documents — collects
**0 tests**. 8 of 10 test files use plain `def test_*()` functions, which `unittest` does not
collect; only `test_chemprop_systematic` and `test_rf_systematic` use `unittest.TestCase`, and both
error at setUp because the 2026-09-08 lean-config pass removed `CHEMPROP_SYSTEMATIC` and
`features_type`, which those retired runners still read. So the suite currently verifies nothing.
Pre-existing, unrelated to this change, but it means notebook/probe checks are the only real
verification today. **RESOLVED 2026-10-19:** the CLAUDE.md command runs 63 tests, all pass; see
"Test suite under unittest" at the end.

## Notebook editing — `python/nb_edit.py`, never clear the live notebook (2026-09-15)

The user's notebook outputs are their record of a run and are NOT recoverable (FP_preds.ipynb is
untracked, so git cannot restore them). Claude destroyed some on 2026-09-15 by running
`jupyter nbconvert --clear-output --inplace` on the live file. That approach is now banned.

`python/nb_edit.py` replaces it with a scratch-copy workflow:

| command | effect |
|---|---|
| `nb_edit.py checkout <nb>.ipynb` | copies to `<nb>.claude.ipynb` and clears the COPY only |
| `nb_edit.py cells <nb>` | lists index / id / first source line, reads no output |
| `nb_edit.py apply <nb>.ipynb --cell <id>` | writes ONLY the named cells' SOURCE back to the live file |
| `nb_edit.py apply <nb>.ipynb --all` | every differing cell — UNSAFE mid-session, see below |

`apply` matches cells by **id**, not index, so a cell the user inserts mid-session cannot cause a
mis-targeted edit — which is exactly what went wrong earlier that day (matching on `IC50_CAP` hit
the regression cell instead of the user's new classification cell). Only an edited cell loses its
own outputs, which are stale once the source changes; every other cell keeps its outputs.

**Always `--cell <id>`, never `--all`.** `--all` pushes every cell whose source differs, so a cell
the user edits in the LIVE notebook after the checkout gets overwritten with the stale copy. Name
the ids you actually changed. Sequence: checkout, edit, apply those ids, delete the copy.

**Conflict guard.** `checkout` records each cell's source hash in the copy's metadata, and `apply`
refuses to write any cell whose live source changed since then (exit 1, nothing written; `--force`
overrides). Verified 2026-09-15 on three cases: the user editing a DIFFERENT cell applies fine; the
user editing the SAME cell is refused and their edit survives; the user merely RE-RUNNING cells
applies fine and every untouched cell keeps its fresh outputs. So the user does not have to stop
working — only the specific cell Claude is rewriting is off limits between checkout and apply.

`*.claude.ipynb` is in `.gitignore`. Do not leave a scratch copy lying around — check out fresh at
edit time (`--force` refreshes), so `apply` can never push stale source. The same rule is in the
Data Privacy section of all 7 sibling `CLAUDE.md` files; the helper itself lives only here.

CAUTION: `apply` rewrites the live notebook. Ask the user to close it in Jupyter first, or the
editor may save its in-memory copy over the change.

## U2 FP IC50 — first RF baseline (2026-09-14, `vignettes/FP_preds.ipynb` cells 6-7)

New workstream, separate from ADME: potency regression on the U2 fluorescence-polarisation assay
(`data/FP/20260914_U2.csv`, a U1 file sits next to it). Not an ADME endpoint, so it does **not**
go through `ADME_build_ML.py`; the notebook calls `Rdkit_tools.compute_H237_features` and
`ML_Reg.run_K_Fold_Xval_Regression` directly.

**Data shape.** The CSV holds 2776 per-measurement rows but only 2067 unique compounds, so a
`groupby('compound').first()` collapse is mandatory. 29 compounds carry more than one distinct
geomean; `.first()` takes one, as `df_all` does elsewhere in this repo.

**Censoring decision (revised 2026-09-15, user's call).** The geomean IC50 column is a STRING: 1739
exact, 1031 right-censored `>`, 6 left-censored `<`. The `>` bounds are NOT all at one ceiling — they
run from 4.3 to 62.4 uM, clustering near 50-54. Convention: **strip the prefix, keep the bound as its
numeric value, then clip at a cap.** So `>9.43` becomes 9.43, and anything above the cap becomes the
cap. Cap = **100 uM** (`IC50_CAP` in the notebook cell; move it to `config/config.yaml` once the
workstream settles). On this file the cap binds **nothing** (max value 62.4), so it is a guard for
later files only. Label space is **raw uM**, not log10 and not pIC50 (deliberate; differs from the
ADME `_TF` log10 convention).

*Superseded:* the first pass (2026-09-14) mapped every `>` row to a flat 100 uM. That discarded the
information in the bound and invented a 62-to-100 gap with no compounds in it. It inflated RMSE
(17.45 vs 7.85) and wrecked calibration on the exact subset (R²det -5.69 vs -0.41). Do not go back
to it.

**Baseline result (2026-09-15).** H237 (4469 features, 4035 after the all-zero drop), RF champion
params from `RF_SINGLETASK.champion`, 5 folds, n=2067:

| subset | n | RMSE (uM) | MAE | R²det | R² | Spearman |
|---|---|---|---|---|---|---|
| all compounds | 2067 | 7.85 | 3.68 | **0.904** | 0.904 | 0.905 |
| exact IC50 only | 1209 | 7.80 | 2.90 | **-0.409** | 0.558 | 0.728 |
| censored (`>`) only | 858 | 7.91 | 4.76 | **-1.046** | 0.264 | 0.477 |

**The headline 0.904 still rests on the weak/strong split, not on potency resolution.** Conditioned
on the compounds with a real IC50 the model remains mis-calibrated (R²det negative) and ranks
moderately (rho 0.73). Both conditional subsets score worse than the pooled number, which is the
signature of a model that separates two clouds well and resolves within neither. Read the pooled
metric as a classification proxy. Next step if this workstream continues: model in log10/pIC50
space, or split into a hit classifier plus a potency regressor on the exact rows.

**★ TWO TARGETS — UB1 and UB2, selected by `UB_N` (2026-09-15, user's pattern).**
`data/FP/20260914_U1.csv` joined alongside U2. The loader cell (95d68fe6) renames each file's IC50
column to `ic50_raw_UB1` / `ic50_raw_UB2` and left-joins into one `UB` frame on compound+smiles;
both sections then pick a target with `UB_N = '_UB1' | '_UB2'`. Downstream names lost the `2`
(`H237_UB`, `ML_UB`, `pred_UB`, `ML_UB_clf`, `clf_UB`, `roc_UB`). U1's IC50 column was renamed to
plain `IC50` in the CSV, which is what the loader's rename expects.

**Coverage is very lopsided.** UB2 labels 2067 of 2067 compounds; **UB1 labels only 148** (150 rows,
2 collapse on compound). All 150 UB1 compounds match into UB2 and every shared SMILES agrees, so
the left join loses nothing. Censoring: UB1 is 139 exact + 11 `>`; UB2 is 1207 exact + 858 `>` + 2 `<`.

**★ Bug the second target exposed: unmeasured compounds became confirmed non-hits.**
`(_ic50 < HIT_UM)` returns **False**, not NA, for a NaN IC50. With UB2 that was invisible (every row
had a label). With UB1 it silently labelled **1919 unmeasured compounds as non-hits** — a poisoned
training set. The classification cell now masks on `_ic50.isna()` as well as on the undecidable `>`
rows. The regression cell never had this, because `dropna(subset=['label'])` removes NaN labels
there. Check this whenever a new target with partial coverage is added.

| target | cutoff | n | hits | non-hits | accuracy | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|---|
| UB1 | 10 uM | 148 | 99 | 49 | 0.90 | 0.93 | 0.89 | 0.95 |
| UB2 | 10 uM | 2063 | 1123 | 940 | 0.94 | 0.94 | 0.95 | 0.97 |
| UB1 | 1 uM | 148 | **15** | 133 | — | — | — | unusable |

UB1 at a **1 uM cutoff leaves 15 hits** — 3 per fold. It still runs (7 TP against 8 FN, no better
than chance on the positives) and the fold assert does NOT catch it, because 15 clears the
one-per-fold minimum. The assert only guards the hard sklearn failure; read the printed class counts
to judge whether n is usable. **Use the 10 uM cutoff for UB1**; 1 uM is viable for UB2 only.

UB1 at 10 uM reaches accuracy 0.90 on 148 compounds, which is encouraging but rests on 49 non-hits.
Do not compare its numbers with UB2's without noting the 14x difference in n.

**Single decision tree vs the RF champion (2026-09-15, hit cutoff 1 uM, n=2067, 942 hits).**
Asked whether the predictive power needs 200 trees. It mostly does not.

| model | ROC-AUC skel / Butina | PR-AUC skel / Butina | MCC skel / Butina | F1 skel / Butina | distinct probas |
|---|---|---|---|---|---|
| RF champion (200 trees) | 0.987 / 0.986 | 0.981 / 0.981 | **0.905** / 0.898 | 0.948 / 0.945 | 787 |
| DecisionTree, champion knobs | 0.949 / 0.936 | 0.956 / 0.947 | 0.877 / 0.862 | 0.934 / 0.925 | 5 |
| DecisionTree, all features | 0.946 / 0.941 | 0.951 / 0.947 | 0.875 / 0.870 | 0.933 / 0.929 | 5 |
| DecisionTree, default (no cap) | 0.939 / 0.929 | 0.947 / 0.942 | 0.877 / 0.859 | 0.934 / 0.923 | 2 |
| **DecisionTree, max_depth=5** | 0.958 / 0.957 | 0.881 / 0.902 | **0.883** / 0.861 | 0.937 / 0.923 | 35 |

**MCC costs only ~0.025 and F1 ~0.014 when 200 trees become 1.** The ROC-AUC gap (0.99 -> 0.94-0.96)
is largely an ARTEFACT: a lone tree emits 2-5 distinct probabilities, so its ROC curve is a coarse
staircase with almost no ranking resolution. Judge a single tree on MCC/F1, not ROC-AUC. The
notebook cell now runs `DecisionTreeClassifier(**TREE_KW, ...)` where
`TREE_KW = champion minus n_estimators` (`n_estimators`/`n_jobs` are RF-only); the RF line sits
commented above it for a one-line flip back.

**★ A depth-5 tree reaches MCC 0.883 — the best MCC of any tree tested, beating the deep ones.**
39 nodes, and only **19 of 4469 features** carry any importance, with a single fingerprint bit
holding **0.85** of the total. The hit/non-hit signal is concentrated in a handful of features, not
distributed. That explains every earlier "too good to be true" number: this is an easy, nearly
rule-shaped classification task on a congeneric library, which is also why it survived
cluster-grouped folds and a label shuffle. Feature identity was NOT decoded to substructures (user
instruction, 2026-09-15: no structure inspection) — decode locally if it matters.

Practical read: keep the RF for the deployable model, since it ranks (787 distinct probabilities vs
5) and a calibrated probability is what a triage cell needs. Use the depth-5 tree as the
explanation of WHY the model works, not as the model.

**★ LEAKAGE AUDIT — no material leakage, but the 0.90 is NOT a potency result (2026-09-15).**
Prompted by how good the numbers looked. Five checks; the model is clean, the METRIC is not.

1. *Imputation.* H237 has **0 NaN cells** here, so the pre-split `fillna(mean)` inside both CV
   helpers never fires. No leakage path.
2. *Exact twins.* 2067 names -> **2065 exact InChIKeys**; only 2 groups (4 compounds) are true
   duplicates, and they disagree on the label anyway.
3. *Skeleton twins.* 2067 names -> **1943 skeleton InChIKeys**: 100 groups covering **224 compounds**
   are salts / stereoisomers / tautomers of one connectivity, split across random folds. Regrouping
   the folds by skeleton InChIKey changes nothing: R²det 0.903 -> **0.904**.
4. *Analog optimism.* Median nearest-neighbour Tanimoto from a test compound to its own train block
   is **0.706**; 11% of test compounds have a train neighbour >= 0.90 and **190 (9.2%) >= 0.99**. It
   is a congeneric library. Butina cluster folds (T=0.6, 838 clusters, largest 130) cost only
   **0.012**: R²det 0.903 -> **0.891**. On the exact-IC50 subset the cost is larger but still small
   (R²det -0.438 -> -0.684, rho 0.732 -> 0.642).
5. *Confidence.* Already leakage-controlled by `apply_confidences_lofo`.

| fold definition | n | RMSE (uM) | R²det | rho | exact-only R²det | exact-only rho |
|---|---|---|---|---|---|---|
| random by NAME (reported) | 2067 | 7.87 | 0.903 | 0.906 | -0.438 | 0.732 |
| grouped by skeleton InChIKey | 2067 | 7.84 | 0.904 | 0.906 | -0.470 | 0.737 |
| grouped by Butina cluster T=0.6 | 2067 | 8.37 | 0.891 | 0.882 | -0.684 | 0.642 |

**The real problem is the metric, not the split.** The label is bimodal — exact compounds average
**2.3 uM**, censored compounds average **52.1 uM**, and the pooled std is 25.29 uM. So an ORACLE that
knows nothing but the censored/active flag, and predicts each group's train mean, scores

| predictor | R²det |
|---|---|
| global train mean | -0.000 |
| **oracle: censored-flag group mean** | **+0.941** |
| our RF, cluster-grouped folds | +0.891 |
| our RF, random name folds | +0.903 |

**The RF scores BELOW a two-class oracle.** Every bit of the 0.90 is hit/non-hit separation; the
model adds nothing on top of knowing which side a compound falls. R² on a bimodal label is a
classification score in a regression costume. **Never quote the pooled R²det for this assay.**

What IS real and worth keeping: rank correlation among the exact-IC50 compounds (rho 0.64 under
cluster folds, 0.74 under random folds), and the confidence, which separates error 6x WITHIN the
exact subset. Correct framing for this workstream: report a hit/non-hit classifier (AUC / PR-AUC)
plus a potency regressor trained on the 1209 exact rows, scored in log10 space. Do not report the
pooled regression.

**★ CLASSIFICATION REFRAME — this is the right way to model this assay (2026-09-15).**
Acting on the audit above: binarize at a potency cutoff and classify, instead of regressing a
bimodal label. The notebook now holds BOTH sections: `## 1. Regression` (cell 9 label+CV, cell 10
conf panel) and `## 2. Classification` (cell 12). The classification cell reuses `H237_UB2` from
cell 9 and writes a separate `UB2['hit']` column with `_clf`-suffixed outputs, so running section 2
never clobbers section 1's `label`, `pred_UB2` or `metrics_UB2`.

Label: `hit = geomean IC50 < HIT_UM`, with **HIT_UM = 10 uM** (a notebook variable; move it to
`config/config.yaml` once settled). Balance at 10 uM is **1127 hits / 940 non-hits (54.5%)** — no
class-imbalance handling needed. At 1 uM it would be 942 (45.6%), also usable.

**Censoring makes 4 compounds undecidable.** A `>9.43` row clips to 9.43 and would read as a hit, but
its true IC50 may sit either side of 10 uM. The cell masks those out with
`.astype('boolean').mask(...)` and drops them, leaving **n=2063**. CAUTION: a plain `bool` column
cannot hold `pd.NA` in pandas 2.x — the nullable `'boolean'` dtype is required. Re-check this count
whenever HIT_UM changes; at a higher cutoff many more `>` rows become undecidable.

Folds: `StratifiedGroupKFold` on **skeleton InChIKey** groups (honours `FOLD_GROUP_BY_INCHIKEY`) —
verified 0 groups straddle a split, and the hit rate holds at 0.545 in every fold. Runner is
`ML_Class.K_fold_by_defined_IDs_Classification`, which already emits a `fold` column.

| fold definition | n | ROC-AUC | PR-AUC | MCC | F1 |
|---|---|---|---|---|---|
| random by NAME | 2063 | 0.992 | 0.994 | 0.926 | 0.966 |
| **skeleton InChIKey (the cell)** | 2063 | **0.991** | **0.993** | **0.916** | **0.961** |
| Butina cluster T=0.6 | 2063 | 0.991 | 0.993 | 0.910 | 0.958 |

Confusion at the 0.5 probability cut (skeleton folds): TN 908, FP 32, FN 54, TP 1069.

**Unlike the regression, this result is real.** Cluster-grouped folds cost **0.001** ROC-AUC and
0.006 MCC, so it is not analog memorisation. Majority-class accuracy is 0.544 against the model's
0.96, so the gain is large. A label-shuffle control returns ROC-AUC **0.488**, confirming no
pipeline leak. The earlier conclusion stands and is now quantified: the chemistry supports a strong
**hit / non-hit** call and a weak potency ranking. Report ROC-AUC / PR-AUC / MCC for this assay.

OPEN: the `conf_recal` panel (cell 9) is REGRESSION-only — it needs `uq_std` and a numeric residual,
which the classification `pred_df` (`compound, fold, real_y, pred_y, probas`) does not carry. The
classification counterparts already in `ML_Class` are `get_PPV_vs_proba` and `plot_roc_curve`.

**CV function — use `K_fold_by_defined_IDs`, not `run_K_Fold_Xval_Regression` (2026-09-15).** Only the
former records a per-row `fold` column, and without it `apply_confidences_lofo` returns None, so the
confidence calibration has to fall back to an in-sample fit. Build the folds with
`ML_Reg.get_validation_sets(ML_UB2['compound'].tolist())`. The swap changed nothing measurable
(RMSE 7.85 -> 7.87, R²det 0.904 -> 0.903), and it also drops the ndarray gotcha noted below.
CAUTION: `get_validation_sets` hardcodes `n_splits=5` and silently ignores its `folds` argument.

**Confidence calibration — `conf_recal` transfers to this assay (2026-09-15).** Same recipe as the
deployed ADME endpoints: `calibrate_confidence_params` on the CV arm, then
`apply_confidences_lofo` so each fold is scored by a fit on the other four. Result:
`rmse_cv = 7.87 uM`, `label_std = 25.29 uM`, fit `|resid| ~ -0.76 + 0.80 * uq_std`.

The tree spread is an unusually strong error predictor here — Spearman **0.903** between `uq_std`
and `|residual|`, well above what the ADME endpoints show. All four `conf_*` variants rank almost
identically (spearman vs `|resid|`: labelstd -0.903, rmse -0.903, conformal -0.896, recal -0.889),
so the choice of variant is about the SCALE it reports, not about ranking power.

Panel: `vignettes/FP_preds.ipynb` cell 9 reuses the SAME single-panel style as
`Multitask_adme_preds.ipynb` cell 17 (scatter + 5-bin mean trend + the webapp 0.5 split with a
per-half RMSE box), so U2 reads directly against the 8 ADME panels. Split at 0.5:

| side of split | n | RMSE (uM) |
|---|---|---|
| left, least confident | 605 | 13.76 |
| right, most confident | 1462 | 3.05 |

A **4.5x** RMSE separation across the split, rho **-0.89**, and the 5-bin trend falls monotonically
17.0 -> 8.6 -> 3.9 -> 1.8 -> 0.4 uM. Part of that width comes from the bimodal label (see the audit
below), but the signal SURVIVES inside each class, so it is real: cluster-grouped folds give rho
-0.811 on the exact-IC50 compounds alone (RMSE 17.71 left of the split vs 2.77 right, n=257/952) and
-0.781 on the censored compounds alone. The confidence machinery transfers to this assay unchanged.

Reliability by `conf_recal` decile (expected error = `-ln(conf) * rmse_cv`):

| conf_recal bin | n | mean conf | expected err (uM) | observed err (uM) |
|---|---|---|---|---|
| 0.098-0.211 | 207 | 0.159 | 14.46 | 16.71 |
| 0.211-0.351 | 207 | 0.276 | 10.12 | 9.51 |
| 0.351-0.510 | 206 | 0.433 | 6.59 | 4.42 |
| 0.510-0.650 | 207 | 0.583 | 4.24 | 2.66 |
| 0.650-0.809 | 207 | 0.732 | 2.45 | 1.62 |
| 0.809-0.970 | 206 | 0.888 | 0.94 | 0.94 |
| 0.970-1.000 | 827 | 0.999 | 0.01 | 0.30 |

Conservative through the middle (it promises 6.6 uM and delivers 4.4), slightly optimistic in the
worst decile, and structurally broken at the top.

**★ The saturation problem — 37% of the library gets conf_recal = 1.0.** `recal_a` is NEGATIVE
(-0.76), so `sigma_hat = clip(a + b*std, 0, None)` hits exactly 0 for any compound whose trees agree
within **0.94 uM**, giving `conf = exp(0) = 1.0`. That is **769 of 2067 compounds (37.2%)**. Their
mean error really is small (0.22 uM), but the worst of them is off by **26.7 uM** — so a displayed
confidence of 1.0 is not a guarantee, and the top decile loses all ability to rank. Only 7 of 10
requested deciles survive `qcut` because of the tie mass.

Root cause is a code/doc mismatch in `ML_Reg.calibrate_confidence_params`: the docstring and the
inline comment both say *"nonneg least-squares fit |resid| ~ a + b*std"*, but the code runs an
unconstrained `np.polyfit(s, resid, 1)`. Non-negativity is imposed later on the PREDICTION inside
`apply_confidences`, never on the coefficients. A true NNLS fit (`scipy.optimize.nnls`) would keep
`a >= 0` and remove the saturation. `ML_Reg.py` lives in `../Scripts`, a DIFFERENT repo — do not
edit it from here; raise it there. This affects the deployed ADME confidences too wherever
`recal_a` came out negative — worth auditing the stored calibrations. **AUDITED 2026-10-20:** 4 of 9 deployed ADME calibrations
have `recal_a < 0`; see "Audit of the deployed calibrations".

**Gotcha in `ML_Reg.run_K_Fold_Xval_Regression`.** The returned `pred_df[ID]` column holds 1-element
numpy arrays, not scalars (`ID_name = np.array(features_df[[ID]])` keeps 2 dims). Any downstream
merge on that column raises `TypeError: unhashable type: 'numpy.ndarray'`. Flatten first:
`pred_df['compound'] = pred_df['compound'].map(lambda a: a[0])`.

### Section 4 — UB selectivity (2026-09-16, cells `2d1ead8c`, `e744e10e`)

`UB_sel` keeps the compounds with BOTH a U1 and a U2 value. Cell `2d1ead8c` plots U2 against
U1 with cutoff lines at `UB1_CUT` / `UB2_CUT` (both 10 uM as set) and a quadrant share table
placed OUTSIDE the axes, so no label hides a datapoint.

**Selectivity label definition.** Positive = potent on UB2 AND weak on UB1, which is the "UB2 only"
quadrant. A censored bound is resolved to the only call it can support, by the `_potent(raw, cut)`
helper in cell `e744e10e`: `<b` with b <= cut is certainly potent, `>b` with b >= cut is certainly
not, and `>b` below the cut or `<b` above it leaves the call UNDECIDABLE and is dropped. This
matters because the reverse — reading a `>5` as potent — creates a FALSE POSITIVE in a class that
holds only a handful of compounds. On a 40-row synthetic cohort the censoring rule dropped 8 rows
(20%). Truth table verified over all nine censored forms plus the missing case.

CAUTION: `~` on an object-dtype boolean Series inverts the INTEGER, not the bool. The helper casts
with `.astype(bool)` first. Without it the cell raises `TypeError: Boolean array expected` as soon
as any value is missing.

**Model (revised the same day).** `FEAT_SET` selects the features: `'H237'` reuses `H237_UB` from
section 1, `'bits'` rebuilds the unhashed Morgan matrix on `UB_sel`. The label and the folds are
identical either way, so the two runs are directly comparable. An assert rejects a NaN in the
feature block, because the CV runner silently DROPS a train row holding NaN and would score a test
row on garbage; pass `impute_by_mean=True` if H237 ever carries one. Then the CHAMPION RANDOM FOREST
under LEAVE-ONE-OUT cross-validation, built as one-compound test sets and passed to
`ML_Class.K_fold_by_defined_IDs_Classification` as `ID_sets`. It replaced the depth-3 decision tree
and its figure, because a forest has no single tree to draw; the cell ends on
`ML_Class.plot_roc_curve` over the pooled LOO predictions instead, which the forest's many distinct
probabilities make smooth.

`LOO_BY` selects the unit held out: `'compound'` (plain LOO) or `'skeleton'`, which holds every
salt/stereoisomer twin out together. CAUTION: plain LOO leaves a twin of the held-out compound in
TRAIN, so it does not carry the anti-leakage guarantee the StratifiedGroupKFold folds elsewhere in
this repo do. `v=False` is deliberate: a one-row fold has no ROC curve, and LOO would print one
metrics block per compound.

Verified on the synthetic cohort: test folds hold exactly one compound under `'compound'`, each
train set is everything-but-one, and under `'skeleton'` a planted enantiomer pair left together
(fold size 2) while the folds still partitioned the cohort.

CAUTION: not yet run on the real data. The quadrant plot showed the "UB2 only" cell holding a very
small share, so every metric this section prints will rest on a few compounds.

## ★ NEW ENDPOINT — `mdck_inh` (P-gp-inhibited MDCK Papp) wired end to end (2026-09-22)

Ninth ADME endpoint, added to `config/config.yaml:ADME_ENDPOINTS`: internal column
`mdck_Mean Papp A to B - PgP Inhibitor`, `log10`, unit `1e-6cm/s`, filtered on
`mdck_Cell line - PgP inhibitor` contains `MDR1`. CAUTION: use the INHIBITOR cell-line column, not
`mdck_Cell line` — one compound carries an mdck_inh value with an empty `mdck_Cell line`, so the
plain column drops it.

**Internal-only endpoint.** No public P-gp-inhibited MDCK source exists, so `ENDPOINT_PUBLIC_FILES`
and `BEST_PUBLIC` hold `[]`. Three code changes in `python/ADME_build_ML.py` made that case work:
- `load_combine_dfs` now calls `_endpoint_dfs` directly instead of the hardcoded `get_<ep>_data`
  alias tuple, so a new config endpoint needs NO code alias.
- `_endpoint_dfs` reads `ENDPOINT_PUBLIC_FILES.get(ep, [])` and builds an empty EXP block.
- `assess_predictions` skips `ext_->_internal` and `ext_->_temp` when `pub_ids` is empty (their
  train set would be empty); 4 arms remain, and `augmented_*` then equals its `internal_*` twin.

**Chemprop.** New grouping `permeability_inh: [caco2, mdck, mdck_inh]` + `BEST_CHEMPROP_GROUPINGS.mdck_inh`.
Existing groupings and their cached stage-1 checkpoints are untouched. Pretrain pool 337,684 public
rows (caco2 337,684 / mdck 273,638 / mdck_inh 0 — the mdck_inh head is learned in stage 2 only).
Not yet measured against RF.

**First RF numbers (2026-09-22, `output/results/20260909_metrics_rf/mdck_inh.pkl`)** — 147 internal
rows, 146 after the non-finite drop (one Papp of 0 -> log10 = -inf):
| arm | R²det | R² | RMSE |
|-----|-------|----|------|
| internal_cv / augmented_cv | 0.684 | 0.684 | 0.315 |
| internal_temp / augmented_temp | 0.592 | 0.632 | 0.266 |
NOT yet registered to MLTrail, so the webapp has no `adme_mdck_inh_h237` column yet. The deploy dry
run passed on the pre-fix 145-row frame (sources `['internal']`).

**Webapp config** carries mdck_inh in `endpoint_order` (after mdck), `cutoffs`
(10 · 1e-6cm/s, `>=`) and `value_model` (`rf`).

**Notebook** (`vignettes/Multitask_adme_preds.ipynb`, 10 cells): the RF loop and the chemprop loop
now read `list(params.ADME_ENDPOINTS)`; `_EP_SIGN` / `_EP_TF` / `CUTOFFS` gained mdck_inh; the two
per-endpoint panels size their grid from the endpoint count and hide the spare axis. The
retrospective comparison figures (intern benchmark, near-shell, `summary_transfer.csv`) keep their
literal 8-endpoint lists — those external files hold no mdck_inh.

## ★ CONFIG — every run-dated path lives in ONE `RUN PATHS` block (2026-09-22)

A retrain needs five paths bumped together. They used to sit in three places, and `ADME_RAW_CSV` was
not in the config at all — `PARAMS.load_params` fell back to the hardcoded default
`data/20260707_all_adme.csv`, so `--overwrite` would have DESTROYED that snapshot in silence.

`RUN PATHS` now sits at the TOP of `config/config.yaml` (it must, so its YAML anchors resolve for
`CHEMPROP_TRANSFER` further down) and holds all five:
`ADME_RAW_CSV`, `METRICS_PKL_RF_DIR`, `METRICS_PKL_CP_DIR`, `CHEMPROP_OUTPUT_DIR`, `CHEMPROP_PRETRAIN_DIR`.

The last two are YAML **anchors** (`&cp_output_dir`, `&cp_pretrain_dir`); `CHEMPROP_TRANSFER.output_dir`
and `.pretrain_dir` are **aliases** (`*name`). So no code changed — `cfg['output_dir']` still resolves —
and the value is edited in one place. CAUTION for the "every key is read by a consumer" rule in the
config header: `CHEMPROP_OUTPUT_DIR` / `CHEMPROP_PRETRAIN_DIR` are read INDIRECTLY, through the alias.

`MF_features_all_path` and `FOLD_GROUP_BY_INCHIKEY` stayed in `PATHS / CV POLICY`: they carry no run date.

**Why the pretrain dir must be bumped for a retrain:** `assess_predictions_cp` reuses a cached stage-1
checkpoint per grouping and passes NO `force_pretrain` (only `deploy_endpoint_cp` has that flag). New
internal compounds change leak control (`drop_internal_twins` removes public molecules that also exist
internally), so a cached checkpoint can hold a molecule that is now internal. A new
`CHEMPROP_PRETRAIN_DIR` is the only lever on the assess path.

**README:** the retrain procedure is now a top-level section, `⚑ RETRAIN AFTER NEW DATA — the full
checklist` (4 steps, ending with the two detached `screen` commands). Endpoint counts across the README
moved 8 -> 9, and the pretrain count 6 -> 7 (the new `permeability_inh` grouping).

## ★ NEW PUBLIC DATASET — the contract, the feature top-up, the pretrain cache (2026-09-22)

Written up because three facts were only discoverable by reading code. README section
`⚑ NEW PUBLIC DATASET — features + chemprop pretrain` carries the procedure.

**1. A public parquet needs FOUR columns, not a feature block.** `DATA._endpoint_dfs` calls
`pd.read_parquet(..., columns=['compound', 'smiles', 'value', 'origin'])`. The existing parquets in
`autoresearch/predict_adme/` carry ~4,469 EXTRA feature columns (F*/MACCS/DS_, e.g. public_hlm has
4,474 columns for 4,189 rows), written by `autoresearch/predict_adme/build_public_features.py` for the
RETIRED runner. The live path never reads them — `DATA.build_MF_features` derives everything from the
SMILES. `value` must ALREADY be in modelling space; `origin` is the exact string `BEST_PUBLIC` selects on.
CAUTION: `build_public_features.py` -> `harmonize_adme.harmonize_all()` reads `ADME_PUBLIC` /
`ADME_SCALING` / `BIOGEN_ADME_CSV`, which the lean config dropped on 2026-09-08. It defaults to
`config/config.yaml` and would raise a KeyError; pass `config/config_legacy_20260903.yaml`.
**UPDATE 2026-10-19:** the cleanup deleted `build_public_features.py` (untracked, gone for good) and
`config_legacy_20260903.yaml` (in git history). Nothing in the repo can rebuild the public parquets now.

**2. The two config keys gate DIFFERENT models.** `ENDPOINT_PUBLIC_FILES` builds the wide `df_all`, so
it gates BOTH RF and chemprop. `BEST_PUBLIC` is read only by `select_best_combo_and_update`, so it gates
RF ONLY — chemprop's `cp_pub` takes every public row of the grouping's tasks straight from `df_all`.
A new file listed only in `ENDPOINT_PUBLIC_FILES` therefore reaches chemprop and NOT the RF augmented arm.
Second trap: `get_internal_public_sets` keeps an origin only when it has MORE than `min_n` (default 1000)
compounds, so a small public source never enters an RF arm whatever `BEST_PUBLIC` says.

**3. H237 needs no action for new compounds; it needs a stamp bump for a new DEFINITION.** The public
cache tops up incrementally (only the missing compounds are featurized, then appended and saved), and the
internal block is always recomputed. A FULL rebuild is required only when the H237 feature set itself
changes. The stamp is a METHOD ARGUMENT, not a config key, set in two places that must move together:
the `date=` default of `DATA.build_MF_features` (what the CLI uses) and the notebook cell
`data.build_MF_features(params, type='H237', date='20260824')`. A column-set mismatch between the cached
public block and the fresh internal block raises, and the message names the cache file.

**4. Stage-1 pretrain reuse is the silent failure mode.** `chemprop_finetune_K_fold_by_defined_IDs`
accepts `force_pretrain`, but `OUTPUT.assess_predictions_cp` NEVER passes it — so on the assess path a new
`CHEMPROP_PRETRAIN_DIR` is the only lever. `deploy_endpoint_cp` has the `--force_pretrain` flag.
Log lines that tell the cases apart (`Scripts/ML_Reg.py`): `> PRETRAIN <n> public rows | <n> tasks ... | <n> ep`
= fresh; `> PRETRAIN reused checkpoint -> <path>` = CACHE HIT, the new public data did not reach stage 1;
`> PRETRAIN skipped (df_pretrain is None)` = the `internal_cv` arm, by design. The deploy path prefixes
all three with `DEPLOY `.

## ★★ CHEMPROP NaN BUG — a task with 0 public labels poisons its stage-1 head (2026-09-22)

**SYMPTOM.** `--assess_CP_all_endpoints` on `mdck_inh`: all 5 folds print `rmse: nan`, then
`ML_Reg.get_reg_metrics_from_preddf` raises `ValueError: Input contains NaN`.

**CAUSE (user's diagnosis, confirmed).** `permeability_inh` = [caco2, mdck, mdck_inh], but the stage-1
pretrain pool held **0** `mdck_inh` labels (caco2 337,684 / mdck 273,638 / mdck_inh 0 — verified in
`transfer_pretrain/permeability_inh/pretrain.csv`). Chemprop fits ONE TARGET SCALER PER TASK, so an
all-NaN column gives a NaN mean and std, and that head can never emit a number. The frozen-encoder
finetune INHERITS the scaler, so stage 2 cannot repair it. Proof in every fold's `predict_out.csv`:
caco2 29/29 and mdck 29/29 predicted, `mdck_inh` **0/29**. The failure is isolated to that one head.
`mdck_inh` is the first endpoint with no public rows at all; every other endpoint's own task has them.
Splitting the stages does NOT help — stage 2 must keep stage 1's target columns or the head shape mismatches.

**FIX 1 — `CHEMPROP_TRANSFER.public_proxy` (config, applied in `DATA.build_ML_data_CP`).** Fills a
task's PUBLIC rows from a related public column; INTERNAL rows keep their real labels, so only stage 1
changes and the stage-2 head re-learns the offset. Entry chosen (user decision 2026-09-22):
`mdck_inh: {file: tf_novartis_mdck_perm.parquet, column: LE_MDCKv2_LogPapp}` — wild-type MDCK (no P-gp),
the closest analogue of MDR1-MDCK + P-gp inhibitor. Result: cp_pub mdck_inh 0 -> **275,529**.
Scale check (aggregate): Novartis LE_MDCKv2_LogPapp mean 1.092 std 0.557 vs internal mdck_inh log10
mean -0.399 std 0.568 — **the spread matches, the offset is +1.49 log**. A pure shift is the best case
for a frozen-encoder transfer, because the stage-2 FFN re-learns the intercept.
CAUTION: this is a PREDICTED Novartis column, not a measurement, and it is a modelling assumption.
Sanity check on the chemistry: internal mdck_inh (-0.399) sits ~0.3 log ABOVE internal mdck (-0.704),
as expected when the inhibitor blocks P-gp efflux.

**FIX 2 — guard.** `build_ML_data_CP` now asserts the SCORED task has >0 public labels, naming
`public_proxy` and `BEST_CHEMPROP_GROUPINGS` in the message. Verified both ways: proxy on -> 275,529;
proxy removed -> assert fires before any training. `mdck` is untouched (273,638).

**MUST DO before re-running:** `transfer_pretrain/permeability_inh/` still holds the POISONED
checkpoint, and `assess_predictions_cp` reuses a cached checkpoint with no force flag. Bump
`CHEMPROP_PRETRAIN_DIR` (RUN PATHS) or the fix has no effect.

**Side note (not the bug):** `CAUTION: 1 RF fold compounds are absent from cp_int`. `_endpoint_ML`
dedups by SMILES and prefers the internal row; `cp_int` does not. One compound therefore sits in RF's
folds but not in cp_int.

## Public MDCK + P-gp-inhibitor data — the internet search (2026-09-22)

Asked whether a public dataset holds MDR1-MDCK Papp A->B measured WITH a P-gp inhibitor (= passive
permeability). **VERDICT: none exists at useful scale.** What is out there:
| source | quantity | size | verdict |
|---|---|---|---|
| Biogen/Fang 2023 (`github.com/molecularinformatics/Computational-ADME`, Polaris `biogen/adme-fang-v1`) | MDR1-MDCK **efflux ratio** B-A/A-B | 885-3,087 per endpoint | WRONG QUANTITY — ER, not passive Papp |
| TDC `PAMPA_NCATS` (NIH-NCATS) | PAMPA pH 7.4, cell-free passive | **5,473 measured** | closest MEASURED analogue; different assay, no cells |
| TDC `Caco2_Wang` | Caco-2 Papp, no inhibitor | 906 | already used for caco2 |
| ChEMBL harvest (measured 2026-09-22, see below) | EXACTLY right quantity | **298 compounds / 348 values** | real but tiny and fragmented — 53 assays, median 3 compounds each |
| AstraZeneca multitask paper (ACS Omega 2025, PMC12631307) | MDCK ER 4,801 + NIH MDCK ER 3,081 | - | PROPRIETARY. Only the trained chemprop v2.1.0 artifact is public (doi 10.5281/zenodo.16948542) |
Best future upgrade: a ChEMBL harvest for the real quantity (small, heterogeneous), or adding
`PAMPA_NCATS` as a MEASURED passive task next to the predicted Novartis proxy.

**HOW MUCH ChEMBL ACTUALLY HOLDS (harvested 2026-09-22 via the ChEMBL REST API).** Funnel over assay
descriptions: 6,792 mention MDCK -> 1,715 also MDR1/P-gp/ABCB1 -> 1,354 also permeability/Papp -> **171
also name a P-gp inhibitor**. Those 171 assays hold 1,072 activities on 494 molecules. Keeping only a
permeability VALUE (not a ratio or a recovery), in a convertible cm/s unit, in the A->B direction leaves
**348 values on 298 unique compounds, from 53 assays** (10 censored `<`). Inhibitor used: elacridar /
GF120918 (the same compound) 182, cyclosporin 47, verapamil 37, zosuquidar 3, valspodar 2, unnamed 77.
337 of 348 name MDR1 explicitly. Median 3 compounds per assay, max 32 — 53 separate protocols.
**SCALE vs internal:** ChEMBL log10(Papp/1e-6 cm/s) mean 0.719 std **0.940**; internal mdck_inh mean
-0.399 std 0.568. So ChEMBL sits ~1.1 log higher AND its spread is 1.7x wider (small drug-like molecules
across heterogeneous protocols, vs our bRo5 series on one protocol).
**VERDICT: do NOT replace the Novartis proxy with it for PRETRAINING** — 298 rows vs 275,529, and a worse
spread match (0.94 vs 0.557 against internal 0.568). Its value is as a small MEASURED external check, or
as an extra task, not as the stage-1 pool. Counts come from regex filters over assay descriptions, so
treat them as a good estimate, not an exact audit.

## ChEMBL mdck_inh harvest — `public_chembl_mdck_inh.parquet`, 289 compounds (2026-09-22)

Built by the new runner `python/harvest_chembl_mdck_inh.py` (PARAMS/DATA/OUTPUT/MAIN), config
`config/chembl_harvest.yaml` — kept OUT of `config/config.yaml`, which serves three consumers only.
**UPDATE 2026-10-19:** the cleanup deleted `config/chembl_harvest.yaml` but kept the runner, so the runner
cannot start. Restore the config with `git checkout d1cf116 -- config/chembl_harvest.yaml`.
Raw API pages cache under `data/public_adme/chembl_mdck_inh/`, so a re-run needs no network (`--refresh`
re-queries, `--dry_run` reports the funnel and writes nothing).

**Funnel (assay descriptions, then activities):** 6,792 mention MDCK -> 1,715 MDR1/P-gp/ABCB1 -> 1,354
permeability/Papp -> 171 name a P-gp inhibitor -> **96 also state the A->B direction**. Those 96 assays
hold 802 activities on 350 molecules -> 434 are a permeability VALUE (not a ratio/recovery) -> 374 after
dropping reverse-leg activity types -> 348 in a convertible unit -> 338 uncensored -> **289 unique
molecules** after a median over assays. All 289 parse in RDKit.

**Output (the four-column public contract `DATA._endpoint_dfs` reads):** compound `PUB_mdck_inh_<i>`,
smiles, value = **log10(Papp / 1e-6 cm/s)** (matches `ADME_ENDPOINTS.mdck_inh.transform`), origin
`ChEMBL:MDCK-MDR1_PgP-inhibitor`. Unit conversion in config: 1 nm/s = 0.1 x 1e-6 cm/s; the other
spellings are already 1e-6 cm/s.

**SCALE — the reason it is NOT wired in:**
| source | mean | std | n |
|---|---|---|---|
| ChEMBL harvest | 0.923 | **0.811** | 289 |
| internal mdck_inh | -0.399 | 0.568 | 146 |
| Novartis `LE_MDCKv2_LogPapp` (the proxy in use) | 1.092 | **0.557** | 275,529 |
The proxy's spread matches internal (0.557 vs 0.568); ChEMBL's is 1.4x wider, because it pools small
drug-like molecules across 96 protocols while our series is bRo5 on one protocol.
**DECISION: the parquet is NOT in `ENDPOINT_PUBLIC_FILES`.** It is 950x smaller than the proxy and a
worse scale match, so it would not help stage 1 — and listing it would make it TRAINING data, destroying
its one real use: a MEASURED, never-seen external check on the proxy assumption. Wire it in only as a
deliberate experiment.
CAUTION if you do: an origin with <=1000 compounds is dropped by `get_internal_public_sets` (`--min_n`),
so RF would ignore it anyway; only chemprop would see it.

**Related code fix:** `build_ML_data_CP`'s proxy now uses `fillna`, so a MEASURED public label always
beats the predicted proxy. Before, the proxy overwrote every public row unconditionally, which would
have silently replaced these 289 measurements had the file been listed.

## ★ `min_n` lowered 1000 -> 100, PHYS dropped, ChEMBL wired into mdck_inh (2026-09-22)

**THE QUESTION:** does lowering the public-origin size gate change any training set? Measured across all
9 endpoints (`get_internal_public_sets` counts, after the SMILES dedup and the internal-twin removal).

**Why it mostly does NOT matter:** `combo = [o for o in origins if o in BEST_PUBLIC[k]]`. The gate can
only bite when `BEST_PUBLIC` names a SMALL origin — and that list was curated from origins that already
passed 1000. Origins in the 100-1000 band that are NOT in `BEST_PUBLIC` change nothing:
`TDC:Clearance_Microsome_AZ` 965 (hlm), `TDC:Caco2_Wang` 819 (caco2), `Biogen:ppb_biogen` 183 (ppb),
`thermodynamic:ESOL` 171 (solubility). CAUTION: those origins DO already reach chemprop, which reads
`ENDPOINT_PUBLIC_FILES` from `df_all` and ignores both `BEST_PUBLIC` and `min_n`.

**THE ONE EXCEPTION — a config/code mismatch found by the sweep.** `BEST_PUBLIC['solubility']` named
THREE origins (ChEMBL, AQUA, **PHYS**) but `thermodynamic:PHYS` has 834 compounds, so `min_n=1000` had
ALWAYS dropped it. The deployed solubility model trained on ChEMBL 3,675 + AQUA 1,213 = 4,888 public
compounds, never on PHYS. The config said one thing and the model did another, silently, for months.
**DECISION (user, 2026-09-22): remove PHYS from `BEST_PUBLIC`** so the config states what runs, and
solubility stays byte-identical at the lower gate. (The 2026-07 sweep is consistent: S9_thermo_pruned,
which drops PHYS and AQUA, scored 0.720 vs plain thermo 0.711 — inside the noise.)

**CHANGES APPLIED.** `PUBLIC_ORIGIN_MIN_N: 100` is now a CONFIG key (it was an argparse default of 1000
plus three hardcoded `min_n=1000` notebook cells). `assess_all_endpoints`, `deploy_all_endpoints` and
`get_internal_public_sets` all default to it; `--min_n` still overrides. `ENDPOINT_PUBLIC_FILES.mdck_inh
= [public_chembl_mdck_inh.parquet]` and `BEST_PUBLIC.mdck_inh = ['ChEMBL:MDCK-MDR1_PgP-inhibitor']`
(explicit, not the empty-list fallback). So mdck_inh now gets a transfer arm and an augmented arm.

**VERIFIED (all 9 endpoints, same day):** combos unchanged everywhere except mdck_inh, which gains its
289 public rows. n_public in TRAIN: solubility 4,888 | logd 4,199 | hlm 276,651 | mlm 273,624 |
rlm 276,620 | caco2 330,767 | mdck 273,624 | **mdck_inh 289** | ppb 1,451.

**EXPECTATION for mdck_inh, recorded BEFORE the run:** the ChEMBL rows sit ~1.3 log ABOVE internal
(0.923 vs -0.399) with a 1.4x wider spread. Every earlier augmentation with a shifted public source HURT
R2det while leaving Pearson r2 flat (wiki 2026-07). So expect the augmented arm to lose to internal-only
and the transfer arm to carry a large positive bias. If it does, that is a measurement, not a bug — and
it is the point of wiring it in.

**CAUTION — an edit was lost to the open editor.** The `mdck_inh` filter column had been set to
`mdck_Cell line - PgP inhibitor` (147 rows) and reverted to `mdck_Cell line` (146 rows) while the user
had `config/config.yaml` open in the IDE. Restored 2026-09-22. Lesson: after Claude edits a file the
user has open, re-read it before trusting it; a full config audit caught exactly this one line.

## mdck_inh run set-up for the 2026-09-22 night run

Scope: **mdck_inh only**. The 20260909 result dirs are KEPT, because the PHYS removal and
`PUBLIC_ORIGIN_MIN_N` 1000->100 provably change no other endpoint's combo (verified across all 9 the
same day). RF and chemprop therefore recompute mdck_inh alone; the other 8 load from their pickles.

State prepared:
- `output/chemprop_models/transfer_pretrain/permeability_inh/` **DELETED** (1.3 GB, user-authorised) —
  it held the all-NaN mdck_inh head. `assess_predictions_cp` reuses a cached checkpoint and passes no
  `force_pretrain`, so leaving it would have silently reloaded the broken model.
- `output/predictions_runs_chemprop_transfer/permeability_inh_mdck_inh/` **DELETED** (50 MB, user-
  authorised) because it held 5 `fold*/model/model_0/best.pt` from the crashed NaN run.
  **CORRECTION (2026-09-23): that deletion was NOT necessary, and the rule first written here was wrong.**
  Checked against the vault: chemprop REWRITES `fold*/model/model_0` on every run, and the transfer path
  never passes `--ensemble-size` (the only `--ensemble-size` in `ML_Reg` belongs to the separate
  ensemble-UQ experiment), so no `model_1` is ever created for the `model_*/best.pt` glob to pick up.
  Every workdir in the vault holds exactly one `model_0` per fold, including `clearance_hlm`, which has
  been re-run several times. **A chemprop WORKDIR is therefore safe to reuse, even after a crash.**
  `CHEMPROP_OUTPUT_DIR` was briefly bumped to a dated path over this, then reverted. Bump it only to KEEP
  a finished run's workdirs for comparison. The config comment now states this.
- `20260909_metrics_rf/mdck_inh.pkl` and `20260909_metrics_cp/mdck_inh.pkl` are both absent, so both
  runners recompute rather than load.
- The other 6 stage-1 checkpoints (all8, clearance, mdck_perm, permeability, ppb_fu, sol_lipo) are
  untouched and still valid, so only `permeability_inh` re-pretrains.

## `fn.score_round_trip` skips an endpoint the prediction table does not carry (2026-09-23)

Adding the 9th endpoint broke every cell that scores an EXTERNAL prediction table: the helper loops over
`params.ADME_ENDPOINTS` and did `d[pred_col(k)]` unguarded, so a table without an `mdck_inh` column
raised `KeyError: 'mdck_inh'` (hit in `vignettes/Multitask_adme_preds.ipynb` cell `f7e1632f`, the intern
transfer figure; his `tmp/20260923_intern_preds.csv` holds the original 8).

**FIX (`python/functions.py`):** an endpoint whose `pred_col(k)` is absent from the merged frame is
SKIPPED and collected into `skipped`, which is printed when `v=True`. So the returned metrics index holds
only what the table actually predicts — a caller must check `.index` rather than assume all 9. Verified on
a synthetic frame built from the real column NAMES with fake values: 8 scored, `mdck_inh` absent, no raise.

**Cell `f7e1632f`** now reads the intern csv FIRST and derives its endpoint list from what he predicts,
then drops any endpoint with no RF transfer arm (printing which), and the title reports the shared-endpoint
count.

**★ ONE CANONICAL FIGURE ORDER — `fn.ordered_endpoints(params)` (2026-09-23).** Deriving a figure's
endpoint list from `params.ADME_ENDPOINTS` put the bars in CONFIG order, which moved `mdck` from position
3 to 7 and no longer matched the older figures. The helper returns `config webapp.endpoint_order` first,
then appends any endpoint that key omits (so a new endpoint is never silently dropped from a figure);
it mirrors `webapp/app.py::_ordered_endpoints`, so the notebook and the webapp grid agree.
Order: **solubility, logd, mdck, mdck_inh, hlm, mlm, rlm, caco2, ppb**.
Used by four cells: `acc47159` (arm bar chart), `560d161e` + `eb77e860` (the per-endpoint panels) and
`f7e1632f` (the intern figure, intersected with his columns). To reorder every figure at once, edit
`webapp.endpoint_order` — nothing else.

Unaffected: cell `01a26a07` (our own round trip) iterates `rt_metrics.index`, so it follows the skip; the
confidence panel `eb77e860` already guards empty frames and just renders an empty mdck_inh panel until the
webapp deploys that endpoint.

## `fn.plot_bar_summary_RF_CP_all_endpoints` — the all-endpoint bar figure moved to `functions.py` (2026-09-23)

Notebook cell `5dc3198e` was 108 lines of figure code with ~30 `_bx_*` locals. It is now 9 lines calling
`python/functions.py::plot_bar_summary_RF_CP_all_endpoints(rf_dir, cp_dir, params, ...)`.

```
fn.plot_bar_summary_RF_CP_all_endpoints(
    params.METRICS_PKL_RF_DIR, params.METRICS_PKL_CP_DIR, params,
    metric='r2det', clip0=True, nearshell_dir='output/results/20260831_ADME_nearshell',
    cp_results=output.metrics_results_cp, out_png=None, dpi=None, v=True)
-> (figure, DataFrame indexed by endpoint)
```
- Three grouped bars per endpoint: `ext_->_internal` / `internal_cv` / `augmented_cv`. Each bar is the
  WINNER of RF vs chemprop (near-shell competes on the augmented arm only), so the figure answers
  "how well can we predict this endpoint", not "how good is one model".
- **`dpi` is the SAVE SWITCH:** `None` shows the figure and writes NOTHING; an int saves at that
  resolution to `out_png`, default `output/figures/bar_summary_RF_CP_<metric>.png`.
- Reads the per-endpoint pickles only — nothing is refitted. `cp_results` lets the in-memory
  `output.metrics_results_cp` win over the pickle, as the old cell did.
- Endpoint order = `fn.ordered_endpoints(params)`. An endpoint with NO RF pickle is skipped and named
  (RF is the only mandatory source); missing chemprop or near-shell simply means fewer candidates.
- Returns the summary frame, so the winner table is data rather than a print: columns `n`, then per arm
  the value and `<arm>_by` (RF / chemprop / near-shell), plus `note` (the winning grouping).
- matplotlib is imported INSIDE the function, keeping `functions.py` importable without a display and
  clear of the seaborn/rdkit.Chem.Draw import-order landmine.

Verified both modes on the live pickles: `dpi=None` wrote no file; `dpi=150` wrote a 96 KB png. The 9
endpoints render in canonical order with the floored-bar arrows intact.

**RF-ONLY TWIN — `fn.plot_bar_summary_RF_all_endpoints(rf_dir, params, ...)` (2026-09-23).** Same three
arms, one model family, no winner contest — cell `acc47159` went 45 lines -> 8. Same `dpi` save switch
(default `output/figures/bar_summary_RF_<metric>.png`), same canonical order, same skip-and-name for a
missing pickle, and `rf_results` lets `output.metrics_results` win over the pickle. Returns
`(figure, DataFrame)` with `n` + one column per arm.

**Shared between the two figures** (added when the second one landed, so the logic exists once):
`_BAR_ARMS` (the three arm keys and legend labels, in draw order), `_METRIC_LABEL` / `_METRIC_SHORT`,
`_load_metrics_pkls(directory, endpoints, in_memory=None)` (unwraps either pickle shape, prefers the
in-memory store, returns the missing list) and `_save_fig(fig, out_png, dpi, default_name, v)` which
holds the dpi-is-the-switch rule in one place. Both figures re-verified after the dedup.

## `vignettes/ADME_ML_results.ipynb` — the minimal results notebook (2026-09-23)

New notebook (the file existed but was 0 bytes). Six cells, three of them markdown: one setup cell and
one call per figure. It REFITS NOTHING — both helpers read the per-endpoint metrics pickles — so it is
cheap to re-run after any assessment.

- setup: `%autoreload 2`, repo root onto `sys.path` (so `python.` imports whether the kernel starts in
  `vignettes/` or the repo root; importing `ADME_build_ML` then chdirs to the root itself), then
  `params = PARAMS('config/config.yaml').load_params()`.
- `## 1. RF only` -> `fn.plot_bar_summary_RF_all_endpoints(params.METRICS_PKL_RF_DIR, params, metric='r2', dpi=None)`
- `## 2. Best model per endpoint` -> `fn.plot_bar_summary_RF_CP_all_endpoints(params.METRICS_PKL_RF_DIR,
  params.METRICS_PKL_CP_DIR, params, metric='r2det', dpi=None)`

Kernelspec copied from `Multitask_adme_preds.ipynb` (display name `chemprop`), so it opens on the same
kernel. Verified by executing every code cell with cwd=`vignettes/` and the magics stripped: both cells
ran, cwd ended at the repo root, both frames held all 9 endpoints, and `dpi=None` wrote no png.


## Can CHEMPROP_OUTPUT_DIR and CHEMPROP_PRETRAIN_DIR be kept across runs? (2026-09-23)

**`CHEMPROP_OUTPUT_DIR` — YES, always.** Chemprop rewrites `fold*/model/model_0` each run and the
transfer path never creates a `model_1`. Bump it only to keep an old run's workdirs.

**`CHEMPROP_PRETRAIN_DIR` — yes, as long as the PUBLIC pool is unchanged.** Stage 1 trains on
`cp_pub` = public rows with >=1 grouping task measured, MINUS internal twins. So it changes when:
| change | re-pretrain? |
|---|---|
| `ENDPOINT_PUBLIC_FILES` edited (file added/removed) | **YES** |
| `CHEMPROP_TRANSFER.public_proxy` edited | **YES** |
| a grouping's task list edited | **YES** (different head, different pool) |
| new INTERNAL compounds (a CDD `--overwrite` pull) | only if they add a public TWIN |
| `BEST_PUBLIC` edited | no — chemprop never reads it |
| `PUBLIC_ORIGIN_MIN_N` changed | no — RF-only gate |

The internal-compound case is decided by `drop_internal_twins`. **Evidence: every `leak control (exact):
dropped N of M` line in every log of this project reads N = 0** — across all endpoints and internal set
sizes from 39 to 325 compounds. Our bRo5 PROTACs simply never twin a public small molecule. So in
practice a CDD pull does NOT invalidate a stage-1 checkpoint; check that line to confirm it stays 0.

CAUTION: the reuse is SILENT — `assess_predictions_cp` passes no `force_pretrain`. The log says which
happened: `> PRETRAIN <n> public rows ...` (fresh) vs `> PRETRAIN reused checkpoint -> <path>` (cached).

## Confidence progression boxplots — transfer -> augmented CV -> round trip (2026-10-19, cell `bd89b82a`)

Question (user): does the RF confidence rise when more relevant data enters the training set?
Cell `bd89b82a` ("## show confidence boxplots") in `vignettes/Multitask_adme_preds.ipynb` answers it.
It draws one panel per endpoint, with three boxes from left to right:

| box | model | source of `uq_std` |
|---|---|---|
| transfer | RF on public rows only | `ext_->_internal_preddf` in `METRICS_PKL_RF_DIR/<ep>.pkl` |
| augmented CV | RF on 4/5 internal + public, scores the held-out fold | `augmented_cv_preddf` |
| round trip | deployed MLTrail RF (`MLTRAIL_IDS.rf`), trained on all internal + public | computed in the cell |

- **Paired.** The three boxes hold the same compounds: the `augmented_cv_preddf` compounds of the endpoint.
- **One calibration per endpoint.** The cell applies the deployed bundle calibration to all three arms
  (`ML_Reg.apply_confidences`), so a box moves only when the tree spread moves. The stored augmented-CV
  `conf_recal` uses leave-one-fold-out calibrations, so the cell does not use it.
- **Fact:** the stored transfer `conf_recal` already uses the pooled augmented-CV calibration.
  `assess_predictions` removes the arm's test compounds from the calibration rows. That arm tests every
  internal compound, so 0 rows remain and the code falls back to `_calibration`.
- The 2026-09-23 pickle `_calibration` equals the deployed v2 bundle calibration (2026-09-24) on 7 endpoints.
  mdck and mdck_inh differ in the third decimal only.
- The round trip reads the internal H237 rows from `data.MF_features['all']`. The bundle `feature_cols`
  are the same 4469 columns in the same order (checked on 3 bundles), so the cell featurizes nothing.
- Bundles reach 0.89 GB on disk (hlm). The box has 377 GB RAM, so the cell does not free them in the loop.
  On synthetic data the cell runs in 6 s.
- **Env fact:** the notebook kernel (`chemprop` env, scikit-learn 1.9.0) loads the 1.8.0 bundles with an
  `InconsistentVersionWarning` only. Per-tree predictions are bit-identical to the `ML` env (synthetic X).
- rlm has `recal_b` < 0, so its confidence RISES with the tree spread. The panel title flags every endpoint
  with `recal_b` < 0. For rlm, compare the spread instead: `conf.groupby(['endpoint', 'arm'])['uq_std'].median()`.
- **Output:** the cell saves `output/figures/20261019_confidence_200_trees.png` before `plt.show()`
  (constants `OUT_PNG`, `DPI = 150`, the dpi of the other saved figures). 200 trees =
  `RF_SINGLETASK.champion.n_estimators`. `conf` holds the long frame (endpoint, arm, compound, uq_std, conf_*).
- **House style since 2026-10-19** (`/home/gtamo/Simplify/rules.md`). Behaviour changes: no median print;
  `fn._load_metrics_pkls` loads the arms (in-memory first); no guard for a missing transfer arm (all 9
  endpoints have one); no spare-panel hiding (9 endpoints fill the 3 x 3 grid).
- Colours: one-hue ramp from `SERAC_C.azure` (`#57c0dd` / `#0ea4cd` / `#08627b`), passes the ordinal checks.
- Test: synthetic compounds + the real vault bundles. Asserts: paired compounds, closed-form `conf_recal`,
  the pickle load, the global `k` unchanged, the PNG at 150 dpi, a safe re-run (same frame).
- **RESULT: PENDING.** The user runs the cell on the real data; record the medians here.

## RF 1000-tree run + new CDD pull (2026-10-19)

Purpose (user): find out if more trees give a better RF confidence. Config changes:
- `RF_SINGLETASK.champion.n_estimators` 200 -> **1000**. The other hyperparameters and seed 42 stay.
- `RUN PATHS` moved to `20261019`: `ADME_RAW_CSV` (`data/20261019_all_adme.csv`), both metrics dirs and
  `CHEMPROP_OUTPUT_DIR`. `CHEMPROP_PRETRAIN_DIR` stays (no change to the public pool).
- Run: `--overwrite --assess_RF_all_endpoints`, env `ML`, inside screen `gene_SAR`, with no log file.
  It writes `output/results/20261019_metrics_rf/`.
- Duration of the 200-tree run on 2026-09-23 (from pickle mtimes): 6 h 10 min. Each of hlm/mlm/rlm/caco2/mdck
  took 62-87 min, and the other 4 took seconds. Expect about 28-30 h at 1000 trees and `n_jobs: 32`.
- CAUTION: this run changes the data AND the tree count, so a difference from 20260923 mixes both causes.
- The deployed RF models stay at 200 trees on the 2026-09-23 data until a `--deploy_RF_all_endpoints`.
  Until then, the round-trip box of cell `bd89b82a` does not match a 1000-tree run.

## Repo inventory — what the targets need (2026-10-19, `docs/f2rm.md`)

`docs/f2rm.md` lists every file per folder with a tag: KEEP / KEEP (cache) / IN USE / YOUR CALL / safe to
delete. Targets: the webapp, `ADME_build_ML.py` (all CLI modes) and every code cell of the 5 notebooks.
Method: file names, sizes, code and config only; no data file opened. The user deletes; Claude deleted nothing.
- `safe to delete` frees about 44 GB (`du -h`): autoresearch 39.3, output 4.5, data 0.2. Of that, 36 GB is
  `autoresearch/predict_adme/chemprop_run/` + `chemprop_transfer_run/` (2026-07 runs).
- `ADME_build_ML.py` reads 14 public parquets + 2 `tf_novartis_*` files from `autoresearch/predict_adme`
  (`ADME_CACHE`), plus the `_ikcache/` InChIKey cache (`fn.inchikeys_for`).
- The webapp needs nothing in `output/`, `data/` or `python/`. All 18 pinned models (RF + chemprop) live
  inside the vault (checked 2026-10-19).
- The vault holds 18 `adme_*` models, all current, so `remove_adme_ml.sh` has nothing left to delete.
- **Broken now:** cell `01a26a07` reads `tmp/20260909_pred_internal.csv`, which is gone, so `01a26a07` and
  `eb77e860` fail (STILL OPEN; the test passes only because it swaps in a synthetic csv). Cell `7b74aef2`
  of `Solubility_sticky_cmps` uses `CHEMLIB_PATH` / `CHEMLIB_OVERWRITE`, and no cell defines them.
  **FIXED 2026-10-19** by the house-style pass: both are cell constants now, and `CHEMLIB_PATH` reads
  `data/chemical_libs/SERAC_lib.csv`, so that file is KEEP.
- `nb:ADME_ML_results` pins `D = '20260909'` and `'20260923'`. Those 4 result dirs stay KEEP until `D` moves.
- `delete_old_files.sh` (repo root) holds one `rm -rf` line per path: 117 active (`safe to delete`), 57
  commented (`YOUR CALL`). It `cd`s to its own folder and exits 1 outside the ADME_ML root. Tested in a
  sandbox: as written, all lines uncommented, and the guard. It deletes nothing the RF run of 2026-10-19 uses.

## Repo cleanup done (2026-10-19)

The user ran `delete_old_files.sh` with 40 of the 57 `YOUR CALL` lines turned on. Result: 157 paths gone
(117 `safe to delete` + 40 `YOUR CALL`). The 17 kept `YOUR CALL` paths stay as commented lines in the script.
Sizes: autoresearch 41 GB -> 1.4 GB, output 11 GB -> 6.4 GB, data 292 MB -> 129 MB, tmp 365 KB -> 126 KB.
Checked after the run: every KEEP path of `docs/f2rm.md` exists, and the 1000-tree RF run still runs.

The 40 `YOUR CALL` deletions:
- all autoresearch scripts: 26 in `predict_adme/`, plus 4 scripts and `config.yaml` in `predict_solubility/`.
  They were untracked, so they are gone for good.
- `autoresearch/predict_adme/internal_targets.parquet` and `internal_MF.parquet` (the test fixture sources).
- `config/chembl_harvest.yaml` and `config/config_legacy_20260903.yaml`.
- `python/run_RF_SingleTask_systematic.py`, `run_Chemprop_SystematicGroups.py`, `nvs_subset_search.py`,
  `nvs_campaign.py`, `build_novartis_clusters.py`.

Kept files that cannot run now, because a dependency is gone (restore with `git checkout d1cf116 -- <path>`):
- `python/run_adme_nearshell.py` imports `nvs_campaign` + `nvs_subset_search`. Its result folder
  `output/results/20260831_ADME_nearshell/` stays, so both bar figures still work.
- `python/harvest_chembl_mdck_inh.py` reads `config/chembl_harvest.yaml`. Its parquet and raw API cache stay.
- `python/harmonize_adme.py` (+ `extract_adme.py`) needs `config_legacy_20260903.yaml`, and its caller
  `build_public_features.py` is gone. The public parquets stay, but nothing can rebuild them.
- `tf_novartis_*.parquet` stay, but `build_novartis_clusters.py` is gone, so nothing can rebuild them.

**Test state after the cleanup** (env `ML`, from the repo root):
- `python -m unittest discover -s tests` (the CLAUDE.md command) runs 12 tests. The 9 in `test_webapp.py`
  pass. 3 modules fail to import: `test_rf_systematic`, `test_chemprop_systematic`, `test_nvs_subset_search`.
- 9 of the 12 test files hold plain `test_*` functions, which `unittest` never collects. A runner that
  imports each `tests/test_*.py` and calls its `test_*` functions directly (no pytest, about 13 s):
  **43 pass, 14 fail**. The same runner on a `git archive` of `d1cf116` (before the cleanup): 49 pass, 12 fail.
- The cleanup removed only the 8 tests of `test_nvs_subset_search.py`, whose module is gone.
  `test_rf_systematic` and `test_chemprop_systematic` already failed at setup since 2026-09-08.
- `test_roundtrip_cells.py`: the same 11 failures before and after (8 `KeyError`, 3 `NameError: fn`); see
  the 2026-09-24 OPEN item.
- `tests/test_metrics_table.py` (new, untracked) passes 2/2.
- Dead files left in `tests/`: `test_rf_systematic.py`, `test_chemprop_systematic.py`,
  `test_nvs_subset_search.py`, and `_adme_fixture.py` (only the first two use it).
  **DONE 2026-10-19:** all 4 deleted, and the suite repaired; see "Test suite under unittest" below.

## Test suite under unittest — 63 tests, all pass (2026-10-19)

`python -m unittest discover -s tests` (env `ML`, repo root) now runs the WHOLE suite: **63 tests, OK,
about 13 s**. Before today it ran only `test_webapp.py`.
- **Converted to `unittest.TestCase`:** the 8 files that held plain `test_*` functions. Each now has one
  class at its end (`TestAssessPredictionsCP`, `TestBuildMLDataCP`, `TestBuildMLData`, `TestConfidence`,
  `TestDeploy`, `TestMetricsTable`, `TestMFFeatures`, `TestRoundTripCells`) and a `unittest.main()` block.
  The helpers stay at module level. A script proved every method body AST-identical to the old
  function body (docstrings compared after `inspect.cleandoc`).
- **RULE for a new test:** write it as a method of a `unittest.TestCase` class. `unittest` does not
  collect a plain top-level `test_*` function, so such a test never runs.
- **Deleted:** `test_rf_systematic.py`, `test_chemprop_systematic.py`, `test_nvs_subset_search.py`,
  `_adme_fixture.py`. Their modules were gone after the cleanup.
- **`test_roundtrip_cells.py` repaired (11 of 11 pass):**
  - The fixture now builds every config `filter` column; it lacked the mdck_inh column.
  - The panel tests take the grid size from the endpoint count (9 endpoints = 5 x 2 with one hidden
    spare axis), and pair the axes with `fn.ordered_endpoints`, the order the cells draw in.
  - The CV-panel namespace now holds `fn`.
- Per file: assess_predictions_cp 6, build_ml_data_cp 6, build_ml_data 6, confidence 5, deploy 11,
  metrics_table 2, mf_features 7, roundtrip_cells 11, webapp 9.
- README: the stale harmonizer paragraph and the "which env runs what" section now match the code, and
  the retrain commands run `mkdir -p output/logs` first, because the cleanup deleted that folder.

## HOUSE STYLE APPLIED TO THE BUILDER AND ALL 5 VIGNETTES (2026-10-19)

Scope: `python/ADME_build_ML.py` and every notebook in `vignettes/`, to the rules in
`/home/gtamo/Simplify/rules.md`. Verified by `python -m unittest discover -s tests`: **63 tests OK**,
which includes the 11 `test_roundtrip_cells` cases that failed before. (Correction, same day: the test
repair and the TestCase conversion in "Test suite under unittest" fixed those 11, not this pass.)

**New rule 21 — type tags.** A name whose type the line does not show now carries `#_> type=sample`
at the end of the line. Forms: `float=0.5`, `list[str]=[solubility,logd,...]`,
`df=cols:[compound,F0,F1,...]`, `dict{dict:df}={solubility:{ext_->_internal_preddf,...}...}`,
and `#_> data.df_all: df=cols:[...]` for a call that sets attributes. The sample holds names and
config values ONLY — never a smiles, a compound id, a label or a prediction. Added to
`Simplify/rules.md` + `examples.md` from the user's `bd89b82a` pair.

**Code moved out of the notebooks into `python/functions.py`** (a cell must hold no `def`):
- `endpoint_metrics_table(metrics_dict, endpoint, params)` — was the 108-line FUNCTIONS cell
  `ad5857c4` with 9 defs. It now reads the triage cutoff from `webapp.cutoffs[ep]` instead of a
  notebook-local `CUTOFFS` dict. Proven identical to the old helper (frame AND html) on all 9
  endpoints. Covered by `tests/test_metrics_table.py`.
- `plot_confidence_panel(ax, conf, resid, split, colors, ...)` — one confidence-vs-residual panel,
  was written out 3 times (`560d161e`, `eb77e860`, FP_preds `36f4fb87`).
- `sol_binary_frames(test, test_MF, public, public_MF, cutoff)` — the internal/public solubility
  frames the 4 evaluation arms of `Solubility_sticky_cmps` each rebuilt.

**Behaviour changes, deliberate:**
1. `Solubility_sticky_cmps` could not run: it read `SOL_OVERWRITE`, `CUTOFF_SOL`, `CHEMLIB_PATH` and
   `CHEMLIB_OVERWRITE` from the config, and all 4 keys were removed long ago. They are now cell
   constants (rule 17), so the notebook runs again. `CUTOFF_SOL = 10` uM and `CHEMLIB_PATH =
   data/chemical_libs/SERAC_lib.csv` restore the documented values — CHECK THEM before trusting a run.
2. Same notebook, cell `998c6bb9` fitted `model` (XGB) on every row, but the prediction cell
   `9ff2de8f` scores with `champion` (HistGradientBoosting). The shipped fit is now `champion`, so
   the sticky predictions no longer come from a model fitted on the last CV fold alone.
3. Same notebook, cell `e2adcb45` named its XGB hyperparameter dict `params`, which overwrote the
   PARAMS object for every later cell. It is now `XGB_KW`.
4. The `globals().update(...)` config shim is gone from all notebooks; cells read `params.<KEY>`.
5. `_endpoint_ML` dedups with a `sort_values('source', key=...)` instead of a temporary `_int`
   column. Proven to return identical rows AND identical order on 300 random frames.
6. `deploy`/`select_best_combo_and_update` docstring said "80/20 temporal split"; the code has always
   cut at 0.7. The docstring now says 70/30. No code change.

**Not changed:** the big import cells of the 4 older notebooks (they carry unused and commented-out
imports, but removing one could break ad-hoc work), and the 4 dead `## TMP` chemprop cells of
`Multitask_adme_preds` (`29c53348`, `f18969ea`, `c27df3eb`, `c9e001a2`), which have referenced
undefined `d_aug` / `aug_ids` / `tlog` since before this pass. Their `SERAC_C[...]` was repointed at
`params.SERAC_C` so the shim removal adds no new failure.

**The `f2rm.md` cleanup ran on 2026-10-19** (full record: "Repo cleanup done"). Of the 28 git-tracked
deletions, `delete_old_files.sh` removed 24: 17 `safe to delete` and 7 `YOUR CALL` (2 config files,
5 python modules). Claude removed the other 4 afterwards, at the user's request: `tests/_adme_fixture.py`,
`tests/test_chemprop_systematic.py`, `tests/test_nvs_subset_search.py`, `tests/test_rf_systematic.py`.
`test_rf_systematic` and `test_chemprop_systematic` had failed at `setUpModule` since 2026-09-08 (retired
config sections `CHEMPROP_SYSTEMATIC` and `features_type`). The 63 remaining tests pass after the cleanup.
CAUTION: to restore one deleted tracked file, name it: `git checkout d1cf116 -- <path>`. Do NOT run
`git checkout .` — it also discards every uncommitted edit in the repo (this house-style pass, the test
conversion, the README and the wiki).

## ML_Hub_API — the prediction API goes into MLTrail (2026-10-22, `/home/gtamo/MLTrail/docs/handoff.md`)

The hub owner's spec `docs/2026-10-21_ml-hub-api.md` asks for a JSON API (`GET /models`,
`POST /models/{key}/predict`, 127.0.0.1:8060) over "ML_hub" models. The user confirmed that ML_hub
means MLTrail, and decided that the API lives in the MLTrail repo. Any web service on bizon can call
it; the hub is the first client. The empty `api/` folder in this repo is not used.

The handoff for the MLTrail agent lists 5 gaps between MLTrail and the spec:
- `mltrail.predict.predict()` loads the model on every call.
- MLTrail's chemprop path sends SMILES only, so it cannot predict the ADME chemprop models
  (smiles+DS). This webapp has its own chemprop path for that reason.
- MLTrail returns the transformed value (log10, logit_pct), but the registry `unit` gives the raw unit.
- MLTrail has no confidence. `conf_recal` lives only in `webapp/app.py::_confidence`.
- RDKit writes each bad SMILES to stderr, which a systemd journal would keep.

Measured: MLTrail `h237` featurizes 1,000 public molecules in about 20 s. It drops `""` and
`"   "` rows like any unparsable SMILES.

FOLLOW-UP for this repo: when MLTrail has shared confidence and inverse-transform functions, switch
`webapp/app.py` to them (`_confidence`, `_INV`), so that the webapp and the API cannot drift.

## ★ NEW ENDPOINT — `chromlogd` (chromatographic LogD) wired for the bioavailability study (2026-12-01)

Goal (user): predict **ChromLogD from structure**, with the internal logd data of
`Multitask_adme_preds.ipynb` beside it. Set up in `vignettes/Bioavailability_preds.ipynb`.

**Source.** CDD protocol **138435 `CHROMLOGD`**, alias `chromlogd`, built by the operator 2026-11-13
(`~/CDD_Vault_API/config/config.yaml`). Readouts: `Date`, `Chromatographic LogDpH 7.4`, `R2`, `S`.
`get_data` names a column `<alias>_<readout>`, so the endpoint column is
`chromlogd_Chromatographic LogDpH 7.4`. The value arrives as float64, so no string parsing is needed.

**A SECOND CONFIG, not a 10th endpoint — `config/config_chromlogd.yaml`.** `webapp/app.py` loops over
`ADME_ENDPOINTS` and `webapp.strict_startup: true` stops the app when an endpoint has no deployed
model. A 10th endpoint in `config/config.yaml` would therefore break the live webapp, and
`--check_mltrail_ids` would exit 1. The copy holds 2 endpoints (chromlogd, logd), its own RUN PATHS
(`data/20261201_all_adme.csv`, `output/results/20261201_chromlogd_{rf,cp}`,
`output/predictions_runs_chemprop_transfer_chromlogd`), `MLTRAIL_IDS` pinned to logd 21/31 with
chromlogd `null`, and one chemprop grouping `lipophilicity: [chromlogd, logd]`. Merge the two endpoint
blocks back into the main config after a `--deploy_RF_all_endpoints`.

**New CDD snapshot `data/20261201_all_adme.csv` — 719 internal compounds x 406 columns.** The
2026-10-19 pull held 326. The pull takes every aliased protocol, so this file also serves a future
9-endpoint run of the main config.

**Counts and the key measurement (2026-12-01, aggregate only):**

| fact | value |
|---|---|
| chromlogd measured | 397 internal compounds (0 public) |
| logd measured | 395 internal + 4,200 public EXP (TDC:Lipophilicity_AstraZeneca) |
| measured for BOTH | **101** |
| Pearson r / Spearman rho (the 101) | **0.655 / 0.609** |
| chromlogd std / IQR | 0.90 / 1.08 |
| logd std / IQR | 1.32 / 1.63 |
| chromlogd rows with fit `R2` < 0.98 | 17 of 397 |

**What that says.** The two assays share about **43% of variance** (r² = 0.43), so logd is a useful
AUXILIARY task but not a substitute: a logd model cannot serve ChromLogD. The chromlogd spread is
narrow (std 0.90 vs logd 1.32), so the same RMSE buys a lower R². Only 101 compounds carry both
labels, so a multitask arm gains little from co-measured rows; it gains from the shared encoder.

**chromlogd is internal-only.** No public chromatographic logD set exists in `ADME_CACHE`, and a
public shake-flask logd row is a different measurement. So `ENDPOINT_PUBLIC_FILES` has no chromlogd
entry, as mdck_inh had before its ChEMBL harvest.
CAUTION for the chemprop arm: a task with no public label makes stage 1 fit a NaN target scaler
(wiki 2026-09-22), so `build_ML_data_CP` raises. `CHEMPROP_TRANSFER.public_proxy` is `{}` with the
candidate line written in a comment: `chromlogd: {file: public_logd.parquet, column: value}`. That
proxy is a modelling assumption (chromatographic retention vs octanol/buffer partition) — decide it
before the chemprop run. The RF single-task arm needs no proxy.

**Verified 2026-12-01** by running the notebook cell's calls on the real config: pull 719 x 406,
`chromlogd augmented: 397 rows (internal=397, EXP=0)`, `logd augmented: 4595`,
`df_all 4891 x 6`, `MF features (H237) 369,792 x 4469 (public 369,101 cached | internal 691
recomputed)`, `ML_data['chromlogd'] 397 x 4474` — every chromlogd compound keeps its features.

**OPEN.** `webapp.cutoffs.chromlogd` is a PLACEHOLDER copied from logd (`value: 3, favorable: '<'`).
No triage cutoff for chromatographic logD is agreed, so the classification columns of
`fn.endpoint_metrics_table` mean nothing until the project sets one.

## chromlogd RF run — set-up and the three decisions (2026-12-01)

The user asked for the previous-work strategy on chromlogd: 5-fold CV, temporal split, public->internal
transfer, the augmented arm and the confidence. RF only in this pass; chemprop can follow.

**The problem.** chromlogd has NO public data, and none exists: the cache holds one public lipophilicity
set, `public_logd.parquet` = 4,200 `TDC:Lipophilicity_AstraZeneca` shake-flask logD7.4 rows (std 1.20).

**Three decisions (user, 2026-12-01):**

| question | decision | why |
|---|---|---|
| public source for chromlogd | the 4,200 TDC logd rows, RAW | it is the only public lipophilicity data; raw keeps the transfer arm public-only |
| rescale public logd onto the chromlogd axis | NO | the map comes from 101 internal compounds, so it would leak the internal scale into a public-only arm |
| model families | RF only | RF carries the 6 arms and it is the only source of a per-row confidence |
| `R2` < 0.98 fit-quality filter (17 of 397) | keep all 397 | no other endpoint uses a quality gate; the filter can be measured later from the stored predictions |

**The scale mismatch is the experiment.** The public rows measure another assay. R²det punishes a wrong
offset AND a wrong slope; Pearson R² is affine-invariant and hides both. The GAP between those two
columns of the transfer arm therefore measures the cost of borrowing the shake-flask assay. Expect the
gap to be large: the fit on the 101 shared compounds is chromlogd = 0.79 + **0.54** x logd, so the public
labels live on a scale about twice as wide as the target.

**Config wired:** `ENDPOINT_PUBLIC_FILES.chromlogd: [public_logd.parquet]` and
`BEST_PUBLIC.chromlogd: ['TDC:Lipophilicity_AstraZeneca']` in `config/config_chromlogd.yaml`.
`ML_data['chromlogd']` = 4,596 rows (397 internal + 4,200 public, one lost to the SMILES dedup).

**Run:** screen session `chromlogd`, env `ML`, log `output/logs/20261201_chromlogd_rf.log`:
`python python/ADME_build_ML.py --config config/config_chromlogd.yaml --assess_RF_all_endpoints
--endpoints chromlogd` -> `output/results/20261201_chromlogd_rf/chromlogd.pkl`.

**Notebook report** (`vignettes/Bioavailability_preds.ipynb`): sections 1-3 mirror
`Multitask_adme_preds.ipynb` — the arms cell, the coverage count, the 6-arm metrics table, the 4
confidence variants, conf_recal against the residual, parity in modelling space and in raw units, and
the RF bar figure. Every cell reads the pickle, so none of them refits.

## ★ RESULT — chromlogd RF, the 6 arms (2026-12-01, `output/results/20261201_chromlogd_rf/chromlogd.pkl`)

RF champion (1000 trees, H237, seed 42), 397 internal compounds, 4,199 public
`TDC:Lipophilicity_AstraZeneca` rows after the InChIKey leak drop. CV folds are InChIKey-grouped, 5
folds. The temporal arms cut the oldest 70% against the newest 30% by SRB registration order (120 test).

| arm | R²det | R² | RMSE | n test | bias |
|---|---|---|---|---|---|
| **augmented CV** (internal + public) | **0.638** | 0.639 | 0.541 | 397 | -0.028 |
| internal CV | 0.618 | 0.620 | 0.556 | 397 | -0.010 |
| augmented temporal | 0.448 | 0.470 | 0.669 | 120 | -0.078 |
| internal temporal | 0.439 | 0.498 | 0.674 | 120 | -0.139 |
| transfer, public -> internal | 0.434 | 0.456 | 0.676 | 397 | -0.118 |
| transfer, public -> temporal test | 0.271 | 0.293 | 0.769 | 120 | -0.132 |

**1. Public shake-flask logD HELPS chromlogd: 0.618 -> 0.638 R²det (+0.020).** The gain is small and
within the usual fold noise, but it is positive, and it goes the other way for logd itself in the
2026-10-19 run (internal 0.806 -> augmented 0.797). The borrowed assay helps the target it does NOT
match more than the one it does.

**2. ★ THE BORROWED ASSAY IS BETTER CALIBRATED THAN THE MATCHED ONE.** Compare the transfer arm of the
two endpoints, both trained on the SAME 4,200 public logD rows:

| transfer arm, public -> internal | R²det | R² | gap = calibration cost |
|---|---|---|---|
| chromlogd (this run) | **0.434** | 0.456 | **0.022** |
| logd (20261019 run) | 0.206 | 0.640 | **0.434** |

For logd the public model ranks well (R² 0.640) and sits on the wrong scale (R²det 0.206) — the
positive-bias story of wiki 2026-09-10. For chromlogd the two metrics nearly agree, bias is -0.118 and
the real-against-predicted slope is 0.907. **Mechanism:** an RF shrinks its predictions toward the
training mean, so the public model emits a narrower range than true logD. The internal chromlogd scale
is itself about half as wide as logD (slope 0.54 on the 101 shared compounds, std 0.90 vs 1.32). The
shrinkage therefore lands near the chromlogd scale by accident. Borrowing the wrong assay cost almost
nothing in calibration here, so the raw-value decision was the right one.

**3. The temporal arms hold up, unlike logd's.** chromlogd keeps R²det 0.439 / 0.448; logd went
negative in the same arms (-0.028 / -0.331). CAUTION: do not read this as a better model. The SRB cut
splits by registration order, and the whole chromlogd set was measured after 2026-11-13, so its newest
block may carry less scaffold novelty than logd's. Measure `nn_tanimoto_dist` before you claim more.

**4. Confidence is well behaved.** `_calibration`: rmse_cv 0.541, recal_a **-0.008** (almost no
saturation, against logd's -0.112), recal_b **0.679** > 0, so confidence falls as the tree spread
rises — not inverted like rlm. The gate earns its place: **177 of 397 compounds (45%) score
conf_recal >= 0.5, and their RMSE is 0.405 against 0.541 for all** — 25% less error on the confident
half.

**Headline.** The best arm is the public-augmented CV at **R²det 0.638, RMSE 0.541** on a label whose
own std is 0.90. logd reaches 0.797 on a std of 1.20. ChromLogD is the harder target, as its narrower
spread predicts.

**Report**: `vignettes/Bioavailability_preds.ipynb` sections 1-3. Every cell ran headless on this
pickle (2026-12-01), including the metrics table, the 4 confidence panels, both parity figures and the
bar figure. NOT deployed: `MLTRAIL_IDS.rf.chromlogd` is still null.

---

## ★ UQ REVIEW — Malinin et al. 2020, "Uncertainty in Gradient Boosting via Ensembles"

*2026-12-01. arXiv 2006.10562 (v4, Apr 2021). Yandex. Code: github.com/yandex-research/GBDT-uncertainty.
Read in full. Scored our chromlogd confidence against it with
`scratchpad/prr_check.py` + `aleatoric_check.py` on `output/results/20261201_chromlogd_rf/chromlogd.pkl`.*

**Verdict: do not adopt the method. Take one idea from it.**

**What the paper does.** It builds ensembles of CatBoost models (SGB, SGLB, and a cheap virtual
ensemble vSGLB) and splits predictive variance into two parts: knowledge (epistemic) = variance of the
member means, data (aleatoric) = mean of the member sigmas. A member gets a sigma because it trains a
second output head on the Normal negative log-likelihood. There is no post-hoc calibration anywhere in
the paper. It scores uncertainty with PRR (prediction-rejection ratio, 100 = oracle, 0 = random) for
error detection and AUC-ROC for out-of-domain detection. 8 classification and 10 UCI regression sets.
No chemistry, no neural nets. Random forest appears only in Appendix C.

**The paper's own two headline results.**
1. For **error detection the ensembles give almost nothing**: the SGB ensemble PRR equals the single
   model's on most sets (Adult 72 vs 72, Kick 44 vs 44, Power 31 vs 30). vSGLB is worse than the true
   ensembles. The paper's reason: a GBDT is already an additive ensemble.
2. For **out-of-domain detection the knowledge term is decisive**: AUC 89-100 against ~50 for total
   uncertainty (Adult KU 89 / TU 52, Kick KU 98 / TU 45, Energy KU 100 / TU 67).
3. Knowledge uncertainty **alone** detects errors much worse than total: Adult 49 vs 72, Kick 34 vs 44,
   Energy 36 vs ~74, Yacht 74 vs 88.

**Our method on the paper's ruler** (`uq_std` = std across the 1000 RF trees, augmented_cv unless noted):

| arm | n | PRR | spearman(uq_std, abs err) |
|---|---|---|---|
| internal_cv | 397 | 51.4 | +0.370 |
| ext_->_temp | 120 | 46.7 | +0.263 |
| ext_->_internal | 397 | 46.1 | +0.334 |
| augmented_cv | 397 | 44.6 | +0.315 |
| internal_temp | 120 | 33.2 | +0.258 |
| augmented_temp | 120 | 28.9 | +0.070 |

CAUTION on provenance: a first pass of this table (PRR 19-35) was WRONG. The rejection curve kept the
MOST uncertain points instead of dropping them. `scratchpad/uqlib.py:prr` now self-tests
(oracle -> 100.0, random -> -2.0, anti-oracle -> -192.8). Use the corrected row values above.

**The diagnosis.** Our PRR of 29-51 sits inside the paper's TOTAL-uncertainty band, not below it: the
paper reports Power 30, Kick 44, Adult 72, Energy ~74, Yacht 88 for total uncertainty. So our
knowledge-only `uq_std` already ranks errors like a normal total-uncertainty estimate. An sklearn RF
leaf returns a mean and never a sigma, so we still hold no aleatoric term — but the cost of that gap is
smaller than the paper's knowledge-vs-total split implies for GBDT.

**What we have that the paper does not**: post-hoc calibration (`recal_a`/`recal_b` -> expected error in
label units), split conformal (`conf_conformal`), and leave-one-fold-out calibration against leakage.
CAUTION, measured: calibration wins **nothing** on PRR. `rank(conf_recal)` equals `rank(-uq_std)` at
spearman +0.995 to +1.000, because `exp(-clip(a+b*s,0)/rmse)` is monotone in `s` when `b > 0`. The
calibration buys the unit and the 0-1 webapp number, not the ranking.

**Over-dispersion, not under-dispersion.** `uq_std` mean / abs-residual mean = 1.31 to 1.72 across the
arms, and `recal_b` = 0.679 < 1. The forest spread over-states the error by about 1.5x. The
`calibrate_confidence_params` docstring in `~/Scripts/ML_Reg.py` says "under-dispersed" — wrong for this
endpoint.

**The one idea worth taking: an aleatoric term.** Not the CatBoost machinery, which the paper itself
shows is flat for error detection, and which would mean swapping the champion model. Candidates:
LightGBM with a Normal NLL objective beside the RF, or a measured assay-noise term.
**Tested the measured route and it is weak**: `chromlogd_R2` (the chromatographic fit quality, already
in the CDD pull) is near-saturated — median 0.997, 5th percentile 0.981. spearman(R2, abs err) = +0.008
overall, +0.048 after the tree spread is removed. The signal lives only in the tail: the **17 compounds
with R2 < 0.98 carry RMSE 0.766 against 0.529 for the other 380**. So R2 is a useful flag on 4% of the
set, not a rank signal across it.

**Free win we are not taking.** `uq_std` is the statistic the paper shows is best for out-of-domain
detection (AUC 89-100). We already compute it and we only use it for error ranking, its weaker job. The
chromlogd transfer arm and the temporal arm are both covariate-shift problems where we flagged
"scaffold novelty not measured". Use `uq_std` as the applicability-domain gate there.

---

## ★ RESULT — UQ task 1: the applicability-domain gate (2026-12-01)

*Scripts in the session scratchpad: `task1_domain_gate.py`, `task1b_gate_gain.py`, `task1c_temporal.py`,
`task1d_distconf.py`, `task1e_fit2feat.py`, `task1f_validate.py`, helpers in `uqlib.py`.
All on `output/results/20261201_chromlogd_rf/chromlogd.pkl`. No model was refitted for task 1.*

**The paper's premise failed. A different term from the same analysis paid off.**

**1. `uq_std` is NOT an applicability-domain detector for us.** Malinin reports AUC 89-100 for the
knowledge term against out-of-domain inputs. We measure AUC 0.75-0.81 on the CV arm (against the top
quartile of nearest-neighbour Tanimoto distance) and **0.43-0.63 on the temporal arm** — the one that
mimics deployment. The paper's OOD sets are rows of a *different dataset* injected into the test set.
Our far compounds are still drug-like molecules in the same assay. The task is not the same task, so
the 89-100 does not carry over. Do not quote it as a target.

**2. The temporal split carries NO scaffold novelty.** This closes the caveat left open on 2026-12-01.
Median nearest-neighbour distance from the temporal test to its training block = **0.187**; median
internal-to-internal distance on a random CV split = **0.186**. They are the same. The temporal drop
(R²det 0.638 -> 0.448) is therefore NOT explained by new chemistry. The remaining candidates are the
smaller training block (277 internal rows against 397) and a label-distribution shift. Stop attributing
it to novelty.

**3. Conditional augmentation is real but too small to ship.** Distance to the public block (`d_pub`)
orders the benefit of the public rows cleanly on the CV arm:

| band | n | mean d_pub | RMSE internal -> augmented | R²det internal -> augmented |
|---|---|---|---|---|
| Q1 near pub | 100 | 0.686 | 0.497 -> 0.450 (+9.5%) | +0.613 -> +0.683 |
| Q2 | 99 | 0.726 | 0.430 -> 0.387 (+10.0%) | +0.720 -> +0.773 |
| Q3 | 99 | 0.755 | 0.589 -> 0.582 (+1.3%) | +0.519 -> +0.531 |
| Q4 far pub | 99 | 0.782 | 0.676 -> **0.695 (-2.8%)** | +0.473 -> +0.443 |

The public block helps near its own manifold and hurts away from it, exactly as predicted. But routing
by a `d_pub` threshold lifts the pooled score only **0.638 -> 0.646** (flat for every threshold from q60
to q90), and on the temporal test only **0.448 -> 0.455**. Both are inside fold noise. A linear blend
by distance gives 0.637 — nothing. **Verdict: do not gate the augmentation.**

**4. ★ THE WIN — add `d_pub` as a second term in the confidence.** `d_pub` is an error signal that the
tree spread does not carry: spearman(`uq_std`, `d_pub`) = **+0.128**, so the two are nearly independent.
Extending the existing fit from `|err| ~ a + b*uq_std` to `|err| ~ a + b*uq_std + c*d_pub` improves
every measure, leave-one-fold-out on the CV arm:

| sigma estimator | PRR | spearman | RMSE @45% | @60% | @75% |
|---|---|---|---|---|---|
| current, linear(uq_std) | 41.8 | +0.294 | 0.407 | 0.444 | 0.489 |
| **NEW, linear(uq_std, d_pub)** | **48.1** | **+0.334** | **0.373** | **0.420** | **0.460** |
| gamma-boosted(uq_std, d_pub) | 42.4 | +0.255 | 0.428 | 0.435 | 0.480 |

**Validated out of sample.** Fit on the 277 CV rows that exclude every temporal test compound, then
applied unchanged (`|err| = -1.627 + 0.652*uq_std + 2.253*d_pub`, rmse_cv 0.544):

| arm | PRR 1-term -> 2-term | RMSE @45% 1-term -> 2-term |
|---|---|---|
| augmented_temp | 28.9 -> **42.5** | 0.569 -> **0.522** |
| internal_temp | 33.2 -> **36.2** | 0.510 -> **0.502** |

On the augmented temporal arm `d_pub` ALONE scores PRR 44.3 against `uq_std`'s 28.9. When the training
set is mostly public, distance to it beats tree spread.

CAUTION on the threshold: the 2-term sigma has a large negative intercept, so the `conf_recal >= 0.5`
cutoff becomes far stricter (6/120 and 17/120 pass on the temporal arms, against 6 and 30 before).
Re-tune `webapp.confidence_split` with the term, or the webapp will look broken.

CAUTION on `d_train`: distance to the INTERNAL training block is **anti-correlated** with error on the
temporal arms (spearman -0.199 and -0.282, PRR -12.9 and -20.0). Do not add it. Only `d_pub` works.

**Deploy cost.** `deploy_endpoint` would carry the packed public fingerprint bits (4,199 x 2048 bits,
about 1.1 MB) plus one coefficient `recal_c`. `d_pub` is one matmul per query compound.

---

## ★ RESULT — UQ task 2: the aleatoric term (2026-12-01)

*Scripts: `task2_variance_model.py` (LOFO variance models), `task2b_weighting.py` (25 RF refits,
background, exit 0). Baseline reproduced the pickle exactly: R²det +0.6376 against the stored 0.638.*

**Verdict: no gain. Do not build the aleatoric head.**

**1. A learned variance model ties the linear fit.** LightGBM with `objective='gamma'` on residual² is
the Normal negative-log-likelihood fit for sigma², so it is the no-CatBoost equivalent of the paper's
second output head. Leave-one-fold-out on the augmented CV arm (baseline RMSE 0.541):

| sigma estimator | PRR | spearman | RMSE on the 45% most confident |
|---|---|---|---|
| current: clip(recal_a + recal_b*uq_std, 0) | 44.6 | +0.315 | **0.406** |
| gamma(H237 + uq_std) | 44.9 | +0.332 | 0.408 |
| gamma(H237 only) | 41.6 | +0.333 | 0.411 |
| gamma(uq_std only) | 39.2 | +0.202 | 0.416 |

At 397 internal compounds the linear fit is already at the ceiling. Extra capacity buys nothing. Note
that the structure-only model (H237, no tree spread) reaches PRR 41.6 on its own and correlates only
+0.541 with `uq_std` — so a second signal does exist in the descriptors, but at this n it is noise.
The same lesson repeats in task 1: the gamma-boosted 2-term fit lost to the plain linear 2-term fit.

**2. Noise weighting does not move R²det.** Five schemes, same folds, same champion RF, same test rows:

| training weight | R²det | RMSE | rows kept |
|---|---|---|---|
| none (current) | +0.6376 | 0.5414 | 4596 |
| **drop assay R2 < 0.98** | **+0.6446** | 0.5361 | 4579 |
| learned 1/sigma² | +0.6387 | 0.5406 | 4596 |
| public x0.5 | +0.6358 | 0.5428 | 4596 |
| assay 1/(1-R2) | +0.6190 | 0.5551 | 4596 |

Every result sits within fold noise of the baseline except `assay 1/(1-R2)`, which **hurts** by 0.019 —
the reciprocal over-weights a saturated metric (median R2 0.997), so a handful of rows dominate the
fit. Dropping the 17 bad-fit compounds from TRAINING, while still scoring on all 397, gains **+0.007**.
That is the measured price of the "keep all 397" decision of 2026-12-01: about nothing. Leave it.

**Reconciliation.** The 2026-12-01 review predicted an aleatoric term would pay, from the paper's
knowledge-vs-total PRR split (Adult 49 vs 72, Kick 34 vs 44). That prediction was built on our WRONG
PRR numbers. With the corrected PRR our `uq_std` already scores like a total-uncertainty estimate, so
there was less headroom than the review claimed. The measurement confirms it: no headroom.

**What DID pay** was the other half of the same analysis — `d_pub` in the confidence (task 1, above).
Domain distance, not label noise, is the missing input.

---

## UQ follow-up — distance to TRAINING as the confidence term (2026-12-01)

*Cell `473d1a16` of `vignettes/Bioavailability_preds.ipynb` ("Confidence on augmented temporal split"),
plus `fn.nn_tanimoto_dist` and `fn.fold_nn_dist` added to `python/functions.py`. Verified headless for
all 4 ARM x REF combinations before the cell was applied.*

**It works on the metric, but the coefficient has the wrong sign. Do not deploy it.**

The fit on the augmented CV arm, with the temporal test compounds removed:

```
|err| = -0.022 +0.786*uq_std -0.197*d_train      <- NEGATIVE on distance
|err| = -1.627 +0.652*uq_std +2.253*d_pub        <- positive, physically sensible
```

A negative distance coefficient says "further from the training set, SMALLER expected error". That is
the opposite of an applicability domain. It would hand high confidence to novel chemistry. The effect
is real in this data but it is a confound: the compounds far from the old internal block are the newer
series, and their chromlogd measurements are the more consistent ones.

**★ RECONCILED 2026-12-02 — the sign flips once `d_pub` joins the fit.** The two lines above are
SEPARATE single-distance fits. The deployed calibration fits both distances together on the full
augmented CV arm (no temporal removal), and `d_train` then comes out slightly POSITIVE:

```
|err| = -1.3715 +0.6158*uq_std +1.8789*d_pub +0.0762*d_train      chromlogd, n=397
|err| = -1.1934 +0.4698*uq_std              +9.5351*d_train       epsa, n=397 (no public block)
```

`d_pub` absorbs the confound. Once it is in the model, `d_train` carries almost nothing for chromlogd
(+0.08 against `d_pub`'s +1.88) and does no harm. For ePSA there is no public block, so `d_train`
stands alone and is strongly positive. The "do not deploy it" verdict applied to `d_train` ALONE on
chromlogd; it does not apply to the joint fit. See the deployment section dated 2026-12-02.

Applied unchanged to the 120 held-out temporal compounds, spearman(confidence, |residual|):

| arm | 1-term (uq_std) | + d_train | + d_pub |
|---|---|---|---|
| augmented_temp | -0.070 | -0.126 | **-0.237** |
| internal_temp | -0.258 | **-0.287** | -0.273 |

PRR tells the same story: augmented_temp 28.9 -> 34.6 (d_train) -> **42.5** (d_pub);
internal_temp 33.2 -> **39.4** (d_train) -> 36.2 (d_pub). `d_train` beats `d_pub` ONLY on
internal_temp, the arm whose training set holds no public rows at all. Where the training set is mostly
public, `d_pub` wins by a wide margin.

CAUTION on the plot cut: temporal confidences sit far lower than CV confidences. At the CV panel's
`CSPLIT = 0.6`, only **1 of 120** temporal points lands on the confident side (RMSE 0.051, meaningless).
The cell defaults to **0.45**, which puts 26-50 points there. Do not reuse 0.6 on a temporal panel.

**Standing recommendation unchanged**: ship `d_pub`, not `d_train`.

---

## UQ follow-up 2 — the 4-way ablation and the assay-R2 filter (2026-12-01)

*Cell `473d1a16` now draws 4 panels: `uq_std alone`, `+ d_pub`, `+ d_train`, `+ both`, with a `MINR2`
knob. Verified headless for 2 arms x 2 filter settings before it was applied.*

**The rule: the distance term must point at whatever dominates the training set.**

spearman(confidence, |residual|) / PRR on the 120 held-out temporal compounds:

| arm | train block | uq_std alone | + d_pub | + d_train | + both |
|---|---|---|---|---|---|
| augmented_temp | 277 internal + **4,199 public** | -0.070 / 28.9 | **-0.237 / 42.5** | -0.126 / 34.6 | -0.232 / 42.0 |
| internal_temp | **277 internal** only | -0.258 / 33.2 | -0.273 / 36.2 | **-0.287 / 39.4** | -0.269 / 35.5 |

`d_pub` wins where the training set is 94% public. `d_train` wins where it holds no public row at all.
**`+ both` never wins** — it always lands between the two singles, because the two distances overlap
and the third parameter costs more than it earns at 277 calibration rows. Use one distance, chosen by
which block trained the model.

**The assay-R2 filter improves every variant.** Dropping `chromlogd_R2 < 0.98` takes the test set from
120 to 113 and the calibration rows from 277 to 267:

| arm / variant | rho, all | rho, R2>=0.98 | PRR, all | PRR, R2>=0.98 |
|---|---|---|---|---|
| augmented_temp, uq_std alone | -0.070 | **-0.109** | 28.9 | **32.5** |
| augmented_temp, + d_pub | -0.237 | **-0.257** | 42.5 | **43.9** |
| internal_temp, uq_std alone | -0.258 | **-0.324** | 33.2 | **37.6** |
| internal_temp, + d_train | -0.287 | **-0.336** | 39.4 | **41.2** |

CAUTION on reading it: the filter removes noisy LABELS from the evaluation, so the confidence looks
better without the model being better. It confirms that those 7 residuals are assay noise, not model
error. It is a diagnostic, not an improvement. The training-side version of the same filter was
measured separately and gains only **+0.007 R²det** (see UQ task 2).

---

## UQ follow-up 3 — the 0.5 cut was hiding the result (2026-12-01)

*`scratchpad/adjudicate.py`, 2000x bootstrap. Cell `473d1a16` now cuts by COVER, not by an absolute
confidence, so every panel holds the same number of compounds.*

**The panel at `CSPLIT = 0.5` cannot compare the variants.** It put a different count on each confident
side — 6, 6, 11 and 3 of 120 — because the 4 confidences live on different scales. The RMSE boxes were
therefore comparing different sample sizes at n<=11. At that tip `uq_std alone` does read better
(0.494 against d_pub's 0.530), and the bootstrap says that gap is a coin flip: d_pub wins it **31%** of
the time.

**At matched coverage `uq_std alone` is last at every depth.** RMSE of the most-confident k%,
augmented_temp, n=120:

| coverage | uq_std alone | + d_pub | + d_train | + both |
|---|---|---|---|---|
| top 5% (n=6) | **0.494** | 0.530 | 0.651 | 0.530 |
| top 10% (n=12) | 0.558 | 0.509 | 0.522 | **0.477** |
| top 20% (n=24) | 0.595 | 0.478 | 0.494 | **0.471** |
| top 30% (n=36) | 0.579 | **0.523** | 0.565 | 0.518 |
| top 45% (n=54) | 0.569 | **0.522** | 0.543 | 0.525 |
| top 75% (n=90) | 0.601 | 0.562 | 0.595 | **0.561** |

Bootstrap, probability of beating `uq_std alone`: `+ d_pub` wins **31%** at top 5%, **96%** at top 20%
(median gap -0.100), **96%** at top 45% (-0.053). Whole-sample, no threshold: rho -0.070 (**p=0.45**,
no evidence) for `uq_std alone` against -0.237 (**p=0.0091**) for `+ d_pub`; PRR 28.9 against 42.5.

**Correction to follow-up 2**: that entry said `+ both` never wins. That held for rho and PRR only. At
matched coverage `+ both` ties `+ d_pub` and edges it at 10%, 20% and 75%. The two are equivalent; the
single `d_pub` term is still preferred, for one fewer parameter on 277 calibration rows.

CAUTION for the webapp: the 4 confidences do not share a scale, so one fixed `confidence_split` cannot
serve them. A cut chosen by coverage is the only fair comparison between calibration variants.

---

## UQ follow-up 4 — parity cell, and what `d_train` actually measures (2026-12-01)

**New cell `f369027b`**, inserted after `473d1a16`: parity of the same arm, two panels
(`uq_std alone`, `uq_std + both`), every point in terracotta with the confident ones over-plotted in
azure. It reuses `te`, `TERMS`, `COVER` and `CSPLIT` from the cell above, and takes its cut by the same
rule, so the two figures always agree. The legend carries n and RMSE of each side. Verified by
exec'ing both live cells back to back.

At `CSPLIT = 0.5` the highlighted group is only 3-5 of 113 compounds. At `CSPLIT = None` (COVER 0.20)
both panels highlight 23, and the split reads **uq_std alone 0.561 against uq_std + both 0.481**.

**`d_train` is NOT internal-only.** It is the distance to whatever trained that arm:

| ARM | reference block for `d_train` | n |
|---|---|---|
| augmented_temp | internal-old **+ public** | 4,476 |
| internal_temp | internal-old only | 277 |

The CV side matches: `fn.fold_nn_dist(bits, data.fold_ids_aug)` with no `ref_ids` uses each fold's own
training rows, public included.

CAUTION on reading it: on the augmented arm the internal block sets the value anyway. Median
`d_train(internal + public)` = **0.202**, median `d_train(internal only)` = **0.202** — identical,
because an internal neighbour sits at median 0.187 while the nearest public one sits at 0.770. So
`d_train` is in practice "distance to the nearest internal training compound" on both arms. That is
exactly why `d_train` and `d_pub` carry different information: `d_pub` sees only the far public
manifold, `d_train` is governed by the near internal neighbours.

---

## ★ UQ follow-up 5 — R²det on a confidence subset needs sd(y) beside it (2026-12-01)

*Cell `f369027b` legend now carries n, RMSE, R², R²det and sd(y) per group, via the new
`fn.parity_group_label`. Measured with `scratchpad/check_r2_subsets.py`, augmented_temp, MINR2 0.98,
n=113, full-set label sd 0.888.*

**R²det is NOT comparable between the two groups on its own.** `R²det = 1 - MSE/var(y)`, so selecting
a subset changes the denominator as well as the numerator. The effect is large here:

| variant / group | n | RMSE | R² | R²det | sd(y) |
|---|---|---|---|---|---|
| uq_std alone / below cut | 90 | 0.689 | 0.49 | 0.42 | 0.91 |
| uq_std alone / **above** cut | 23 | **0.561** | 0.42 | **0.24** | **0.66** |
| uq_std + both / below cut | 103 | 0.677 | 0.41 | 0.38 | 0.87 |
| uq_std + both / **above** cut | 10 | **0.520** | **0.69** | **0.66** | 0.94 |

For `uq_std alone` the two metrics tell OPPOSITE stories: RMSE improves 0.689 -> 0.561 while R²det
collapses 0.42 -> 0.24. Check: 1 - 0.561²/0.643² = 0.239. The whole move is the denominator.

**★ The finding this exposes.** `uq_std alone` partly selects on the LABEL, not on the error. RF tree
spread is smallest near the middle of the label range, because every tree shrinks toward the training
mean there, so "confident" comes to mean "mid-range chromlogd". Its confident group has sd(y) 0.66
against the full set's 0.89 — a narrow mid band, not a representative slice.

`uq_std + both` does not do this: its confident group holds sd(y) 0.94 at cut 0.45 and 0.70 at COVER
0.20, both close to or above the full-set spread. It selects on error, not on label position. **This is
a second, independent argument for the distance term**, separate from the PRR and rho evidence.

Rule: never show R²det for a selected subset without sd(y) next to it. `fn.parity_group_label` now
enforces that pairing, and its docstring says why.

---

## ★ RESULT — `conf_dist` beats all 4 stored confidence variants on the CV arm (2026-12-01)

*Cells `6082db90` (5 panels) and `77c4e1f7` (endpoints x 2 confidences) now carry `conf_dist`, built by
the new `fn.conf_with_distance`. Leave-one-fold-out verified: each fold's confidence reproduces exactly
a fit made on the other folds only.*

`conf_dist` fits `|residual| ~ a + b*uq_std + c*d_pub + d*d_train` and squashes it with
`exp(-clip(sigma,0)/rmse)`, the same form as `conf_recal`, so the panels compare like with like.
chromlogd, augmented_cv, n=397, overall RMSE 0.541:

| variant | spearman | PRR | RMSE on the 45% most confident |
|---|---|---|---|
| conf_labelstd | -0.312 | 44.8 | 0.417 |
| conf_rmse | -0.318 | 45.1 | 0.406 |
| conf_recal (the deployed one) | -0.297 | 42.3 | 0.406 |
| conf_conformal | -0.313 | 44.2 | 0.414 |
| **conf_dist** | **-0.329** | **48.7** | **0.373** |

It wins on all three measures. Against the deployed `conf_recal`: PRR 42.3 -> 48.7, and the confident
45% drops from RMSE 0.406 to **0.373**, a 8% cut on 179 compounds. This is on the CV arm, where the
earlier temporal-arm evidence (PRR 28.9 -> 42.5) already pointed the same way.

**`fn.conf_with_distance`** handles both calibration regimes, mirroring `OUTPUT.assess_predictions`: a
CV arm (`fold_ids`) calibrates leave-one-fold-out like `ML_Reg.apply_confidences_lofo`; a single-block
arm (`train_ids` + `cal_df`) calibrates on the CV arm with its own test compounds removed.

CAUTION: cell `77c4e1f7` builds `conf_dist` only for `data.k`, the endpoint whose features `data.d`
currently holds. Any other endpoint shows "conf_dist not available". Rebuild `data` for that endpoint
to fill it.

**Standing recommendation, now on two arms**: fold the distance term into `ML_Reg` and deploy it. The
open items are unchanged — the `ML_Reg.py` edit sits outside this repo and needs the user's word, and
`webapp.confidence_split` must be re-tuned because `conf_dist` does not share `conf_recal`'s scale.

---

## UQ follow-up 6 — `conf_dist` IS `uq_std + both`, and the CV ablation (2026-12-01)

**Equivalence proved, not asserted.** `fn.conf_with_distance` defaults to `terms=('d_pub', 'd_train')`,
so `conf_dist` is the same estimator as `uq_std + both` in cell `473d1a16`. Checked against a
hand-rolled leave-one-fold-out fit of `|resid| ~ a + b*uq_std + c*d_pub + d*d_train`: **max absolute
difference 0.00e+00**, bit-identical. Cells `6082db90` and `77c4e1f7` now carry a `DTERMS` knob and
name the terms in the panel title, so the two figures use one vocabulary.

**Sanity check that fell out**: the helper with `terms=()` reproduces the deployed `conf_recal` exactly
(rho -0.297, PRR 42.3, RMSE@45% 0.406 for both). So `conf_dist` is `conf_recal` plus distance, with
nothing else changed. That rules out the gain coming from a different fitting routine.

**The CV-arm ablation now matches the temporal one.** chromlogd, augmented_cv, n=397, RMSE 0.541:

| variant | spearman | PRR | RMSE@45% |
|---|---|---|---|
| uq_std alone (= conf_recal) | -0.297 | 42.3 | 0.406 |
| **uq_std + d_pub** | **-0.339** | **48.7** | **0.356** |
| uq_std + d_train | -0.309 | 44.0 | 0.399 |
| uq_std + both | -0.329 | 48.7 | 0.373 |

★ **`d_pub` alone beats `both` on this arm too** (RMSE@45% 0.356 against 0.373), the same ranking the
temporal arm gave. Two independent arms now agree: **ship the single `d_pub` term**. `d_train` adds a
third parameter and takes the result backwards.

---

## ★ UQ follow-up 7 — the parity cells take conf_dist, and it is strictly better (2026-12-01)

Cells `0f94124e` (modelling space) and `9436caf4` (raw assay units) now build their frame with
`fn.conf_with_distance(..., fold_ids=folds, terms=DTERMS)` instead of reading the stored pred_df, so
`SEL_CONF` accepts `conf_dist` beside the four stored variants. They reuse `bits`, `folds` and
`DTERMS` from cell `6082db90`, the way they already reuse `K` and `ARM`.

CAUTION, the bug this fixes: setting `SEL_CONF = 'conf_dist'` on the old cells raised a KeyError. Line
`pdf = output.metrics_results[K][ARM + '_preddf']` re-read the STORED frame, which carries only the 4
pickled conf_* columns. The local `pdf` from cell `6082db90` was overwritten before it could be used.

**At the same cutoff, `conf_dist` dominates `conf_recal` on every axis.** chromlogd, augmented_cv,
`SEL_CTF = 0.5`, full set n=397 at RMSE 0.541:

| confidence | n selected | RMSE | R²det | sd(y) |
|---|---|---|---|---|
| conf_recal | 177 | 0.405 | 0.646 | 0.682 |
| **conf_dist** | **184** | **0.371** | **0.717** | **0.699** |

It keeps MORE compounds (184 against 177) at LOWER error (-8.4%) and HIGHER R²det. Note sd(y) rises
too (0.699 against 0.682), so unlike the `uq_std alone` case in follow-up 5 there is no range-restriction
caveat here — the R²det gain is real, not a denominator artefact.

---

## ★★ UQ follow-up 8 — a FIXED conf cutoff does not transfer; use COVERAGE (2026-12-01)

*Cell `b5631bbc` ("Assess confidence threhold"). Development rows = the augmented CV arm minus every
compound of the temporal test (n=277, RMSE 0.544). Validation = the temporal test (n=120, RMSE 0.669),
scored with the dev calibration through `fn.conf_with_distance(..., train_ids=..., cal_df=dev)`.*

**What 0.5 means.** `conf = exp(-sigma/rmse_cv)`, so a cutoff IS a promise in error units:
`expected |err| <= -ln(cut) * rmse_cv`. At rmse_cv 0.544: **0.50 promises 0.377** (0.69 x rmse_cv),
0.60 promises 0.278, 0.40 promises 0.499. So 0.5 is not an arbitrary round number — it is "expected
error at most 69% of this endpoint's typical error", a definition that carries across endpoints.

**But the promise breaks on the held-out block, and coverage collapses.**

| cut | promise | dev kept | dev RMSE | val kept | val RMSE |
|---|---|---|---|---|---|
| 0.35 | 0.571 | 90% | 0.491 | 46% | 0.529 |
| 0.40 | 0.499 | 78% | 0.484 | 28% | 0.522 |
| 0.45 | 0.435 | 59% | 0.400 | 10% | 0.477 |
| **0.50** | **0.377** | **46%** | **0.382** | **2.5%** | 0.725 |
| 0.60 | 0.278 | 19% | 0.371 | 0.8% | 0.992 |

On dev the promise holds (0.50 promises 0.377, delivers 0.382). On val it holds only at 0.35. At 0.50
the cutoff keeps **3 of 120 compounds**. A fixed absolute cutoff is unusable on a new batch.

**This is the confidence working, not failing.** The inputs shift and `conf_dist` follows them:

| set | uq_std | d_pub | conf_dist | mean abs err |
|---|---|---|---|---|
| dev (CV minus test) | 0.592 | 0.728 | 0.498 | 0.398 |
| val (temporal test) | **0.730** | 0.760 | **0.362** | **0.536** |

Mean confidence falls 27% while mean error rises 35%. The estimator correctly reports that the whole
temporal block is harder. **A collapse in mean confidence on a new batch is itself the out-of-domain
alarm** — the signal we failed to get from `uq_std` alone in follow-up 1.

**★ The rule to adopt: select by COVERAGE, not by a fixed confidence value.** Top 20% of each set:

| set | cut that gives 20% | n | RMSE kept | RMSE all | gain |
|---|---|---|---|---|---|
| dev | 0.596 | 56 | 0.368 | 0.544 | **-32%** |
| val | 0.422 | 24 | 0.471 | 0.669 | **-30%** |

Coverage transfers almost perfectly (-32% against -30%); an absolute cutoff does not. Keep the absolute
cutoff only as a triage PROMISE, and re-derive it per batch. `webapp.confidence_split = 0.5` should
therefore become a coverage target, or be re-fitted on the arm that matches deployment.

---

## ★ RESULT — MINR2 = 0.99 does NOT improve chromlogd predictions (2026-12-01)

*`scratchpad/minr2_study.py`, 18 RF fits, champion settings, `data.fold_ids_aug` and the same temporal
split as the pickle. Baseline reproduced exactly: augmented_cv R²det 0.6376, augmented_temp 0.4484.
Results in `scratchpad/minr2_results.csv`. Public rows carry no chromlogd assay R2 and are never
filtered.*

The design separates the two effects that a single `MINR2` knob confounds — a cleaner TRAINING set
(a genuinely better model) and a cleaner TEST set (a cleaner yardstick, same model).

**Effect of filtering TRAINING rows** (test set held fixed, so the rows are comparable):

| split | test n | train R2>=0 | train R2>=0.98 | train R2>=0.99 |
|---|---|---|---|---|
| augmented_cv | 397 | 0.6376 | **0.6446** (+0.007) | **0.6322** (-0.005) |
| augmented_temp | 120 | 0.4484 | **0.4415** (-0.007) | **0.4619** (+0.014) |

**The two splits disagree in SIGN, for both thresholds.** 0.98 helps CV and hurts temporal; 0.99 hurts
CV and helps temporal. Every effect is within +/-0.014 R²det. A real improvement moves both splits the
same way. This one does not, so it is fold noise, not signal.

Mechanism: 0.99 drops **71 of 397** internal compounds (17.9%), against 17 (4.3%) at 0.98. The internal
block is what sets the chromlogd scale — the 4,199 public shake-flask rows cannot replace it — so the
training signal lost roughly cancels the label noise removed.

**Effect of filtering TEST rows** (same model, cleaner yardstick):

| split | tested on all | tested on R2>=0.99 | RMSE change |
|---|---|---|---|
| augmented_cv | 0.5414 | 0.5208 | **-3.8%** |
| augmented_temp | 0.6690 | 0.6460 | **-3.4%** |

R²det barely moves (0.6376 -> 0.6424; 0.4484 -> 0.4499) because sd(y) falls too. So the low-R2
compounds do carry about 4% more error, consistently on both splits — but that is assay noise in the
reference value, not something a better model can fix. Do not quote a test-filtered RMSE as an
improvement.

**Verdict: keep all 397 and keep `MINR2 = 0` for modelling.** The 2026-12-01 decision stands. `MINR2`
stays useful as a DIAGNOSTIC knob in the notebook cells — it shows how much of the residual is assay
noise — but it is not a lever on predictive power.

---

## ★ NEW ENDPOINT — `epsa`, and the TPSA baseline it must beat (2026-12-01)

**Data.** `epsa_EPSA Result` is already in the CDD snapshot `data/20261201_all_adme.csv`:
**397 internal compounds** carry a value (the same count as chromlogd), 395 of them match an H237
feature row. Range **58.1 - 191.0**, mean 99.7, **sd 25.2**. Other epsa columns in the pull:
`epsa_Retention Time`, `epsa_run_date`, `epsa_Date`.

**★ TPSA is ALREADY inside H237 — twice. Do not add it.**

| column | what it is | range |
|---|---|---|
| `TPSA` | the raw RDKit descriptor | 0.0 - 702.0 |
| `DS_TPSA` | the descriptastorus CDF-normalised copy | 0.006 - 1.000 |

`spearman(TPSA, DS_TPSA) = 1.000000` exactly — a pure monotone rescale. A random forest splits on
rank, so the two carry **identical** information to the model, and a third copy would add nothing. Any
gain from "adding TPSA" would have to come from somewhere else.

**★ The baseline any epsa model must beat.** One straight line from the free computed descriptor:

```
ePSA = 41.3 + 0.551 * TPSA      n=395,  r=0.897,  R2=0.805
residual sd 11.1   against an ePSA sd of 25.2
```

**TPSA alone explains 80.5% of the ePSA variance.** So the ML question is NOT "can we predict ePSA" —
a one-parameter line does that. It is whether a model can capture the remaining ~20%, which is the
conformational / 3D polarity that TPSA cannot see and the only reason to run the assay. Report every
epsa result against R2 0.805, not against zero. CAUTION: that 0.805 is in-sample for the 2 fitted
coefficients; the honest comparator is a cross-validated TPSA-only fit, still to be measured.

**Notebook layout.** Split into two sections. `# 1. ChromLogD` (`e39a0e15`) opens the existing work,
its subsections renumbered `## 1.1` (`c88eb47c`) and `## 1.2` (`40ddf6f0`). `# 2. ePSA predictions`
(`a9274aa2`, the user's own) opens the new one, with `## 2.1` (`57b8f441`) over the TPSA-vs-ePSA plot
in `f0e966e4`. The old `## 3. Visualize all results` markdown and the `aaf6bbf8` bar-summary cell were
removed by the user; restore them from git if the all-arms bar figure is wanted again.

---

## ★★ RESULT — ePSA: simple linear models BEAT the RF (2026-12-01)

*`config/config_epsa.yaml` (new), `scratchpad/epsa_models.py` + `epsa_check.py`. 397 internal
compounds, label sd 25.23 A^2, no public rows. Same 5 InChIKey-grouped folds and the same 277/120
temporal split the pipeline builds. Pipeline RF arms written to
`output/results/20261201_epsa_rf/epsa.pkl`; its internal_cv (RMSE 7.632, R²det 0.908) and internal_temp
(7.900, 0.892) reproduce the harness exactly, so the two agree.*

| features | n_feat | model | cv R²det | cv RMSE | temp R²det | temp RMSE |
|---|---|---|---|---|---|---|
| H237 | 4469 | **RidgeCV** | **0.921** | **7.10** | **0.941** | **5.83** |
| H237 | 4469 | LassoCV | 0.921 | 7.09 | 0.925 | 6.59 |
| H237 | 4469 | PLS-10 | 0.919 | 7.17 | 0.941 | 5.83 |
| H237 | 4469 | RF (champion) | 0.908 | 7.63 | 0.892 | 7.90 |
| DS_ | 200 | RF | 0.906 | 7.73 | 0.895 | 7.80 |
| DS_ | 200 | RidgeCV | 0.850 | 9.75 | 0.911 | 7.18 |
| DS_ | 200 | PLS-10 | 0.638 | 15.16 | 0.862 | 8.92 |
| TPSA | 1 | OLS | 0.801 | 11.23 | 0.795 | 10.88 |
| DS_ | 200 | OLS | 0.467 | 18.39 | **-0.131** | 25.56 |

**1. ePSA is a far easier target than chromlogd** — 0.921 against 0.638. It is a bulk physical property,
close to additive in atom contributions, so a linear model in a rich feature space fits it well.

**2. ★ The RF LOSES.** RidgeCV beats it by 0.013 R²det on CV and 0.049 on the temporal arm, and PLS-10
ties Ridge. Ridge/Lasso/PLS all land at 0.92 on CV. This is the opposite of every other ADME endpoint
in this repo. Do not assume the champion RF transfers to a new endpoint.

**3. The cross-validated TPSA floor is 0.801** (cv) / 0.795 (temporal), confirming the 0.805 in-sample
estimate. The best model's gain over it is **+0.120 R²det, RMSE 11.23 -> 7.10, 37% less error**. So the
model earns its place, but any ePSA result below R²det 0.80 is worse than one free descriptor.

**4. ★ TPSA is fully redundant inside H237.** Removing BOTH copies (`TPSA` and `DS_TPSA`) moves cv R²det
from 0.9206 to **0.9205** — one ten-thousandth. The other 4,467 features reconstruct it, as they must:
TPSA is a deterministic sum of polar-atom contributions and the DS_ block already carries
NumHAcceptors / NumHDonors / NOCount. **Adding TPSA cannot help; it was never missing.**

**5. Regularisation is what matters, not the feature count.** OLS on 200 descriptors collapses
(cv 0.467, temporal **-0.131** — worse than predicting the mean) at p=200 against n=317 training rows.
RidgeCV on the identical features scores 0.850 / 0.911. And fingerprints DO add over descriptors for a
linear model: 0.921 (H237) against 0.850 (DS_ only).

**6. Temporal beats CV for the linear models** (Ridge 0.941 against 0.921). Same signature as chromlogd:
the temporal split carries no scaffold novelty, so the newest block is not harder.

**★ DEPLOYMENT TRADE-OFF, decide before shipping.** Ridge and PLS give **no per-row uncertainty** — no
`uq_std`, so no `conf_recal` and no `conf_dist`. The whole confidence stack built on 2026-12-01 needs
tree variance. Three options: (a) ship RF and pay 0.013-0.049 R²det; (b) ship Ridge for the VALUE and
keep an RF purely as the confidence source — the pattern `webapp.value_model` already uses for chemprop
endpoints, where the config states the confidence always comes from `adme_<ep>_h237`; (c) build a
distance-only confidence, since `d_train` needs no tree variance at all. (b) fits the existing
architecture with no new code path.

**Config notes.** `ENDPOINT_PUBLIC_FILES.epsa: []` makes the frame internal-only, so `pub_ids` is empty
and both `ext_->*` arms are skipped: 4 arms remain and the two augmented ones EQUAL their internal
twins. Read `internal_cv` and `internal_temp` only. `BEST_CHEMPROP_GROUPINGS: {}` — a grouping needs at
least one public task or stage 1 fits a NaN target scaler. `webapp.cutoffs.epsa` is a PLACEHOLDER
(100 A^2, near the median); no triage cutoff is agreed, so the classification columns mean nothing.

---

## ★★ DECISION + RESULT — ePSA ships ridge for the VALUE, RF for the CONFIDENCE (2026-12-01)

*User decision 2026-12-01, option (b) of the trade-off recorded above: mirror what the chemprop
endpoints already do, where `webapp.value_model` picks the value model and the confidence always comes
from `adme_<ep>_h237`. Notebook cells `165d2880` (arms) and `057e187d` (parity), both verified headless.
`fn.conf_with_distance` now computes ONLY the requested `terms`, so an endpoint with no public rows
passes `('d_train',)` and never touches `pub_ids` — it used to crash there.*

**The two arms, ridge against the RF the pipeline scored on the same folds:**

| model / arm | n_test | RMSE (A^2) | R² | R²det |
|---|---|---|---|---|
| **ridge internal_cv** | 397 | **7.098** | 0.921 | **0.921** |
| **ridge internal_temp** | 120 | **5.833** | 0.949 | **0.941** |
| rf internal_cv | 397 | 7.632 | 0.908 | 0.908 |
| rf internal_temp | 120 | 7.900 | 0.893 | 0.892 |

**★ The hybrid confidence works, and better than on chromlogd.** `conf_dist` built from the RF `uq_std`
plus `d_train`, calibrated on the RIDGE residuals, at cutoff 0.5:

| arm | below cut | above cut |
|---|---|---|
| internal_cv | n=75, RMSE **14.29**, R²det 0.48, sd(y) 19.90 | n=322, RMSE **3.82**, R²det **0.98**, sd(y) 25.62 |
| internal_temp | n=39, RMSE 7.54, R²det 0.63, sd(y) 12.60 | n=81, RMSE **4.80**, R²det **0.95**, sd(y) 22.15 |

**81% of compounds pass at 0.5** (against 46% for chromlogd) and their RMSE is **3.8 A^2 against 14.3**
for the rest — a 3.7x separation. CAUTION on reading the R²det: here it is NOT a range-restriction
artefact, the confident group's sd(y) is 25.62 against 19.90 for the rejected one, i.e. it spans MORE
of the label range and still predicts it far better.

**Mechanism worth keeping.** An RF trained on the same data supplies `uq_std`; ridge supplies the
value; the calibration fits `|ridge residual| ~ a + b*uq_std + c*d_train`. The tree spread is a
measure of local data density, so it transfers to another model's error even though the trees are not
the model that predicts. That is why option (b) needs no new code path.

**Imports.** `vignettes/Bioavailability_preds.ipynb` cell `ec32019c` gained `RidgeCV` and
`make_pipeline`; `StandardScaler` was already there.

**FIX 2026-12-01 — section 2 must switch the config first.** The ridge cells read `K`, `params` and
`data`, which section 1 leaves set to **chromlogd**, so the first run of `165d2880` silently scored
chromlogd. New cell `6bd86893` sits directly under the `# 2. ePSA predictions` banner and reassigns
`params` / `output` / `data` / `K` from `config/config_epsa.yaml`, then rebuilds the frame and the
splits. Verified by executing section 2 from a chromlogd starting state: public rows go 4199 -> 0 and
the table returns the epsa numbers above.

CAUTION both ways: the notebook holds ONE `params` / `data` / `K`, so running section 2 clobbers
section 1's state (house rule 6 — reassign the real variable, never build a parallel one). To go back
to chromlogd, re-run the `## params` cell `6de39ab1` and the loader `8742a453`. Nothing on disk is at
risk: `assess_predictions` LOADS an existing pickle rather than recomputing, so the mistaken run
overwrote nothing.

**Cell `057e187d` now shows both views**, one column per arm. **Layout changed 2026-12-08:** the
parity is on TOP and `fn.plot_confidence_panel` (|residual| against `conf_dist`) is BELOW, which
matches the collection panels `825a4676` and `b9f3c320`. The parity no longer colours the confident
points, and it has no legend; the confidence cut is now shown only on the lower panel. The hybrid
confidence ranks the ridge error well on both arms:
**spearman -0.41 (p=2.4e-17) on internal_cv and -0.48 (p=3e-08) on internal_temp** — stronger than
anything measured on chromlogd, where the best was -0.35.

---

## Deploy cells added to the notebook — NOT run (2026-12-01)

*Cell `47efb9b1` under `## 1.3 Deploy to MLTrail` ends section 1; cell `4986b67a` under
`## 2.2 Deploy to MLTrail` ends section 2. Both default to `DRY_RUN = True`. The user runs them; the
assistant did not push.*

```python
DRY_RUN = True   # True fits and calibrates only; False APPENDS a version to the vault
summary = output.deploy_all_endpoints(data, params, endpoints=[K], dry_run=DRY_RUN)
```

**Dry run verified with `OUTPUT.open_vault` monkeypatched to raise.** It never fired, both summaries
returned `model_id=None`, and the mtime of `/data2/MLTrail_vault/registry.json` was identical before
and after. Nothing reached MLTrail.

| endpoint | n_train | sources | cv_rmse | cv_r2 | recal_a | recal_b | label_std |
|---|---|---|---|---|---|---|---|
| chromlogd | 4596 | internal + TDC:Lipophilicity_AstraZeneca | 0.5414 | 0.639 | -0.0076 | 0.6795 | 0.8993 |
| epsa | 397 | internal | 7.6316 | 0.908 | -0.3751 | 0.6564 | 25.195 |

Both reproduce the stored pickles exactly (chromlogd `_calibration` rmse_cv 0.541 / recal_a -0.0076 /
recal_b 0.679; epsa RF internal_cv RMSE 7.632 / R²det 0.908). `recal_b > 0` on both, so neither
confidence is inverted.

**CAUTION 1 — `endpoints=[K]` is load-bearing.** `config_chromlogd.yaml` pins `MLTRAIL_IDS.rf.logd: 21`,
which the LIVE webapp serves. Drop that argument and the deploy appends a new version to logd too.

**CAUTION 2 — both ids are `null`,** so a first push CREATES the entry and prints an id.
**CORRECTED 2026-12-08:** the next deploy does NOT create a second entry. With no pin, `OUTPUT.vault_id`
looks up the newest entry with the same `experiment_name` and appends to it; chromlogd went id48 v1 -> v2
this way. The pin is still worth pasting, because `webapp/app.py` drops an endpoint that has no pin.

**CAUTION 3 — the epsa cell deploys the RF, not ridge.** `deploy_endpoint` hardcodes
`self.make_model(False)`, so it ships the champion RF only. That gives the CONFIDENCE source the
2026-12-01 decision calls for, but leaves the VALUE as RF (R²det 0.908 against ridge's 0.921). A second
consequence: `rmse_cv` 7.6316 is the RF's error, so a confidence squashed by it would be slightly
PESSIMISTIC for ridge predictions (ridge RMSE 7.098). Both are fixed by the same change.

**PROPOSED, not written** — ship ridge as the epsa value, mirroring chemprop's value/confidence split:
1. `deploy_endpoint` gains an optional value model, fitted beside the RF; `rmse_cv` recalibrated on the
   value model's own CV residuals.
2. `MLTRAIL_IDS` gains a `ridge:` block beside `rf:` and `chemprop:`.
3. `webapp.value_model: epsa: ridge`, and `webapp/app.py` learns to load it.
Additive — it reuses the path `value_model` already defines for chemprop. Awaiting the user's go-ahead.

---

## ★ SANITY CHECK — every reported number reproduces (2026-12-02)

*Cells `9c0c2165` (chromlogd) and `21ea594a` (ePSA), "check predictions for augmented cv". Each
re-derives its stored arm from scratch with `ML_Reg.K_fold_by_defined_IDs` on the same id splits, then
contrasts it with a design the pipeline deliberately does NOT use.*

**chromlogd** (augmented_cv):

| row | n_test | rmse | r2 | r2det | rho |
|---|---|---|---|---|---|
| stored pickle | 397 | 0.541 | 0.639 | 0.638 | 0.797 |
| **fresh, same folds** | 397 | **0.541** | **0.639** | **0.638** | **0.797** |
| plain 5-fold, internal only | 397 | 0.546 | 0.633 | 0.631 | 0.794 |
| plain 5-fold, every row | 4596 | 0.671 | 0.686 | **0.677** | 0.818 |

**ePSA** (internal_cv):

| row | n_test | rmse | r2 | r2det | rho |
|---|---|---|---|---|---|
| stored pickle (rf) | 397 | 7.632 | 0.908 | 0.908 | 0.951 |
| **fresh rf, same folds** | 397 | **7.632** | **0.908** | **0.908** | **0.951** |
| fresh ridge, same folds | 397 | 7.098 | 0.921 | 0.921 | 0.964 |
| rf, plain ungrouped 5-fold | 397 | 7.687 | 0.907 | 0.907 | 0.950 |

**1. Reproducible.** Row 2 equals row 1 to every printed digit on both endpoints. Nothing reported in
this wiki since 2026-12-01 depends on a stale pickle.

**2. The InChIKey grouping costs chromlogd ~0.007 and ePSA ~0.001.** Dropping it would read 0.631 for
chromlogd (vs the grouped 0.638 — it goes DOWN, so grouping is not costing accuracy here) and 0.907 for
ePSA against 0.908. Neither set holds many InChIKey twins, so the anti-leakage guard is nearly free.

**3. ★ Scoring public rows inflates chromlogd from 0.638 to 0.677 R²det.** A plain 5-fold over all
4,596 rows puts TDC shake-flask compounds in the TEST set, where the pipeline only ever puts them in
TRAIN. 4,199 of those 4,596 test rows are public and easy. **Never quote an augmented number scored on
anything but the 397 internal compounds.**

**★ BUG FOUND in `/home/gtamo/Scripts/ML_Reg.py:224`** (outside this repo, NOT fixed by the assistant).
`run_K_Fold_Xval_Regression` builds `ID_name = np.array(features_df[[ID]])` with DOUBLE brackets, so it
is shaped (n, 1) and every returned id is a 1-element ndarray, not a string. The returned `pred_df[ID]`
is then unhashable: `.isin()` silently matches almost nothing (it returned 1 row of 397 here), and
`merge` / `groupby` / `nunique` raise `TypeError: unhashable type: numpy.ndarray`. Line 1452 of the
same file already uses the correct form, so this is a slip. `K_fold_by_defined_IDs`, which every
pipeline arm uses, is NOT affected — the stored results are unharmed.
Proposed fix, for the user to run:
`sed -i '224s/np.array(features_df\[\[ID\]\])/features_df[ID].to_numpy()/' /home/gtamo/Scripts/ML_Reg.py`
`predictions[ID] += list(test_ID)` is the only consumer, so flattening is safe for every caller.
**Reconciled 2026-12-02:** the user asked for the naive row to go, so cell `9c0c2165` no longer calls
`run_K_Fold_Xval_Regression` and the `np.ravel` workaround is gone with it. Cell `21ea594a` still calls
it, but reads only `real_y`/`pred_y`, so it never touches the unhashable id column. The findings above
stay — they were measured before the trim. The fix still matters for any other caller.

---

## ★ ROUND-TRIP CHECK — the deployed model re-read from the vault (2026-12-02)

*Cell `8f2a6f4a` follows the chromlogD deploy `47efb9b1`; cell `d2dd5700` follows the ePSA deploy
`4986b67a`. Both were empty cells the user had already left in place. Cell `ec32019c` gained
`from mltrail.backends import align_features` and `from mltrail.featurizers import get_featurizer`.*

**What a round trip is here.** It walks the SERVING path of `webapp/app.py`, not the training path:

1. `output.open_vault(params).details(MID)` -> `joblib.load(model_path)`.
2. `get_featurizer(bundle['features'], params.__dict__)` on `[compound, smiles]` — the H237
   featurizer is vendored in mltrail, so this re-derives the features from SMILES.
3. `align_features(feats, bundle['feature_cols'])`, then `model.predict(X.to_numpy())`.

The notebook built its own features through `DATA._compute_MF` (parallel path). The vault builds them
through mltrail's serial `h237`. The round trip is the only place the two paths meet.

**Three rows.** Row 1 is the stored held-out arm (`augmented_cv` for chromlogd, `internal_cv` for ePSA
— ePSA has no public rows). Rows 2 and 3 are the deployed model on the internal compounds, which it
TRAINED on: row 2 from the vault featurizer, row 3 from the features already in `data.d`.

**How to read it.** Two independent conditions:
- **Rows 2 and 3 must agree to the digit.** They are the same model on the same molecules. A gap means
  the serving featurizer and the training featurizer disagree, or `align_features` mis-ordered a column.
- **Rows 2/3 must sit FAR ABOVE row 1.** They are in-sample, and a 200-tree forest memorises its
  training set. R²det near 0.95+ is expected and proves nothing about accuracy. If they are NOT far
  above row 1, the bundle is broken.

**CAUTION — in-sample is not performance.** Row 1 is the only honest number. Never quote rows 2/3 as
model quality; they are a plumbing check.

**Precondition.** The cells read `summary[0]['model_id'] or params.MLTRAIL_IDS['rf'][K]`, and assert
on `None`. Both ids are still `null`, so the cells only run after a deploy with `DRY_RUN = False`.

**Verified, 2026-12-02.** The serving path was smoked end to end against vault id 21
(`adme_logd_h237`, H237, 4,469 feature columns, 200 trees) with public reference molecules only:
featurize -> align (4,469 cols, float32) -> predict, and `per_tree.mean(0) == predict`. The cell body
was then run verbatim on a synthetic frame: the table returns the 3 named rows, `Xnb` aligns in `rt`
compound order, and rows 2 and 3 DIVERGE when the features are deliberately corrupted — so the check
is falsifiable, not decorative.

**Note on the sklearn warning.** `X.to_numpy()` drops the column names the forest was fitted with, so
sklearn prints `X does not have valid feature names`. That is deliberate: `webapp/app.py` predicts on a
plain array too, and passing names would let sklearn silently re-order a mis-aligned column.

---

## ★★ SHIPPED — the deployed confidence is now uq_std + d_pub + d_train (2026-12-02)

*Config `DEPLOY.confidence_terms`. Touches `python/functions.py`, `OUTPUT.deploy_endpoint`,
`webapp/app.py`, all three configs, `tests/test_deploy.py`. 74 tests pass.*

**The served formula.** `fn.conf_from_terms` is the single implementation; the deploy, the webapp and
the notebook all call it, so they cannot drift.

```
conf = exp(-clip(a + b*uq_std + c*d_pub + d*d_train, 0) / rmse_cv)
```

**Where the reference fingerprints come from.** The user's design: the vault already archives each
model's training set at `/data2/MLTrail_vault/training_sets/<id>/`. The bundle now pins `ref_ids` —
WHICH compounds each distance measures against — and the webapp reads their SMILES back at startup and
re-derives the bits with `fn.morgan_bits`. Pinning the ids matters because `load_training_set` concats
every delta chunk across versions, so the raw archive is a UNION, not the current training block.

`fn.morgan_bits` is verified bit-for-bit identical to the `F*` columns of the H237 featurizer
(radius 2, 2048 bits, `includeChirality=True`), including a chiral case. Cost: 0.36 s for 4,600
molecules, so startup is unaffected.

**The deploy fit is POOLED, not LOFO.** A shipped model carries one set of coefficients, so
`fit_conf_terms` fits all CV rows at once. Measured against the notebook's leave-one-fold-out version:
pearson 0.989 (chromlogd) and 0.979 (epsa), max absolute confidence difference 0.065 / 0.106. The
pooled fit reproduces what the notebook measured.

**Measured on the real CV arms** (`rho` = spearman(confidence, |residual|); more negative is better):

| endpoint | confidence | rho | RMSE@top50% | RMSE@top25% |
|---|---|---|---|---|
| chromlogd | conf_recal (uq_std only) | -0.315 | 0.415 | **0.367** |
| chromlogd | + d_pub + d_train | **-0.355** | **0.379** | 0.383 |
| epsa | conf_recal (uq_std only) | -0.452 | **3.101** | 2.595 |
| epsa | + d_train | **-0.476** | 3.118 | **2.263** |

**CAUTION — the gain is not uniform across coverage.** Ranking improves on both endpoints, and the
half-coverage error drops 9% on chromlogd. But chromlogd's top QUARTER gets slightly WORSE (0.367 ->
0.383), and ePSA's top half is flat. ePSA gains where it matters most, at the top quarter (-13%).

**Three fallbacks, in order.** Distance terms when the bundle carries `conf_terms` AND the reference
bits loaded; else `conf_recal`; else the label-std scale. So every model deployed before today keeps
serving unchanged, including the live `adme_logd_h237` (id 21).

**CAUTION — an incomplete reference block falls back rather than serving.** If the archive is missing
even one pinned compound, `_reference_bits` returns `{}` with a WARN. A shorter reference block would
shift every distance off the plane the calibration was fitted on, and the confidence would be wrong
without saying so.

**A redeploy is required.** `confidence_terms` changes nothing for a model already in the vault; the
coefficients and `ref_ids` are written at deploy time.

**CAUTION — the archive cannot name its own public block.** `Registry.add` runs `_training_subset`,
which keeps only [compound_id, smiles, label] and silently drops every other column. An attempt to
archive `source` alongside them was reverted on 2026-12-02 because mltrail discarded it. This is why
`ref_ids` lives in the BUNDLE: it is the only place the public/training split survives.

---

## ★ DEPLOY STATUS — chromlogd id 48 MISSED the distance terms, epsa id 49 has them (2026-12-02)

*Read back from the live vault, not from the code.*

| id | name | deployed | conf_terms | ref_ids | verdict |
|---|---|---|---|---|---|
| 48 | `adme_chromlogd_h237` | 05:50:06 | **absent** | `{}` | serves uq_std ONLY |
| 49 | `adme_epsa_h237` | 05:55:38 | `['d_train']` | `{d_train: 397}` | correct and complete |

**Why 48 missed them.** Both configs gained `confidence_terms` at 04:23, well before both deploys. But
`params` is a LIVE OBJECT holding an already-parsed YAML dict, and `%autoreload 2` reloads MODULES, not
instances. The chromlogd `params` came from cell `6de39ab1`, run before 04:23, so `params.DEPLOY` had no
`confidence_terms` and `terms` resolved to `[]`. The ePSA section re-runs `PARAMS(...).load_params()` in
its config-switch cell `4e5a772d`, which the user ran after 04:23, so it picked the key up.

**LESSON — after editing a YAML, re-run the params cell before the cell that reads it.** The bundle's
`comment` field records which confidence was actually calibrated, so a deploy can always be audited
without loading the artifact.

**Fix for chromlogd:** re-run cell `6de39ab1`, then the deploy cell with `DRY_RUN = False`. The pin is
still `null`, so `vault_id` resolves `adme_chromlogd_h237` by name to 48 and APPENDS a version — no
duplicate entry.

**ePSA id 49 is not missing `d_pub`.** `BEST_PUBLIC.epsa` is empty, so there is no public block to
measure against and the deploy correctly dropped the term. `uq_std + d_train` is the complete formula
for this endpoint.

**Serving path verified on the real id 49.** `webapp._reference_bits` loaded the archived training set
(397 rows), matched all 397 pinned ids and rebuilt a (397, 2048) bit block, printing
`> epsa: confidence = uq_std + d_train (d_train ref 397)`. The webapp will serve the distance
confidence for ePSA as deployed.

**Both pins are still `null`** in the configs. Paste 48 and 49 into `MLTRAIL_IDS.rf`, or the webapp
drops the endpoint — `_discover_champions` treats an unpinned endpoint as having no confidence source.

---

## ★★ MLTrail API parity on ePSA and chromlogD — values AND confidence now match (2026-12-02)

*`/home/gtamo/MLTrail/tests/test_api_epsa_internal.py` (opt-in, `MLTRAIL_INTERNAL_TESTS=1`) and
`tests/test_api_conf_dist.py` (always on). MLTrail is OUTSIDE this repo; the user authorised the
code, config and test changes there.*

**VALUES: exact.** `POST /models/epsa/predict` against cell `d2dd5700`'s round trip, on the 397
archived internal compounds: 0 nulls, max absolute difference **0.0**, value sd 24.374.

**CONFIDENCE: the gap is closed.** It was real — `mltrail.api.CONFIDENCE_METHODS` had no distance
method, so the hub served plain `conf_recal` while `webapp/app.py` served the distance formula. One
model, two confidences. MLTrail now has `postprocess.morgan_bits` / `nn_tanimoto_dist` / `conf_dist`,
an `api.reference_bits` loader, and `confidence: conf_dist` on both endpoints.

| key | model | terms | max difference, hub vs ADME webapp |
|---|---|---|---|
| epsa | id49 v1 | `d_train` | 5.6e-17 |
| chromlogd | id48 **v2** | `d_pub + d_train` | 1.1e-16 |

**chromlogd id48 v2** — the user re-ran the params cell and redeployed at 07:33, so the missing
`conf_terms` of v1 are fixed. Both endpoints now carry the distance calibration.

**The two copies of the formula are held together by a parity test.** `fn.morgan_bits` and
`mltrail.postprocess.morgan_bits` are bit-for-bit identical; `fn.conf_from_terms` and
`postprocess.conf_dist` agree to ~1e-16. MLTrail cannot import this repo, so the duplication is
deliberate and the test is what stops it drifting.

**The API test survives a redeploy by construction.** It reads the served version from `GET /models`
(`details(model_id, version=...)` supports pinning), so both sides come from one artifact. A frozen
expected value, or a loose R² threshold, would both be worse: R² stays high under a mis-ordered
feature column, which is exactly the failure this catches.

**STILL OPEN — both `MLTRAIL_IDS.rf` pins are `null`** in `config_chromlogd.yaml` and
`config_epsa.yaml`. The MLTrail hub resolves its own ids from its own config, so it is unaffected,
but `webapp/app.py` drops an endpoint with no pin. Paste 48 and 49 in.

---

## Collections — the CDD collection of every internal compound (2026-12-08, `DATA._collection_map`)

Internal reports now carry a `Collections` column: the CDD Vault collection names of the compound,
joined by `;` (one compound can be in several; NaN = the vault walk puts it in none). The format
matches the CDD web export and MS_ML, so `.str.split(';')` works the same way in both repos.

**Where it travels.** `df_internal_exp_all` (last column) -> `df_all` (last column, internal rows only;
a public compound is in no CDD collection, so it is NaN). It STOPS there: `_endpoint_dfs` and
`_endpoint_ML` select their columns by name, so `ML_data`, the folds, the features and the deployed
training set are untouched. `tests/test_collections.py` pins that boundary.

**One vault walk, not 20.** CDD has no server-side collection filter, so `get_library.get_df` repeats a
full walk once per collection — vault 7108 has 20 of them. `fn.cdd_vault_df` (ported from
`MS_ML/python/functions.py`, 2026-11-19) walks `/vaults/{v}/molecules` ONCE and reads each molecule's
`collections` list, which also returns the molecules that are in no collection. Measured: 21,063
molecules in 2m23s.

**Cache.** `COLLECTIONS_CSV: 'data/collections.csv'`, one row per compound, shared by all three configs.
It is NOT dated (like `MF_features_all_path`, unlike the five RUN PATHS): a collection label is a lookup,
not training data, so blending two run dates cannot corrupt a model. `--overwrite` re-walks the vault;
otherwise the walk happens only when the file is absent. Because `data/` is gitignored, a fresh clone
makes the walk once. The map is separate from `ADME_RAW_CSV` on purpose: a snapshot pulled BEFORE this
change (20261019, 20261201) gains the column with no new protocol pull.

**Coverage (2026-12-08).** 11 of the vault's 20 collections appear in the ADME data:
AA, AJ, AK, AP, AS, AT, AU, BA, BP, BY, JA.

| config | internal compounds | in a collection |
|---|---|---|
| `config.yaml` (20261019 pull) | 380 | 372 |
| `config_chromlogd.yaml` / `config_epsa.yaml` (20261201 pull) | 721 | 710 |

After `load_combine_dfs` on chromlogd+logd: `df_all` = 4,891 compounds, of which 691 internal (682 with
a collection) and 4,200 public (0, as expected).

**Verified:** 80 tests pass (74 + 6 new); all three configs load the key and share the one cache; the
`pd.concat(axis=1)` join avoids the `PerformanceWarning` that a 407-column `frame.insert` raises.

---

## Notebook: the two parity cells merged into one (2026-12-08, `Bioavailability_preds.ipynb`)

Section 1.2 held two parity cells, `0f94124e` ("all points and the confident ones") and `9436caf4`
("the same parity in raw assay units"). chromlogD and ePSA both take `transform: identity`, so the
back-transform is a no-op and the two drew the SAME points.

**Measured on the real `augmented_cv` arm** (397 compounds, `20261201_chromlogd_rf/chromlogd.pkl`):
max difference between the two plotted point sets = 0.0, same axis limits, same metrics
(R² 0.639 / R²det 0.638 / RMSE 0.541). `ML_Reg.plot_parity_from_pred_df` maps an unknown transform
name to the identity lambda, so `transform='identity'` and `transform=None` agree by construction.

They were NOT interchangeable, though: the raw-units cell also passes `unit=` (the axis labels gain
`[ChromLogD7.4]`) and `abline=cut` (the triage cross, 3 axis lines against 1). It is the superset, so
`0f94124e` went and `9436caf4` stayed, with `SEL_CONF` / `SEL_CTF` moved into it — those two constants
lived only in the deleted cell. `057e187d` (ePSA ridge) defines its own copy, so it is unaffected.

CAUTION: the cell keeps `transform=ep['transform']` rather than dropping it. On an identity endpoint
that costs one duplicate metrics line in the printout, but the cell stays correct if the notebook is
pointed at a log10 endpoint.

---

## ★★ RESULT — leave-one-COLLECTION-out is far harder than random CV (2026-12-08, chromlogD)

A new arm holds out a whole CDD collection instead of a random fold, so the test block is a chemically
separate programme. Built on the `Collections` column added the same day. Three groups, exact
`Collections` values: `['AJ']`, `['AP','AP;AA']`, `['BA','BP']`. 3 compounds carry no collection and
stay in TRAIN in every split. Public rows (4,199 TDC Lipophilicity) stay in TRAIN for the augmented arm,
exactly like `fold_ids_aug`.

Code: `fn.collection_folds` + `fn.fold_metrics_table`; notebook cells `14a119e0` (6 RF fits),
`967db55d` (confidences + table), `825a4676` (the 3x2 panel). `tests/test_collections.py`, 13 tests.

| held out | arm | n_train | n_test | test_std | RMSE | R2 | **R2det** | rho |
|---|---|---|---|---|---|---|---|---|
| AJ | augmented | 4333 | 263 | 0.782 | 0.547 | 0.563 | **0.509** | 0.735 |
| AP+AP;AA | augmented | 4475 | 121 | 0.849 | 0.903 | 0.118 | **-0.140** | 0.407 |
| BA+BP | augmented | 4586 | 10 | 0.905 | 0.596 | 0.524 | **0.518** | 0.636 |
| AJ | internal | 134 | 263 | 0.782 | 0.700 | 0.231 | **0.195** | 0.357 |
| AP+AP;AA | internal | 276 | 121 | 0.849 | 0.872 | 0.015 | **-0.063** | 0.182 |
| BA+BP | internal | 387 | 10 | 0.905 | 0.678 | 0.520 | **0.376** | 0.491 |

Pooled over the three splits: augmented R2det **0.434**, internal-only **0.294**.

**1. The random folds were flattered.** The random 5-fold `augmented_cv` gives R2det 0.638 on the same
endpoint. Leave-one-collection-out gives 0.434 pooled — a drop of 0.20. Chemical neighbours sat on both
sides of a random split. Quote the collection number when the question is "a NEW programme".

**2. AP is out of domain.** R2det is NEGATIVE on both arms, so neither beats the AP block's own mean.
Spearman stays 0.41, so the ranking partly survives and the calibration does not. Augmentation does not
rescue it (-0.140 augmented against -0.063 internal-only).

**3. conf_dist detects it — the clearest applicability-domain evidence so far.** At the 0.5 cut on the
augmented arm:

| held out | confident | RMSE confident | RMSE not |
|---|---|---|---|
| AJ | 109 / 263 | 0.468 | 0.596 |
| AP+AP;AA | **1 / 121** | 0.752 | 0.904 |
| BA+BP | 8 / 10 | 0.629 | 0.438 |

One AP compound of 121 clears the cut. The confidence declines the block it cannot predict, instead of
reporting a number and being wrong. On AJ it also ranks correctly within the block. BA+BP inverts, on
10 compounds, which carries no weight.

CAUTION: the AJ internal-only row trains on 134 compounds, because holding out AJ removes two thirds of
the internal set. Part of that 0.509 vs 0.195 gap is train size, not augmentation quality.

CAUTION: BA+BP holds out 10 compounds. Report it with its n; do not quote its R2det alone.

**Verified:** the three cells reproduce every digit above from a clean namespace, and the panel builds
its 6 axes. 87 tests pass.

---

## ★★ RESULT — ePSA leave-one-COLLECTION-out: ridge wins again, and 0.921 does NOT transfer (2026-12-08)

The same arm as chromlogD, on ePSA. ePSA has NO public rows, so "augmented against internal" is not a
choice here; the meaningful pair is the ePSA decision axis, **ridge value against RF value**, with
conf_dist built from the RF `uq_std` plus `d_train` and calibrated on each model's own residuals.
Same three groups, same 397 compounds and the same collection mix as chromlogD. Notebook cells
`69e507cb` (run + table) and `b9f3c320` (the 3x2 panel).

| held out | model | n_train | n_test | test_std | RMSE | R2 | **R2det** | rho |
|---|---|---|---|---|---|---|---|---|
| AJ | **ridge** | 134 | 263 | 14.14 | 13.63 | 0.391 | **0.067** | 0.742 |
| AP+AP;AA | **ridge** | 276 | 121 | 8.37 | 6.40 | 0.523 | **0.410** | 0.572 |
| BA+BP | **ridge** | 387 | 10 | 20.67 | 14.25 | 0.920 | **0.472** | 0.879 |
| AJ | rf | 134 | 263 | 14.14 | 15.20 | 0.260 | **-0.160** | 0.626 |
| AP+AP;AA | rf | 276 | 121 | 8.37 | 13.15 | 0.179 | **-1.490** | 0.360 |
| BA+BP | rf | 387 | 10 | 20.67 | 13.09 | 0.793 | **0.555** | 0.818 |

Pooled over the three splits (n=394; the 3 compounds with no collection are never tested): ridge R2det
**0.772**, rf **0.660**.

**1. The published 0.921 does NOT transfer to a new programme.** Random 5-fold ridge `internal_cv` gives
R2det 0.921 / RMSE 7.098 (cell `165d2880` reproduced all four of its arms to the digit in this run).
Holding out AJ gives **0.067**. AJ is 263 of 397 compounds, so a random fold always left AJ neighbours
in TRAIN. Quote the collection number when the question is "a NEW series".

**2. Ridge beats the RF on every split that has enough points**, and by a wide margin: 0.067 vs -0.160
on AJ, 0.410 vs **-1.490** on AP. This independently confirms the 2026-12-01 decision to ship ridge for
the ePSA value. The RF does not extrapolate off its training collections; the linear model does.

**3. The ranking survives where the calibration does not.** AJ: rho 0.742 with R2det 0.067. The model
still orders AJ correctly, it just puts the values on the wrong scale.

**4. conf_dist declines the whole AJ block — 0 of 263 clear the 0.5 cut**, for BOTH models. It is
confident on AP (120 of 121), and there it is right for ridge (RMSE 6.33 confident against 12.15 not)
and WRONG for the RF (confident, yet R2det -1.490). So the confidence correctly marks the far block,
but it cannot rescue a value model that fails inside its own domain.

CAUTION: the AJ hold-out trains on 134 compounds. It is a small-training-set test as much as an
out-of-domain one; do not read 0.067 as pure extrapolation failure.

CAUTION: pooled 0.772 against AJ's 0.067 is not a contradiction. Pooled R2det measures against the
spread of the whole internal set (sd 25.23, which includes the between-collection differences); AJ's
measures against AJ's own spread (sd 14.14). The model captures which collection a compound is in,
better than where it sits inside that collection.

CAUTION: BA+BP holds out 10 compounds. Report it with its n.

**UPDATE 2026-12-08 — BA+BP dropped, and the pooled column is now IN the figure.** `69e507cb` keeps
only `[['AJ'], ['AP', 'AP;AA']]`; the 10-compound group is commented out. Panel `b9f3c320` now builds
its third column from every held-out point pooled, and each column title carries `sd(y)`. This turns
the CAUTION above into a picture: the predictions in column 3 are the SAME points as columns 1 and 2,
so the error does not change, only the denominator does.

| ridge column | n | sd(y) | RMSE | R2 | **R2det** |
|---|---|---|---|---|---|
| held out AJ | 263 | 14.14 | 13.63 | 0.391 | **0.067** |
| held out AP+AP;AA | 121 | 8.37 | 6.40 | 0.523 | **0.410** |
| both pooled | 384 | 25.07 | 11.84 | 0.844 | **0.776** |

The pooled RMSE 11.84 is exactly the n-weighted quadratic mean of 13.63 and 6.40 — proof that pooling
adds no accuracy. R2det moves 0.067 -> 0.776 because sd(y) moves 14.14 -> 25.02. The pooled number
answers "where on the ePSA scale does this compound sit"; the per-group number answers "rank these
compounds inside one series". Both are true. Quote the one that matches the question.

CAUTION: narrow spread is only HALF of AJ's loss. The other half is a constant offset. Fit statistics
of the held-out AJ block, ridge: mean(real) 84.86, mean(pred) **92.87**, so the model reads AJ **+8.01
A^2 too high**, and the within-AJ slope is only **0.36**. Remove the offset alone and AJ's R2det moves
0.067 -> **0.389**, level with AP's 0.410. So the two causes are about equal in size:

| cause | effect on AJ R2det |
|---|---|
| +8.01 A^2 offset (numerator) | 0.067 -> 0.389 |
| narrow sd(y), 14.14 against 25.07 (denominator) | 0.389 -> 0.776 pooled |

The offset has a plain cause: trained without AJ, the model sees mostly AP-like compounds (mean ePSA
131.5 against AJ's 84.9), so it pulls every AJ prediction up toward the training mean. This is
regression to the training mean, the standard out-of-domain failure, not noise. A single-constant
recentring on ~20 measured AJ compounds would recover most of it.

**Verified:** both cells ran headless twice, same numbers; the panel builds its 6 axes, and the
confidence panel labels the empty confident half 'no points' rather than failing. The 2-group rerun
(2026-12-08) reproduced every AJ and AP number to the digit and built the new 2x3 panel.

---

## ★★ RESULT — chromlogD: a programme's OWN compounds beat 263 foreign ones + 4,199 public (2026-12-08)

The complement of the leave-one-collection-out arm: a random 5-fold CV INSIDE each collection. Train =
4/5 of that collection + the 4,199 public rows; the other collections are excluded entirely. Folds are
InChIKey-grouped by `DATA._grouped_folds`, the same twin rule as every other CV here. Notebook cells
`6bf43068` (run + table) and `2c93a494` (the 3x1 parity row). Results live in their own `wres` store, so
re-running the hold-out cell cannot clear them.

| collection | n_train | n_test | test_std | RMSE | R2 | **R2det** | rho |
|---|---|---|---|---|---|---|---|
| AJ | 4409 | 263 | 0.782 | 0.471 | 0.637 | **0.636** | 0.778 |
| AP+AP;AA | 4295 | 121 | 0.849 | 0.660 | 0.401 | **0.391** | 0.582 |
| BA+BP | 4207 | 10 | 0.905 | 0.612 | 0.496 | **0.492** | 0.624 |

**Held out against trained inside, same compounds scored both times:**

| collection | held out R2det | inside R2det | gain |
|---|---|---|---|
| AJ | 0.509 | 0.636 | +0.127 |
| AP+AP;AA | **-0.140** | **0.391** | **+0.531** |
| BA+BP | 0.518 | 0.492 | -0.026 |

**★ AP is the decisive case, and it settles what the hold-out could not.** Held out, AP scored worse
than its own mean. Trained on itself it reaches 0.391. So AP is NOT intrinsically unpredictable — it is
chemically distinct. Note the train sizes: AP's own fold adds only ~96 AP compounds to the 4,199 public
rows, and those ~96 are worth more than the 263 AJ compounds the hold-out arm had instead. **Roughly a
hundred same-series compounds beat three hundred foreign ones plus four thousand public.**

**AJ gains little (+0.13)** because it is two thirds of the internal set and sits closer to the public
lipophilicity block; the hold-out arm already had enough neighbours. Its inside score 0.636 is also
within noise of the whole-set random `augmented_cv` (0.638), which AJ dominates by size.

CAUTION: BA+BP splits 10 compounds five ways, so each fold trains on 8 of its own plus the public block.
Its -0.026 is noise, and both of its numbers are really "the public model". Do not read a conclusion
from that row.

**Practical reading.** For a NEW series with no data, expect the leave-one-collection-out number
(pooled 0.434), not the random-CV 0.638. Once ~100 compounds of that series are measured, expect the
inside number. The first hundred compounds of a programme buy more accuracy than any amount of
public augmentation.

**Verified:** 21 RF fits headless; the hold-out table reproduced to the digit alongside, and the row
panel built its 3 axes.

---

## Notebook: a switch cell at the top of EACH section (2026-12-08, cell `c4d81f6a`)

`Bioavailability_preds.ipynb` runs two configs. Section 1 is `config/config_chromlogd.yaml`
(`ADME_ENDPOINTS` = chromlogd, logd); section 2 is `config/config_epsa.yaml` (`ADME_ENDPOINTS` = epsa).
Cell `4e5a772d` rebinds `params` / `output` / `data` / `K` on the way INTO section 2, but nothing
rebound them on the way back. So re-running section 1 after section 2 raised:

```
KeyError: 'chromlogd'    # ADME_build_ML.py _endpoint_dfs: ep = params.ADME_ENDPOINTS[endpoint]
```

The only cure was cells `6de39ab1` + `8742a453`, and `8742a453` carries `OVERWRITE = True`, a full CDD
re-pull of every protocol.

**Fix: cell `c4d81f6a`, inserted between the `## 1.1` header and `8c5531c4`.** It mirrors `4e5a772d`
for chromlogD and uses `overwrite=False`, so it reads the cached CDD csv and the arm pickle
(`output/results/20261201_chromlogd_rf/chromlogd.pkl`) — no vault walk, no refit. It stops at
`build_MF_features`; `919a1106` keeps `build_ML_data_RF` and the splits, so nothing is duplicated.

**Convention from now on: every config section starts with its own switch cell.** A section must not
depend on which section ran last.

CAUTION: a traceback raised under `%autoreload 2` shows the CURRENT source at the OLD line numbers.
The reported trace pointed at chemprop lines in `assess_all_endpoints` that never ran. Trust the
exception type and message, not the quoted lines.

**Verified:** from live epsa state the old order reproduces `KeyError: 'chromlogd'`; `c4d81f6a` then
returns `ADME_ENDPOINTS` to `['chromlogd', 'logd']`, and `8c5531c4` + `919a1106` recover all 6 arms.

---

## Config: ONE run stamp, `DATE` (2026-12-08, `PARAMS.load_params` + `_fill_date`)

The RUN PATHS block repeated the run date in 4 strings of `config.yaml` and 3 of each endpoint config.
Its own header said "CHANGE THESE FIVE TOGETHER", because a mixed set silently blends two runs — the
worst case is chemprop scored on the PREVIOUS run's RF folds.

**Now there is one key.** Each dated path spells its date `{DATE}`, and `PARAMS.load_params` fills it
from the config's own `DATE`:

```yaml
DATE: '20261207'                           # THE ONE STAMP. Change this line only.
ADME_RAW_CSV: 'data/{DATE}_all_adme.csv'
METRICS_PKL_RF_DIR: 'output/results/{DATE}_metrics_rf'
METRICS_PKL_CP_DIR: 'output/results/{DATE}_metrics_cp'
CHEMPROP_OUTPUT_DIR: &cp_output_dir 'output/predictions_runs_chemprop_transfer_{DATE}'
```

`_fill_date` walks the parsed config and replaces `{DATE}` in every string, at any depth. The walk
matters: `CHEMPROP_TRANSFER.output_dir` is a YAML ALIAS of `CHEMPROP_OUTPUT_DIR`, and a top-level-only
pass would leave the alias holding the raw token. `load_params` asserts that a config using `{DATE}`
defines `DATE`, so a forgotten key fails loudly instead of writing `data/_all_adme.csv`.

Stamps on 2026-12-08: `config.yaml` **20261207**, `config_chromlogd.yaml` and `config_epsa.yaml`
**20261201**. Every resolved path is byte-identical to the literal it replaced.

NOT templated, on purpose: `CHEMPROP_PRETRAIN_DIR` (shared across runs), `MF_features_all_path` (keyed
by its own `date` argument; public SMILES never change), `COLLECTIONS_CSV` (one vault-wide map), and
the endpoint configs' `CHEMPROP_OUTPUT_DIR`, which is keyed by endpoint name, not by date.

CAUTION: `webapp/app.py` reads the config with a plain `yaml.safe_load`, so it sees `{DATE}` unfilled.
It is safe today because it reads only `chemprop_bin` out of `CHEMPROP_TRANSFER`. Do not give the
webapp a dated path without filling the token there too.

**CLI override: `--run_date 20261207`.** `load_params(run_date=...)` replaces `DATE` before the fill,
so one run can use another stamp without a commit to the config. The log line names the stamp that
served: `> loaded 24 params from config/config.yaml (DATE=20261207)`. Passing `--run_date` to a config
that has no `{DATE}` raises, so the flag can never look applied while doing nothing.

**Verified:** all three configs resolve to the previous literal values, alias included; `--run_date`
moves every dated path and leaves the file on disk unchanged. `tests/test_config_date.py` adds 11
tests (nested dicts, lists, YAML aliases, an unquoted integer date, the missing-key assert, the
override, the override against a literal-date config, and both live-config invariants).
Suite 87 -> 98, all pass.

---

## ★ config.yaml now holds ALL 11 endpoints — one command updates everything (2026-12-08)

chromlogD and ePSA lived only in `config_chromlogd.yaml` / `config_epsa.yaml`, so a full refresh took
three commands and three CDD pulls. They are now merged into `config/config.yaml`, which the webapp
reads. ONE command deploys every endpoint.

Added, per endpoint, in every block that `--deploy_*` and the webapp read:

| block | chromlogd | epsa |
|---|---|---|
| `ADME_ENDPOINTS` | `chromlogd_Chromatographic LogDpH 7.4`, identity, ChromLogD7.4 | `epsa_EPSA Result`, identity, ePSA A^2 |
| `ENDPOINT_PUBLIC_FILES` | `[public_logd.parquet]` | `[]` |
| `BEST_PUBLIC` | `['TDC:Lipophilicity_AstraZeneca']` | `[]` |
| `BEST_CHEMPROP_GROUPINGS` | `lipophilicity` (new grouping `[chromlogd, logd]`) | **absent on purpose** |
| `MLTRAIL_IDS.rf` | **48** | **49** |
| `MLTRAIL_IDS.chemprop` | `null` | `null` |
| `webapp.value_model` | `rf` | `rf` |
| `webapp.cutoffs` | `{value: 3, favorable: '<'}` PLACEHOLDER | `{value: 100, favorable: '<'}` PLACEHOLDER |

Both readouts come from the SAME CDD pull (protocols 138435 and 138427), verified against the header
of `data/20261201_all_adme.csv`: 406 columns, both present. So no extra pull is needed.

**CODE CHANGE — the chemprop loops now SKIP an endpoint with no grouping.** `build_ML_data_CP` reads
`params.BEST_CHEMPROP_GROUPINGS[k]`, which raised `KeyError` for epsa. `assess_all_endpoints_cp` and
`deploy_all_endpoints_cp` now filter the loop and print
`> chemprop: skipping ['epsa'] — no BEST_CHEMPROP_GROUPINGS entry, so no public pretrain pool`.
Without this, one `--deploy_CP_all_endpoints` over 11 endpoints could not finish. ePSA has no public
rows at all, so there is nothing to pretrain stage 1 on; this is a definition, not a gap to fill.

`tests/test_build_ml_data_cp.py` kept the old invariant
`set(BEST_CHEMPROP_GROUPINGS) == set(ADME_ENDPOINTS)`. It is now `<=`, plus a second assert that an
endpoint is absent ONLY when its `ENDPOINT_PUBLIC_FILES` entry is `[]` — so a careless deletion still
fails the suite.

CAUTION: the endpoint configs still exist, and the notebook's section switch cells still use them.
Do NOT deploy from `config.yaml` AND `config_chromlogd.yaml` in one session: both append to id 48, so
the vault would gain two versions of the same model. Pick one config per deploy.

CAUTION: a `--deploy_CP_all_endpoints` from this config now also builds `adme_chromlogd_cp`, a NEW
vault entry whose id must be pinned back. The chromlogd chemprop arm has never been measured against
RF, and `value_model` says `rf`, so the webapp ignores it. Pass `--endpoints` to leave it out.

**Verified:** all 11 endpoints resolve complete across `ENDPOINT_PUBLIC_FILES`, `BEST_PUBLIC`,
`cutoffs`, `value_model` and `MLTRAIL_IDS.rf`; every named grouping exists; `endpoint_order` covers
all 11; `--check_mltrail_ids` exits OK against the live vault, so pins 48 and 49 carry
`adme_chromlogd_h237` and `adme_epsa_h237`. Suite 98, all pass.

## Figure: the RF-vs-chemprop barplot can now draw ONE endpoint (2026-12-09, cell `585480c5`)

`fn.plot_bar_summary_RF_CP_all_endpoints` takes a new `endpoints=` list. `None` keeps the old
behaviour and draws every config endpoint. A list draws only those keys, in the same canonical
display order. Three details follow the subset:

- the frame narrows (`max(7.0, min(13.5, 1.2 * n + 0.3))` inches), and the x-limits become FIXED
  (`-0.83` to `n - 1 + 0.83`) instead of auto-scaling to the data span;
- the default PNG name gains the keys — `bar_summary_RF_CP_r2_chromlogd.png` — so a subset figure
  never overwrites the all-endpoint one;
- two asserts replace a silent empty figure: an unknown key, and a key with no RF pickle.

The default path is unchanged: with `endpoints=None` the figure is still 13.5 inches wide and its
x-limits are identical (verified against the 9 endpoints of `20260923_metrics_rf`).

Notebook cell `585480c5` now reads `params.METRICS_PKL_RF_DIR` / `params.METRICS_PKL_CP_DIR` instead
of a hardcoded `D = '20260923'`. That matters: no `*_metrics_rf` directory holds `chromlogd.pkl`.
chromlogD lives in `output/results/20261201_chromlogd_rf/`, which is what the chromlogd config
resolves `METRICS_PKL_RF_DIR` to. The cell now follows the config the section switch cell loaded.

**chromlogD, 2026-12-01 run, n=397 internal test compounds (R², squared Pearson):**

| arm | R² | winner |
|---|---|---|
| Transfer (public→internal) | 0.456 | RF |
| Internal CV | 0.620 | RF |
| Public-augmented CV | 0.639 | RF |

RF wins all three by default: `output/results/20261201_chromlogd_cp` does not exist, so chromlogD has
no chemprop arm to compare. The `note` column therefore reads `all public`, which means "no chemprop
grouping won", not "a public pool was chosen". Near-shell has no `nested_rf_chromlogd.json` either,
so that candidate is absent from the augmented arm.

**`bar_width=` (2026-12-09).** The three bars of one endpoint sit `0.27` apart. `bar_width` is what is
DRAWN in that slot, so `None` (=0.27) makes them touch and `0.15` opens a clear gap. An assert refuses
a value above 0.27, which would overlap the next bar. The notebook cell uses `BAR_W = 0.15`.

The fixed x-limits above are what makes this work. With the earlier auto-scaled limits, a smaller
`bar_width` also shrank the data span, so the axes zoomed in and the bars looked the same size. The
frame is now independent of the bar, so `bar_width` alone sets how wide a bar is drawn.

**New cell `56ad03be`, "Parity plot of augmented cv" (2026-12-09).** It sits between the barplot and
the confidence panels, and draws ONE parity plot of `output.metrics_results[K][ARM + '_preddf']` with
`ML_Reg.plot_parity_from_pred_df`, azure points, `transform` and `unit` from `ADME_ENDPOINTS[K]`, and
`abline` from `webapp.cutoffs[K]`. `ARM` switches it to any of the 6 stored arms. The style copies
cell `2c93a494`. No `title=` is passed, so the title is the metrics line alone. chromlogD augmented
CV reproduces the stored pickle: R² 0.639, R²det 0.638, RMSE 0.541, n=397 (see the table at line
~3985). Nothing is refitted.

## Figure: the confidence panel can colour the two halves apart (2026-12-09, cell `9436caf4`)

`fn.plot_confidence_panel` takes a new `point_colors=` pair. `None` keeps every point azure, as
before. A pair colours the points by the same `split` the dashed line marks: the first colour below
it, the second at or above it. Each entry is a `SERAC_C` key or a literal hex (`colors.get(c, c)`).
The binned trend line turns neutral dark `#333` whenever a pair is given, because it used to be
ember and would disappear into ember points.

Cell `9436caf4` now reads `SEL_PC = ('ember', 'olive')`, and each panel holds ONE group, not a group
against the whole: left parity is the LEAST confident half in ember (`< SEL_CTF`), middle is the
confidence split in both colours, right parity is the most confident half in olive (`>= SEL_CTF`).
Every point of the left panel is an ember point of the middle, and the same for olive on the right,
so the eye follows one group across the row. The two `n` in the middle panel's corner boxes are now
the two parity `n` as well (chromlogD augmented CV: 220 least confident, 177 most confident).

Both parity panels take ONE `lims`, built from the POOLED `pdf` with `WPAD = 0.3`, the same idiom as
cell `2c93a494`. Taking the limits from the left panel instead would clip the right one, because
neither half spans the full range on its own. CAUTION: that idiom reads `real_y` / `pred_y` in
MODELLING space. It is exact here only because every endpoint of this notebook is `identity`. An
endpoint with `transform: log10` would need the limits in raw space.

CAUTION: the stored RF pickle holds `conf_labelstd`, `conf_rmse`, `conf_recal` and `conf_conformal`
only. `conf_dist` is NOT stored — the cell builds it live with `fn.conf_with_distance`, which needs
`bits`, `data.pub_ids` and the fold ids. Run the cells above first, or `SEL_CONF = 'conf_dist'`
raises `KeyError`.

## ★★ RESULT — ePSA: the 0.91 of the RANDOM cv is also a pooling effect (2026-12-09, cell `276ba5fe`)

Cell `276ba5fe` now colours the ePSA RF `internal_cv` parity by collection group
(`CGROUPS = [['AJ'], ['AP', 'AP;AA'], ['BA', 'BP']]`, one `SERAC_C` key per group in `CCOLORS`). The
legend line of each group comes from `fn.parity_group_label`, so every group carries its own n, RMSE,
R², R²det and sd(y) beside the pooled title.

**RF, random 5-fold internal CV, every compound predicted out of its own fold (n=397):**

| group | n | sd(y) | RMSE | R² | R²det |
|---|---|---|---|---|---|
| AJ | 263 | 14.14 | 8.411 | 0.65 | **0.64** |
| AP+AP;AA | 121 | 8.37 | 4.932 | 0.66 | **0.65** |
| BA+BP | 10 | 20.67 | 11.145 | 0.73 | **0.68** |
| pooled | 397 | — | 7.632 | 0.908 | **0.908** |

**This is the SAME pooling effect as the leave-one-collection-out result, and it is NOT confined to
the hold-out arm.** The AJ and AP blocks sit in different ePSA ranges (AJ around 85 A^2, AP around
131 A^2), so pooling them widens var(y) without reducing the error. R²det = 1 - MSE/var(y) then rises
from ~0.65 inside a programme to 0.908 across programmes. The figure shows it directly: two coloured
clouds, each loosely fitted, lying on one diagonal.

**What this adds to the earlier hold-out result.** Leaving AJ out gave R²det 0.067, which an +8.01
A^2 offset explained. Here AJ compounds ARE in training, the offset is gone, and the within-AJ score
is still only 0.64. So the honest in-programme number for ePSA is near 0.65, not 0.91. The 0.921 of
the ridge `internal_cv` arm carries the same inflation and must not be quoted as per-programme
accuracy.

CAUTION: do NOT compare the pooled R²det of this arm with a per-programme R²det. Compare RMSE, which
pooling leaves alone (7.632 pooled is the n-weighted quadratic mean of the three group RMSE).

3 of the 397 compounds carry no `Collections` value. They stay in the pale `paper` base layer and
belong to no legend entry. The base layer draws every point, so the title metrics cover all 397.

**Cell `825a4676` colours each held-out column too (2026-12-09).** The chromlogD
leave-one-collection-out panel drew every parity in `paper`. It now takes the same
`CCOLORS = ['gold', 'sky_blue', 'paper']` list, one key per held-out group in the `CGROUPS` order, and
`DPI = 150` drives `plt.subplots` in place of the hardcoded 120. The lower confidence row keeps the
default azure, because colour there means the confidence split, not the group.

The duplicate `CGROUPS` literal was removed from this cell. `cres` is built on the folds of cell
`14a119e0`, so a second definition here could disagree with the folds it labels. The cell now keys
the column count off `CLABELS`, which comes from the same cell that built the folds.

**Cell `b9f3c320` is now ONE pooled panel, coloured by group (2026-12-09).** It was a 2x3 grid: each
held-out ePSA group, then the pooled column, with a confidence row below. The 6 panels said one
thing, so the cell keeps only the pooled parity and colours each point by its own collection group
(`CGROUPS` / `CCOLORS = ['gold', 'sky_blue', 'paper']`, `fn.parity_group_label` per legend line).
The per-group numbers now read off one figure instead of three.

CAUTION: cell `69e507cb` still holds `['BA', 'BP']` COMMENTED OUT, so `cres` has 2 folds, not 3, and
no BA/BP compound is ever held out. The pooled frame therefore has no BA+BP point. The cell drops a
group with no rows (`shown = [... if p.coll.isin(g).any()]`), so the third colour simply does not
appear until that line of `69e507cb` is uncommented. Without the filter the legend would carry a NaN
entry.

## Static predictions viewer — `static/index.html` (2026-12-15)

A file:// page that reads a predictions CSV in the browser and draws the SAME grid the interactive
webapp draws. Nothing is uploaded: the CSV is read with `File.stream()` and the structures are drawn
by RDKit.js in the tab. Built for the enumeration output, which the webapp cannot take — the webapp
SCORES compounds, and 500k compounds is not a scoring job it can run.

**Files.** `static/index.html` (page, CSS and the inline endpoint metadata), `static/app.js` (all the
logic), `static/rdkit/` (vendored RDKit.js 2025.03.2).

**Input.** Any CSV with `smiles` plus a `<key>_pred` / `<key>_confidence` column PAIR per model. The
columns are discovered from the header, so the file does not have to match the config: a key the
config knows gets its unit, cutoff, favorable direction, transform and color_slope; a key it does not
know gets a neutral cell and keeps its number. Column order follows `webapp.endpoint_order`, then
anything left over in file order.

**Carried over from `webapp/static/app.js`, unchanged:** `confColor`, `gradPos`, `predColor`,
`mpoColor`, `fmt`, `toModel`, the MPO scope (`d()`, `c()`, `sigmoid`, `mean`, `clamp`, …), the filter
operators and AND/OR semantics, and the diagonal cell CSS. A cell therefore means exactly what it
means in the live app. The per-row manual Score and the row-selection checkboxes are NOT carried
over: both keep state per row, which does not survive a virtualised grid, and neither feeds the view.

**The endpoint metadata is a COPY, not a live read.** It is generated from `config/config.yaml`
(`ADME_ENDPOINTS`, `webapp.cutoffs`, `webapp.color_slope`, `webapp.confidence_split`,
`webapp.extra_models`, `SERAC_C`) and inlined in a `<script>` in index.html, because a file:// page
cannot fetch a sibling JSON. CAUTION: change a cutoff in the config and this page keeps the old one
until the block is regenerated.

**Scale is the whole design.** The enumeration CSV is 267 MB / 498,786 rows.
- values live in one `Float32Array` per column, not in row objects;
- the grid renders only the visible slice (~14 `<tr>`), with two pad rows carrying the height;
- a structure is drawn the first time its row is shown and cached (4,000 max, oldest dropped).

CAUTION: a browser will not lay out an element taller than ~33.5M px, and 500k rows at 101 px need
50.5M. Above `MAX_SCROLL_PX = 8e6` the scrollbar range is COMPRESSED onto the row range, so one wheel
notch moves several rows. Without this the last ~170k rows are unreachable. Below the limit — which
any filtered list is — scrolling is exact 1:1 again.

**Verified in headless Chrome against the real file**, `MS_ML/output/enumeration/20261214_largeTango/`:
267 MB, 498,786 rows parsed, all 13 model columns found (11 ADME + 2 `Px_activity_*`), every one with
a cutoff, JS heap 410 MB, 14 DOM rows, 13 structures drawn, scroll height 8,000,050 px (under the
cap), MPO finite on all 498,786 rows. Whole run 6.3 s wall including Chrome start and the wasm
compile. Scroll ends check on 500k synthetic rows: top row 0, middle 249,994, bottom 499,990.

The raw `RDKit_minimal.wasm` was DELETED on 2026-12-15: nothing loads it, because the page takes the
wasm from `RDKit_minimal_wasm_b64.js`. `static/` is 8.8 MiB in total and that base64 file is 8.6 MiB
of it. Re-download the raw wasm only to regenerate the base64 one; the header of that file carries
the exact commands.

## Tango library browser — `static/tango.html` (2026-12-16)

A second standalone page in `static/`, independent of the predictions viewer. It reproduces the
Spotfire view of the enumeration library: one dot per compound, EnCode1 on the y axis, EnCode2 on
the x axis, filters on the right, `Save view as PNG` writing `SpotFire_Tango.png`. It runs from
`file://` and sends nothing anywhere.

Files: `tango.html` (shell), `tango_parse.js` (SDF reader), `tango.js` (app). It shares
`rdkit/RDKit_minimal*.js` with the predictions viewer.

**The SDF is re-read on every visit.** The user chose this over a cached sidecar. It costs little:
the parser measures **9.0 s at 242 MB/s** on the real 2.17 GB file.
CAUTION: an earlier estimate of 1-3 minutes was wrong and was corrected on 2026-12-15.

**How the reader stays fast** (`tango_parse.js`): it scans raw bytes for `\n` and never decodes the
molblock. It decodes only `> <field>` headers and the value line below each. Numbers parse straight
from bytes. A non-numeric column becomes a dictionary of codes. Each record's `start`/`len` byte
span is recorded, so the molblock is read back later with `file.slice()` only when the pointer
hovers a dot.

**Library shape measured from the real SDF** (counts only): 498,786 records, 40 data fields —
33 numeric, 7 categorical (`compound|origin|RSN|EnCode1|EnCode2|Reaction|Comments`); 24 distinct
EnCode1, 32,440 distinct EnCode2, 2 Reactions, 1 origin; 10,406-31,415 compounds per EnCode1,
mean 20,783. File size 2,173,696,195 bytes.

**Drawing.** All 24 rows x 32,440 columns go on ONE canvas, labels and per-row counts included, so
`Save view` captures the whole figure. Below `CIRCLE_LIMIT = 30000` visible dots it draws real
circles; above it, per-pixel density bands. An `Int32Array(W*H)` pick buffer maps each pixel back to
a record for the hover peek.
Measured cost: **~33 ms per filter+draw cycle** at 498,786 rows with all 33 numeric filters, in
headless software rendering with no GPU.

### Three changes on 2026-12-16, after the first real run

CAUTION: a field becomes a check list only when it has 2 to 60 distinct values. `EnCode2` has
32,440, so it is the x axis but has NO filter of its own; `origin` has 1 and `compound`/`RSN` are
unique per row, so none of those appear either. An earlier version of this page wrongly listed
`EnCode2` in the Library section; corrected 2026-12-17.

**1. `Save selection as SDF`** — a second button beside `Save view as PNG`. It writes every record
the filters keep back out as an SDF. The bytes are sliced straight from the dropped file, so
molblocks and data fields come back exactly as they went in; nothing is re-serialised. Neighbouring
records merge into one run before the Blob is built, and the parts stay lazy `File.slice()` views,
so memory does not track the output size. The file is named `Tango_selection_<n>.sdf`.

CAUTION: `saveSdf` calls `applyFilters()` before it reads `MASK`. `drawSoon()` defers the real work
to a `requestAnimationFrame`, so without that call a click arriving between a slider move and the
next frame would export the PREVIOUS filter state.

**Proven exact against an independent extractor on 2026-12-17.** The browser kept one `EnCode1`
group through the real check boxes and exported it; `scratchpad/extract_ref.py` scanned the same
2.17 GB SDF on its own, splitting on `$$$$` and reading the `EnCode1` field with a regex — no shared
code with the page. Both produced 21,292 records, 94,402,627 bytes and SHA-256
`47f15c2d5f6edd0dfa314a18fd76b735a0e976cb4c9add9d8d84e5e8260106f9`. On screen the same run showed
`21,292 of 498,786 rows`, and `VIS`, the `MASK` sum, the per-row totals and the exported record
count were all 21,292. The 21,292 records merged into 7 runs.

**Confirmed again on a real user export, 2026-12-17.** The user filtered the library in the page
and saved `tmp/Tango_selection_32031.sdf` (143,519,187 bytes). An independent scan found 32,031
records, all 40 fields present on every one. Two bounds were active:
`mlm_pred <= 89.54526` and `Px_activity_non_silent_rf_H237_pred >= 0.9`. Re-applying just those two
to the full library gives 216,971 and 145,080 records on their own, and **exactly 32,031 together**
— so the export is precisely the filtered set, with nothing extra and nothing lost. The page's own
slider min/max also reproduced the library's true ranges field by field.

CAUTION: the sidebar prints each bound through `fmt()`, which rounds to 2 decimals above 10. The
label read `89.55` while the bound was `89.54526`. Quote the real bound, not the label, when a
selection has to be written down.

Measured on the real file: no filter gives ONE run and **2,173,696,195 bytes — byte-for-byte the
input size**. The worst case for fragmentation, every other record, gives 249,393 compounds in
249,393 runs and still runs at 215 MB heap. A filtered export re-parses to the same record count,
the same fields, and every row still passes the filter that produced it.

**2. The hover peek overflowed its card.** `white-space:nowrap` against `max-width:330px` let a long
`RSN` value run past the right edge, so the table drew over the canvas — the coloured bars behind
the values in the 2026-12-16 screenshot were the plot showing through. Two things fixed it:
- `compound`, `RSN` and `Comments` are no longer listed (`PEEK_SKIP`); they are long free text.
- the remaining 37 fields are laid out in TWO columns (`column-count:2`) in a 470 px card.

CAUTION: dropping the three fields alone was NOT enough. One column of 37 rows needed 778 px in a
638 px card, so about ten fields were silently clipped off the bottom. Measured after the fix:
470x488 px, `scrollHeight == clientHeight`, no row escaping the card.

**3. The filter sidebar is grouped** into four sections, with a count on each heading:

| group | n | what |
|---|---|---|
| Library | 3 | `EnCode1` (24), `Reaction` (2), `Comments` (2) — the categorical check lists |
| PhysChem | 7 | `cLogP`, `H-Acceptors`, `H-Donors`, `Monoisotopic Mass`, `Number of expected PC targets`, `Polar Surface Area`, `Rotatable Bonds` |
| ML predictions | 13 | every `*_pred` the scoring run wrote |
| ML confidences | 13 | every `*_confidence` |

Predictions and confidences were one `ML models` section until 2026-12-17, when the user asked to
separate them.

The split is data-driven, not a hardcoded list:

```js
const ngroup = (name) => (/_pred$/.test(name) ? 'ML predictions'
                        : /_confidence$/.test(name) ? 'ML confidences' : 'PhysChem');
```

Add a model and its two columns land in the two ML sections on their own; add a descriptor and it
lands in `PhysChem`. Verified on the real file: 7 + 13 + 13 = 33 numeric filters, each in exactly
one section, and the search box still reaches across all four.

### Review pass on 2026-12-16 — five defects found and fixed

A full re-check of everything written in this session found five real defects. All are fixed and
re-verified.

1. `tango_parse.js` DROPPED THE LAST RECORD when the file does not end with a newline. The `$$$$`
   line stayed in `pending` and never reached the loop; the old tail handled only `n === 0`.
   Proven: the pre-fix parser read 4 of 5 records from a newline-free copy, the fixed one reads 5.
   The real file does end with a newline, so its count stays exactly 498,786 — the fix adds no
   spurious record.
2. `app.js` `downloadCsv` wrote raw `Float32` values, so "Download filtered CSV" produced
   `0.8299999833106995` instead of `0.83` on every number. Now `f32()` writes the shortest decimal
   that reads back to the same float32.
3. `app.js` hover preview re-rendered on every `mouseover`, which fires again for each `<path>`
   inside the drawn SVG — one sweep across a structure started dozens of uncached 400x300 RDKit
   renders. Now guarded by the last hovered row index.
4. `tango.js` allocated a 3.85 MB `Int32Array` pick buffer on EVERY frame. Now allocated once and
   re-filled.
5. `tango.js` slider handler used `querySelector('.lo')`, which matches both `<span class="lo">`
   and `<input class="r lo">`. It worked only because the spans precede the inputs. Now `span.lo`.

Known and accepted, not fixed: `tango_parse.js` reads only the FIRST line of a multi-line SDF data
field (affects `Comments`); and when a column that looked numeric turns categorical mid-stream, the
already-read values are re-encoded through `String(float32)`, so `"10.000"` becomes `"10"`.

### What the review confirmed as correct

- `functions.py` barplot: the default all-endpoint figure is unchanged (13.5 in wide,
  xlim -0.845..8.846, 27 bars at 0.27). `bar_width` draws at the requested width inside a fixed
  frame, falls back to the 0.27 slot when omitted, and the guards fire on a too-wide bar, an unknown
  endpoint, and a metrics dir with no pickle.
- `functions.py` `plot_confidence_panel(point_colors=)`: the two halves carry the exact ember and
  olive RGB, the binned-mean curve turns neutral `#333` only in the two-colour path, and both paths
  return the same Spearman rho and draw the same points.
- The legend assumption in the two group-coloured parity cells holds:
  `plot_parity_from_pred_df` adds exactly ONE collection, so `ax.collections[1:]` lines up
  one-for-one with the group labels, and the drawn group sizes match the frame.
- `chromlogd` and `epsa` both use `transform: identity`, so the `lims` computed from `real_y`/
  `pred_y` is already in plotted space. CAUTION: that line would be wrong for a `log10` endpoint.
- `static/index.html`'s inline `MODELS_META` matches `config/config.yaml` exactly for all 13
  columns — cutoff, favorable, transform and color_slope. The two `Px_activity_*` columns correctly
  inherit the `px_activity` entry of `webapp.extra_models` (0.5, `>=`, slope 8.0).
- 98 unit tests pass.

CAUTION: `config/config.yaml` now has `DATE: '20261207'`, but **no 20261207 run has been started**
and `output/results/20261207_metrics_rf` does not exist. Every notebook cell that reads
`params.METRICS_PKL_RF_DIR` raises until that run writes its pickles. The dirs that hold pickles
today are `20260909`, `20260923`, `20261019` (9 each) and `20261201_chromlogd_rf` (chromlogd only).
No `*_metrics_rf` dir holds `chromlogd.pkl`, so the chromlogD barplot needs either
`20261201_chromlogd_rf` or the finished 20261207 run.

### Shareable zips — `static/share/` (2026-12-16)

`static/share/` holds `.zip` files only. It moved there from `output/share/` on 2026-12-16.

`static/` carries TWO separate pages, and each ships as its OWN self-contained bundle, because one
archive named after one of them misled a reader on 2026-12-16:

| zip | page | what it does |
|---|---|---|
| `ADME_Predictions_Viewer.zip` | `index.html` + `app.js` | the standalone port of `webapp/` — drop a predictions CSV, same CSS and colour maths; `index.html` is the entry page |
| `Library_Filter.zip` | `tango.html` + `tango.js` + `tango_parse.js` | the Spotfire-style SDF library filter; `tango.html` is the entry page |

Each carries its own copy of `rdkit/`, so each opens on its own. That duplicates the 8.6 MiB base64
wasm: ~2.92 MiB a zip, ~5.8 MiB for both, against 2.93 MiB when they shared one archive. The user
chose the duplication so neither bundle depends on the other.

**Each zip is FLAT: the files sit at the archive root, with no folder inside.** Windows Explorer's
`Extract All` already makes a folder named after the zip, and macOS does the same for an archive
with several top-level entries. The extract tool supplies the one folder; the zip must not.

CAUTION: an earlier build put a `Library_Filter/` folder inside `Library_Filter.zip`. Windows then
made its own folder around it and the user landed in `Library_Filter\Library_Filter\` on
2026-12-16. Do not add a top folder back.

Rebuild from inside `static/`, so the paths are already relative to the archive root:

```
cd static
rm -f share/Library_Filter.zip share/ADME_Predictions_Viewer.zip
zip -r -q share/Library_Filter.zip          tango.html tango.js tango_parse.js rdkit/
zip -r -q share/ADME_Predictions_Viewer.zip index.html app.js rdkit/
```

CAUTION: name the files, never `zip -r share/x.zip .`. The archive lives under `static/`, so a
recursive zip of the whole folder would contain itself and grow on every rebuild.

CAUTION: a flat zip spills its files into the working directory under plain `unzip` on Linux, which
makes no folder of its own. Use `unzip -d <folder>` there. Windows and macOS need nothing.

Both bundles were verified on 2026-12-16 by extracting them to an empty folder and running each in
headless Chrome: RDKit started from the embedded wasm in both, the viewer read a synthetic CSV and
wrote clean decimals, and the library filter parsed, filtered, drew and saved its PNG.

CAUTION: `output/` is in `.gitignore` but `static/` is NOT, so these 2.9 MB binaries are git
candidates. Decide whether to commit them or add `static/share/` to `.gitignore`.
