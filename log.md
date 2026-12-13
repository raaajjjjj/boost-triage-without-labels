# Project Journey Log — Boost Detection

A chronological checkpoint log of every research decision, architecture shift, file created, modification, and verification run from a blank workspace (`docs/` only).

---

## Checkpoint 0 — Starting Point (Blank Codebase)
- **Date:** 2026-12-12
- **State:** Workspace contained only [docs/lichess_and_valorant_notes.md](docs/lichess_and_valorant_notes.md), outlining a cross-domain transfer idea: training on labeled Lichess trajectories (`tosViolation`) and normalizing features to detect cheating/boosting in Valorant (`val-match-v1` / `MatchDto`).

---

## Checkpoint 1 — Research Critique & Direction Pivot
- **Key Questions Raised:**
  1. *Will normalizing Lichess trajectories and testing directly on Valorant work?*
     - **Conclusion:** Partially as a behavioral prior, but naive zero-shot transfer breaks on four gaps: (a) `tosViolation` is dominated by chess engine bans rather than human boosting, (b) 1v1 deterministic chess vs. 5v5 noisy FPS variance mismatch, (c) missing `partyId` duo/stack carry signals in 1v1 chess, and (d) Riot RSO opt-in ground-truth scarcity.
  2. *Is there a better alternative & research framing?*
     - **Conclusion:** Anchor the project in **Trust & Safety / Behavioral Anomaly Detection**, structured around two pillars:
       - **Pillar 1:** Behavioral Trajectory & Self-Supervised Account-Swap Verification (*Continuous Behavioral Authentication*: "Does window B match the player in window A?").
       - **Pillar 2:** Graph-Based Carry & Collusion Detection (`partyId` co-queue networks + performance disparity).
  3. *Why start with 5v5 trajectories instead of Lichess?*
     - Since Pillar 1 is **account-level behavioral anomaly detection**, starting directly on 5v5 `MatchDto`-compatible trajectories avoids 1v1-vs-5v5 domain mismatch while keeping the loader pluggable for real Valorant, OpenDota, CS2, or Lichess datasets later.
- **Decision:** Build **Pillar 1 first**.

---

## Checkpoint 2 — Project Scaffolding & 5v5 Trajectory Schema
- **Created:**
  - `pyproject.toml` — Package config (`boost-detection`, Python >= 3.11, `numpy`, `pandas`, `pydantic`, `scikit-learn`, `scipy`, `xgboost`).
  - `src/boost_detection/__init__.py` — Public schema exports.
  - `src/boost_detection/schema.py` — Defined `MatchRecord` (5v5 `MatchDto`-aligned fields: `acs`, `kills`, `deaths`, `assists`, `adr`, `hs_pct`, `competitive_tier`, `lobby_avg_tier`, `character_id`, `role`, `surrendered`, `party_id`, computed `kd` & `hour_of_day`), `AccountTrajectory`, `AccountLabel`, and `BoostArchetype` (`clean`, `account_swap`, `toggling`, `derank_boost`).

---

## Checkpoint 3 — Realistic 5v5 Simulator & Pluggable JSONL Loader
- **Created:**
  - `src/boost_detection/simulator.py` — Simulates realistic 5v5 trajectories:
    - Clean accounts with role-specific ACS/KD offsets (`Duelist`, `Initiator`, `Controller`, `Sentinel`), AR(1) form drift, organic MMR progression, and occasional agent exploration.
    - Three boosting archetypes: `account_swap` (piloted takeover), `toggling` (owner/booster alternating blocks), and `derank_boost` (intentional surrender/short-loss streak followed by boost surge).
    - Strict separation: `simulate_corpus()` strips `eval_label` from the unlabeled training cohort.
  - `src/boost_detection/loader.py` — `load_trajectories_from_jsonl`, `save_trajectories_to_jsonl`, and `trajectories_to_dataframe` for real match data interoperability.

---

## Checkpoint 4 — Behavioral Feature Extractor & Self-Supervised Pair Builder
- **Created:**
  - `src/boost_detection/features.py` — Implemented 27 window-pair divergence features across 5 behavioral pillars (`FEATURE_GROUPS`):
    1. `performance`: Role-adjusted & raw ACS/K/D/ADR/HS% rolling z-score & top-quartile shifts.
    2. `toggling`: ACS/K/D std ratio, IQR ratio, Sarle's bimodality coefficient, rolling 3-game block oscillation.
    3. `schedule`: Circular 24-hour Jensen-Shannon distance, concentration-weighted circular hour shift, concentration diff.
    4. `repertoire`: Agent & role Jensen-Shannon distance, unseen-agent rate.
    5. `outcome_rank`: Win-rate residual delta vs. expected lobby-tier win probability, CUSUM surprise excursion, rank velocity delta, round-diff shift, pre-surge surrender/short-loss derank interaction.
  - `src/boost_detection/datasets.py` — `build_self_supervised_pairs()` builds zero-label training pairs (`same_account` = 0 vs. `self_sup_swap` / `self_sup_toggling_splice` = 1) directly from unlabeled trajectories.

---

## Checkpoint 5 — Verifiers, Sliding-Window Changepoint Evaluation & Dossiers
- **Created:**
  - `src/boost_detection/model.py` — Implemented `StatisticalAnomalyBaseline` (unsupervised heuristic baseline), `SelfSupervisedSwapVerifier` (`logreg` and `xgboost`), temporal smoothing over sliding windows, changepoint localization, and 5-pillar diagnostic sub-scores.
  - `src/boost_detection/evaluate.py` — Computes ROC-AUC, PR-AUC, Recall @ 1% FPR, Recall @ 5% FPR, per-archetype recall, and changepoint localization MAE / within-$\pm 5$-match accuracy.
  - `src/boost_detection/dossier.py` — Renders structured JSON & human-readable Markdown investigation dossiers (`top_flagged_dossiers.json`, `top_flagged_dossiers.md`).
  - `scripts/run_pillar1.py` — End-to-end training, benchmarking, and dossier generation runner.
  - `tests/test_pillar1.py` — Unit and integration tests covering feature extraction, zero-label pair building, end-to-end verification, and JSONL round-trip.

---

## Checkpoint 6 — Initial Benchmark Findings, Bug Fixes & Vectorization
- **Initial Run Observations (`python scripts/run_pillar1.py`):**
  - Self-supervised verifiers outperformed the unsupervised statistical baseline across all aggregate metrics (XGBoost ROC-AUC `0.9782`, PR-AUC `0.9803`, Recall @ 1% FPR `0.8519`, Recall @ 5% FPR `0.9259` vs. Baseline `0.9536` / `0.9588` / `0.7926` / `0.8370`), with the biggest gain on `toggling` (`0.7778`–`0.8000` vs. `0.5556`).
  - **Findings caught by inspecting generated dossiers & importances:**
    1. Minor formatting bug in `dossier.py`: negative win-rate residuals rendered as `+-0.6%`.
    2. Runtime bottleneck (~2m05s) due to SciPy dispatch overhead (`scipy.stats.skew`/`kurtosis` and `scipy.spatial.distance.jensenshannon`) inside ~24,000 small-window feature calls.
    3. Repertoire (`agent_js_div`) accounted for `68.7%` of XGBoost feature importance—flagging a future modeling priority to harden clean-player agent/schedule drift so the model relies more balancedly on performance + toggling + outcome surprise.
- **Changes Applied:**
  - Edited `tests/test_pillar1.py` to support stdlib `unittest` discovery (`python -m unittest discover -s tests -v`).
  - Fixed `+-` formatting bug in `src/boost_detection/dossier.py` (`{...:+.1f}%`).
  - Replaced SciPy per-window calls in `src/boost_detection/features.py` with pure NumPy moment and Jensen-Shannon implementations (`_sarle_bimodality`, `_js_distance_base2`).
  - Added `README.md` documenting Pillar 1 architecture and usage.

---

## Checkpoint 7 — Post-Edit Verification (Pillar 1 Complete)
- **Unit & Integration Tests:** `python -m unittest discover -s tests -v` — 3/3 passed (`7.484s`).
- **Full Benchmark (`python scripts/run_pillar1.py`):**
  - Training pairs: `4,800` unlabeled window pairs (`2,400` same-account, `2,400` spliced-swap).
  - Evaluation cohort: `160` clean vs. `135` boosted accounts (`45` each of `account_swap`, `toggling`, `derank_boost`).
  - **Unsupervised Statistical Baseline:** ROC-AUC `0.9536`, PR-AUC `0.9588`, Recall@1%FPR `0.7926`, Recall@5%FPR `0.8370` (`toggling`: `0.5556`), Changepoint MAE `2.50` matches (`91.2%` within $\pm 5$).
  - **Self-Supervised LogReg Verifier:** ROC-AUC `0.9793`, PR-AUC `0.9804`, Recall@1%FPR `0.8148`, Recall@5%FPR `0.9259` (`account_swap`: `1.0000`, `toggling`: `0.8000`, `derank_boost`: `0.9778`), Changepoint MAE `2.84` matches (`84.8%` within $\pm 5$).
  - **Self-Supervised XGBoost Verifier:** ROC-AUC `0.9782`, PR-AUC `0.9803`, Recall@1%FPR `0.8519`, Recall@5%FPR `0.9259` (`account_swap`: `1.0000`, `toggling`: `0.7778`, `derank_boost`: `1.0000`), Changepoint MAE `3.50` matches (`83.2%` within $\pm 5$).
  - **Artifacts generated:** [outputs/pillar1/benchmark_summary.json](outputs/pillar1/benchmark_summary.json), [outputs/pillar1/top_flagged_dossiers.json](outputs/pillar1/top_flagged_dossiers.json), [outputs/pillar1/top_flagged_dossiers.md](outputs/pillar1/top_flagged_dossiers.md).
- **Next Recommended Checkpoints:**
  1. Harden clean-account drift (e.g., meta agent switches & weekend schedule shifts) + stealth-booster ablation (same agent/timezone).
  2. Plug in a real 5v5 dataset via `loader.py` (e.g., OpenDota API or opt-in Valorant `MatchDto` JSONL).
  3. Build **Pillar 2** (`partyId` carry-graph & 5-stack collusion detector).

---

## Checkpoint 8 — Hardening Evaluation & Feature Engineering (Stealth + Toggling)
- **Motivation:** Checkpoint 6 revealed XGBoost relied `68.7%` on `repertoire` (`agent_js_div`) and had room to improve on intermittent `toggling` and boosters who mimic the owner's agent/timezone.
- **Changes Applied:**
  - `src/boost_detection/schema.py`: Added `BoostArchetype.STEALTH_BOOST` (`"stealth_boost"`).
  - `src/boost_detection/simulator.py`:
    - Hardened clean accounts with realistic mid-season agent/meta switches (`25%` of clean accounts) and weekend schedule shifts (`28%` of clean accounts).
    - Added `STEALTH_BOOST` evaluation archetype (booster mimics owner's preferred agent pool & timezone within $\pm 0.7$h while elevating skill $+2$ to $+4$ tiers).
  - `src/boost_detection/features.py`: Expanded from 27 to **33 features**, adding:
    - `role_adj_acs_p90_z`, `best_3game_acs_z`, `sync_perf_spike_rate`, `multi_metric_consensus` (catches burst/stealth skill jumps).
    - `acs_block_regime_ratio` (variance of 3-match rolling means vs. match-to-match diff std for alternating `toggling` blocks).
  - `src/boost_detection/datasets.py`: Hardened zero-label self-supervised pair sampling with:
    - Single-dimension hard negatives (`12%` `same_account_repertoire_drift`, `12%` `same_account_schedule_drift`) so clean meta/weekend shifts don't trigger false alarms.
    - Hard positives (`25%` `self_sup_stealth_swap` + `40%` stealth-aligned toggling splices).
  - `src/boost_detection/model.py` & `src/boost_detection/evaluate.py`: Added `precompute_account_windows()` caching so multi-detector benchmarks share window extraction.

---

## Checkpoint 9 — Introducing `UTB` (Unboosting the Boosting) Hybrid Verifier
- **Created:** `src/boost_detection/utb.py` (`UTBVerifier`)
- **Architecture Iterations & Diagnostics:**
  1. **First Iteration (XGBoost + LogReg + MLP + IsolationForest in Probability Space):**
     - Tuned XGBoost via `GroupKFold(n_splits=3)` grouped by `acct_a` (zero evaluation leakage).
     - **Diagnostic Finding:** While `stealth_boost` jumped to `0.8889` and `performance` became #1 (`44.65%`), scanning in squashed `[0, 1]` probability space with `max()` caused 5% of clean accounts to saturate at `thr=0.8974`, hurting `Recall @ 1% FPR` (`0.5778`) and `toggling` (`0.3778`).
  2. **Final `UTB` Architecture (Finetuned XGBoost + LogReg + MLP + Unsupervised Divergence Prior in Log-Odds Space):**
     - Replaced `IsolationForest` (which got `0.0` stacking weight) with a standardized **Unsupervised Behavioral Divergence & CUSUM Prior** (`_unsupervised_stat_divergence`).
     - Learned convex stacking weights via `L-BFGS-B` on out-of-fold self-supervised logits: `xgb_tuned` (`0.5588`), `mlp` (`0.2029`), `stat_divergence` (`0.1907`), `logreg` (`0.0477`).
     - Replaced `max(prob)` with **Sustained Regime Aggregation in unbounded log-odds space** (`0.55 * peak_logit + 0.45 * top4_mean_logit`), suppressing single-window clean hot streaks while preserving sharp changepoints.
- **Updated:** `scripts/run_pillar1.py` & `tests/test_pillar1.py` to benchmark `UTB` alongside `StatisticalAnomalyBaseline`, `SelfSupervisedSwapVerifier` (`logreg`), and `SelfSupervisedSwapVerifier` (`xgboost` untuned).
- **Post-Edit Verified Results (`python -m unittest discover -s tests -v` + `python -u scripts/run_pillar1.py`):**
  - **Tests:** 3/3 passed (`12.155s`).
  - **Hardened Evaluation Cohort:** `160` clean (with organic meta/weekend drift) vs. `180` boosted (`45` each of `account_swap`, `toggling`, `derank_boost`, `stealth_boost`).
  - **Best Tuned XGBoost Params (via GroupKFold):** `n_estimators=220`, `max_depth=3`, `learning_rate=0.05`, `min_child_weight=3`, `subsample=0.85`, `colsample_bytree=0.80`, `reg_alpha=0.2`, `reg_lambda=3.0`.
  - **Tuned XGBoost Feature Group Importances:** `performance=0.3515`, `repertoire=0.3154`, `schedule=0.1698`, `outcome_rank=0.0971`, `toggling=0.0662`.
  - **Benchmark Comparison:**
    - `Unsupervised Statistical Baseline`: ROC-AUC `0.9036`, PR-AUC `0.9320`, Recall@1%FPR `0.6611`, Recall@5%FPR `0.7278` (`stealth_boost`: `0.3778`, `toggling`: `0.6222`), Changepoint MAE `1.98` (`93.9%` $\le 5$).
    - `Self-Supervised LogReg`: ROC-AUC `0.9276`, PR-AUC `0.9494`, Recall@1%FPR `0.6722`, Recall@5%FPR `0.7667` (`stealth_boost`: `0.7111`, `toggling`: `0.4889`), Changepoint MAE `1.57` (`95.7%` $\le 5$).
    - `Self-Supervised XGBoost (Untuned)`: ROC-AUC `0.9314`, PR-AUC `0.9462`, Recall@1%FPR `0.5500`, Recall@5%FPR `0.8111` (`stealth_boost`: `0.8889`, `toggling`: `0.6000`), Changepoint MAE `2.44` (`92.5%` $\le 5$).
    - **`UTB (Unboosting the Boosting)`:** **ROC-AUC `0.9519`**, **PR-AUC `0.9654`**, **Recall@1%FPR `0.7500`**, **Recall@5%FPR `0.8611`** (`account_swap`: `0.8889`, `toggling`: `0.6889`, `derank_boost`: `0.9556`, `stealth_boost`: `0.9111`), **Changepoint MAE `1.73` (`96.1%` $\le 5$)**.

---

## Checkpoint 10 — Real 5v5 Data Integration (OpenDota Public API) & Role Calibration
- **Motivation:** Validate `UTB` on real human 5v5 competitive trajectories without Riot RSO gates.
- **Created:**
  - `src/boost_detection/opendota.py` — Rate-limited `OpenDotaCollector` (`api.opendota.com`) + `opendota_match_to_record()` adapter mapping ranked 5v5 telemetry (`gold_per_min`, `xp_per_min`, `hero_damage`, `last_hits`, `kills`, `deaths`, `assists`, `average_rank`, `leaver_status`, `party_size`, `start_time`, `hero_id`, roles) into `MatchRecord`.
  - `scripts/fetch_opendota.py` — Fetches and caches real ranked 5v5 player histories into `data/real/opendota_ranked.jsonl`.
  - `scripts/run_real_opendota.py` — Splits real accounts 50/50 (`40` unlabeled real training accounts / `40` held-out real test accounts), trains `UTB` and baselines on the real training split, benchmarks on held-out real clean vs. real higher-MMR account splices (`account_swap`, `toggling`, `stealth_boost`), and runs a wild anomaly scan across untouched real accounts.
  - `tests/test_opendota.py` — Unit tests for OpenDota rank mapping and match conversion.
- **Data Collected:** `80` usable real OpenDota ranked accounts ($\ge 55$ matches each, mostly `90` matches/account) stored in `data/real/opendota_ranked.jsonl`.
- **Key Real-Data Finding & Fix:**
  - Initial real-data diagnostic showed Dota roles have huge baseline differences (`Carry` mean ACS-proxy `655.5` vs. `Nuker` `478.0`, and `3x` CS/min difference), which caused false spikes when players switched heroes/roles.
  - Added `RoleBaselines` & `estimate_role_baselines()` in `src/boost_detection/features.py` (learned strictly from the unlabeled training split: `Carry +68.8`, `Initiator -88.4`, `Nuker -126.1`) and threaded `role_baselines` through `datasets.py`, `model.py`, and `utb.py`. Real-data `Recall@1%FPR` for `UTB` more than doubled (`0.1000` $\rightarrow$ `0.2333`).

---

## Checkpoint 11 — Account-Level Self-Supervised Policy Calibration & Dual-Domain Verification
- **Diagnostic Iteration on `UTB` (`src/boost_detection/utb.py`):**
  - Tested forcing `stat_divergence` (`>= 0.20` weight) and adding `ExtraTreesClassifier`. Observed that `ExtraTrees` overfit overlapping pair-level OOF (`0.8134`) while hurting held-out account scanning (`0.7117`), and linear `LogReg` (`0.6886`) + Valorant-tuned `stat_divergence` (`0.7258`) dragged `UTB` down on non-linear OpenDota data.
  - Replaced forced lower bounds with **strict OOF pruning** (`best_auc - 0.03`) and added `_calibrate_account_policy()` inside `UTBVerifier.fit()`, which holds out an unlabeled self-supervised validation fold from `train_accounts` to select both blend weights and peak-vs-sustained aggregation `(peak_weight, top_k)` directly at the account level.
- **Post-Edit Verified Results (`python -m unittest discover -s tests -v` + `run_real_opendota.py` + `run_pillar1.py`):**
  - **All Unit & Integration Tests:** `5/5` passed (`12.433s`).
  - **Real OpenDota (`40` real train / `40` real held-out -> `40` real clean vs. `45` real-spliced boosted):**
    - `UTB` automatically pruned `logreg` and `stat_divergence` to `0.0`, keeping `0.75 * xgb_tuned + 0.25 * mlp`.
    - `Unsupervised Baseline`: ROC-AUC `0.7258`, PR-AUC `0.7517`, Recall@1%FPR `0.1556`, Recall@5%FPR `0.2222`.
    - `Self-Supervised LogReg`: ROC-AUC `0.6886`, PR-AUC `0.7314`, Recall@1%FPR `0.1778`, Recall@5%FPR `0.2222`.
    - `Self-Supervised XGBoost (Untuned)`: ROC-AUC `0.7900`, PR-AUC `0.8386`, Recall@1%FPR `0.3778`, Recall@5%FPR `0.5111`.
    - `UTB (Unboosting the Boosting)`: ROC-AUC `0.7733`, PR-AUC `0.8261`, Recall@1%FPR `0.3333`, Recall@5%FPR `0.4444` (`account_swap`: `0.60`, `toggling`: `0.20`, `stealth_boost`: `0.5333`, Changepoint MAE `3.60` matches).
    - **Wild Anomaly Scan Artifacts:** `outputs/opendota_real/split_manifest.json`, `outputs/opendota_real/benchmark_summary.json`, `outputs/opendota_real/top_flagged_dossiers.md` (flagging `od_206282626` at `0.873`, `od_208934163` at `0.865`, `od_73583515` at `0.835`).
  - **Hardened Valorant Simulator (`160` clean w/ drift vs. `180` boosted):**
    - `UTB (Unboosting the Boosting)`: **ROC-AUC `0.9378`**, **PR-AUC `0.9528`**, **Recall@1%FPR `0.6611`**, **Recall@5%FPR `0.8278`** (vs. Untuned XGBoost `0.9314` / `0.9462` / `0.5500` / `0.8111`).

---

## Checkpoint 12 — Research Audit, `RoleBaselines` Fix, Pillar 2 Carry Graph & Scaled OpenDota
- **Audit Fixes Applied:**
  - Fixed `self.role_baselines` persistence inside `UTBVerifier.fit()` / `scan_account()` (`src/boost_detection/utb.py`) and `SelfSupervisedSwapVerifier` (`src/boost_detection/model.py`) so direct `scan_account()` calls without `precomputed` preserve learned role offsets.
  - Added pagination to `OpenDotaCollector.sample_ranked_account_ids()` (`src/boost_detection/opendota.py`) and scaled `data/real/opendota_ranked.jsonl` from `80` $\rightarrow$ `160` accounts (`132` active within 365 days; `107+` with known rank telemetry).
- **Built Pillar 2 (`partyId` Co-Queue Carry Graph & 5-Stack Collusion):**
  - Created `src/boost_detection/pillar2_graph.py`, `scripts/run_pillar2.py`, and `tests/test_pillar2.py`.
  - Evaluated on `89` clean accounts (solo + balanced and `+2` tier friend duos) vs. `40` collusion accounts (`duo_boost_client` + `derank_stack`): **ROC-AUC `1.0000`**, **PR-AUC `1.0000`**, **Recall@5%FPR `1.0000`** (`thr=0.4004`).

---

## Checkpoint 13 — Statistical Rigor, Frozen Cohorts, Discontinuity Ablation, OpenDota Proxy & Lichess Bans
- **Evaluation Upgrades (`src/boost_detection/evaluate.py`, `src/boost_detection/model.py`, `src/boost_detection/loader.py`):**
  - Added **Stratified Bootstrap 95% CIs** (`n_boot=1000`) on ROC-AUC, PR-AUC, Recall, and Precision.
  - Replaced single-point metrics with a **5-point Recall@FPR curve** (`0.5%`, `1%`, `2%`, `5%`, `10%`) + **Precision & Review-Queue Size per 10,000 accounts at 1:100 (1%) prevalence**.
  - Added **`DiscontinuityBaseline`** ("Detect Any Discontinuity" symmetric ablation).
  - Froze deterministic test cohorts in `data/frozen/` (`valorant_hardened_eval.jsonl`, `opendota_train.jsonl`, `opendota_eval.jsonl`, `opendota_fast_climb_proxy.jsonl`).
- **Frozen Valorant Hardened Benchmark (`160` clean w/ drift vs. `180` boosted):**
  - `Ablation: Detect Any Discontinuity`: ROC-AUC `0.9099 [0.8803, 0.9391]`, Recall@5%FPR `0.6889` (`stealth_boost`: `0.4000`, `toggling`: `0.4889`).
  - **`UTB (Unboosting the Boosting)`:** **ROC-AUC `0.9378 [0.9116, 0.9595]`**, **PR-AUC `0.9528 [0.9324, 0.9698]`**:
    - `0.5% FPR`: Recall `0.4556`, Prec@1:100 `0.4240`, Queue `107.4 / 10k` (`45.6 TP / 61.9 FP`)
    - `1.0% FPR`: Recall `0.6611`, Prec@1:100 `0.3482`, Queue `189.9 / 10k` (`66.1 TP / 123.8 FP`)
    - `5.0% FPR`: Recall `0.8278`, Prec@1:100 `0.1433`, Queue `577.8 / 10k` (`82.8 TP / 495.0 FP`)
    - Archetypes @5%FPR: `account_swap=0.8444`, `toggling=0.6222`, `derank_boost=0.9556`, `stealth_boost=0.8889`.
- **Frozen Real OpenDota Splices (`62` clean vs. `72` spliced) + Real Fast-Climb Smurf Proxy (`62` clean vs. `9` fast-climbers):**
  - On splices: `DiscontinuityBaseline` ROC-AUC `0.6630 [0.5717, 0.7553]` vs. **`UTB` `0.8061 [0.7363, 0.8759]`** (`Untuned XGBoost`: `0.8142 [0.7447, 0.8837]`).
  - On `9` real fast-climb smurf proxy positives (explicitly documented in `README.md` as an unverified proxy, not a confirmed ban label): `DiscontinuityBaseline` `0.6039 [0.4014, 0.7975]` vs. **`UTB` `0.7294 [0.5789, 0.8674]`** vs. `Unsupervised Baseline` `0.7849 [0.6433, 0.9015]`.
- **External Real Moderator-Ban Benchmark (Lichess `tosViolation`):**
  - Created `src/boost_detection/lichess.py`, `scripts/fetch_lichess.py`, `scripts/run_lichess_benchmark.py`, `tests/test_lichess.py`.
  - Discovered `7` real `tosViolation=true` accounts from opponent histories alongside `60` clean accounts (`data/real/lichess_labeled.jsonl`).
  - Trained strictly self-supervised on `30` unlabeled clean accounts and tested on `30` held-out clean vs. `7` real `tosViolation` bans:
    - `DiscontinuityBaseline`: ROC-AUC `0.7333 [0.4714, 0.9620]`, Recall@5%FPR `0.2857`.
    - **`UTB (Unboosting the Boosting)`:** **ROC-AUC `0.9619 [0.8951, 1.0000]`**, **PR-AUC `0.8677 [0.6714, 1.0000]`**, **Recall@5%FPR `0.8571` (`6/7`)**.
- **Tests Verified:** `python -m unittest discover -s tests -v` — **7/7 passed** (`12.869s`).

---

## Checkpoint 14 — Red-Flag Audit & Rigorous Fixes (Unseen Seed, Paired Bootstrap, Non-Leaking Proxies, Lichess Leak Fix)
- **Red Flags Addressed:**
  1. **Pillar 2 Hardening (`src/boost_detection/pillar2_graph.py`, `scripts/run_pillar2.py`):**
     - Added realistic hard negatives: `18` legitimate lopsided friend duos (Diamond+Bronze with `+6` to `+12` visible tier gaps, half recent-onset) and `10` friend duos on lucky hot streaks (`68%` WR), plus subtle `+2` tier duo-boosters (`64%` WR).
     - Fixed rank-inversion logic so lower-rank partners only trigger an alt-carry bonus when actually carrying (`acs_diff > 20` & `wr_lift > 0.08`), and subtracted expected ACS/K/D disparity explained by visible rank gaps (`14.0 * tier_diff`).
     - **Verified Hardened Pillar 2 (`133` clean vs. `42` collusion):** `ROC-AUC 0.9995 [0.9979, 1.0000]`, `PR-AUC 0.9984 [0.9938, 1.0000]`, Lopsided Diamond+Bronze FPR dropped `0.1944` $\rightarrow$ **`0.0278`**, Hot-Streak Friends FPR = **`0.3000`** (realistic failure mode documented).
  2. **Brand-New Unseen Valorant Test Cohort (`seed=987654321`, evaluated once) + Paired-Bootstrap Differences (`src/boost_detection/evaluate.py`, `scripts/run_pillar1.py`):**
     - Replaced `seed=42` eval reuse with fresh unseen `data/frozen/valorant_unseen_eval.jsonl` (`160` clean vs. `180` boosted).
     - **`UTB` (`0.9490 [0.9259, 0.9702]` ROC-AUC, `0.9579 [0.9379, 0.9759]` PR-AUC) Paired-Bootstrap (`n_boot=2000`):**
       - vs. `DiscontinuityBaseline` (`0.9001`): `dROC = +0.0489 [0.0152, 0.0841]` (`p=0.007`), `dPR = +0.0309 [0.0044, 0.0576]` (`p=0.025`).
       - vs. `Unsupervised Baseline` (`0.8757`): `dROC = +0.0733 [0.0331, 0.1127]` (`p<0.001`).
       - vs. `Untuned XGBoost` (`0.9413`): `dROC = +0.0077 [0.0004, 0.0158]` (`p=0.042`).
       - vs. `LogReg` (`0.9400`): `dROC = +0.0090 [-0.0136, 0.0326]` (`p=0.401`, not significant).
     - Recall@5%FPR: `0.8056` (`account_swap=0.9111`, `toggling=0.5111`, `derank_boost=0.9556`, `stealth_boost=0.8444`).
  3. **Removed Circular OpenDota Fast-Climb Proxy (`scripts/fetch_opendota_wl.py`, `scripts/run_real_opendota.py`):**
     - Replaced the leaky `wr_recent + dTier` proxy with external `/players/{id}/wl` lifetime game totals (`data/real/opendota_lifetime_wl.json`, `160` accounts). Only `N=3` active accounts qualified as `<= 800` lifetime games at `tier >= 18`, reported strictly as qualitative case studies (`od_1468473017`: `0.8109`, `od_825716415`: `0.6979`, `od_1283100957`: `0.3224`).
     - **Frozen OpenDota Splices (`65` clean vs. `60` spliced, disjoint verified):** `UTB` (`0.8079 [0.7314, 0.8831]`) significantly beat `DiscontinuityBaseline` (`+0.1259 [0.0578, 0.1964]`, `p<0.001`), `Unsupervised Baseline` (`+0.1879`, `p<0.001`), and `LogReg` (`+0.1294`, `p<0.001`), while `Untuned XGBoost` (`0.8444`) significantly beat `UTB` (`-0.0364 [-0.0692, -0.0047]`, `p=0.024`) because `MLP` (`0.39` meta weight) hurt on the smaller `1,792`-pair real dataset.
  4. **Lichess Server-Analysis Leak Found, Retracted & Fixed (`src/boost_detection/lichess.py`, `scripts/fetch_lichess.py`, `scripts/run_lichess_benchmark.py`):**
     - **Critical Finding:** Checkpoint 13's `0.9619` Lichess AUC was an artifact of `analysis.accuracy` / `acpl` presence leakage (`hs_pct` jumped from `0.304` clean to `0.459` `tosViolation` because opponents disproportionately request server computer analysis on suspected cheaters) plus $N=7$ small-sample noise.
     - Re-fetched `100` clean + `25` real `tosViolation` accounts using **strictly un-analyzed game fields** (`elo_perf`, `ratingDiff`, `pace`, `opening`, `status`), asserting strict `30` train / `70` eval clean disjointness, and adding `SingleFeatureBaseline` (`Elo Perf Jump`, `RatingDiff Surprise`).
     - **Un-analyzed Lichess Results (`70` clean vs. `25` `tosViolation` bans):**
       - `Single-Feature Elo Perf`: `0.5794 [0.4383, 0.7143]` (`TP=5/25`).
       - `Single-Feature RatingDiff`: `0.6674 [0.5245, 0.7954]` (`TP=8/25`).
       - `DiscontinuityBaseline`: **`0.7646 [0.6314, 0.8789]`** (`TP=12/25 = 48.0%`, `MWU p=4.6e-5`).
       - `UTB`: **`0.5960 [0.4508, 0.7366]`** (`TP=3/25 = 12.0%`, `MWU p=0.078`, Wilson 95% CI `[0.042, 0.300]`), losing to `DiscontinuityBaseline` (`dROC=-0.1686`, `p=0.015`). Confirms honestly that self-supervised chess account-swaps do not transfer to chess engine bans without move-time/engine features.

---

## Checkpoint 15 — Pillar 2 Expert-Rule Honesty, Single-Feature AUC Audit & Cliff Quantification
- **Framing Update (`README.md`):**
  - Explicitly documented Pillar 2 (`src/boost_detection/pillar2_graph.py`) as a hand-weighted **expert-rule heuristic** (not a trained ML model), removed simulator AUC as a real-world performance claim, and documented the exact un-analyzed Lichess $\rightarrow$ `MatchRecord` field mapping.
- **Added Hard Negative Subgroup (`simulate_party_ecosystem`) & Diagnostics (`scripts/run_pillar2.py`):**
  - Added `n_high_acs_50wr_duos=14` (`28` accounts: same-rank Duelist carry friend with `+120` ACS disparity at `50%` WR) without altering heuristic constants.
  - **Single-Feature Standalone ROC-AUC (`161` clean vs. `42` collusion):**
    - `unexpected_acs_diff`: All=`0.8191`, **DuoBoost-only=`0.9602`** (proving single-axis synthetic separation is still too easy).
    - `partner_mean_kd_diff (raw)`: All=`0.7239`, DuoBoost-only=`0.9274`.
    - `wr_lift`: All=`0.4659`, DuoBoost-only=`0.8886`.
    - `recent_onset_concentration`: All=`0.8258`, DuoBoost-only=`0.8820`.
    - `neg_tier_diff (-tier_diff)`: All=`0.7496`, DuoBoost-only=`0.8495`.
    - `derank_stack_score (party_surr)`: All=`0.7381`, DuoBoost-only=`0.5000`.
    - `shared_matches`: All=`0.4862`, DuoBoost-only=`0.4596`.
  - **Explicit Negative Subgroup FPR @ 5% Global Threshold (`thr=0.4143`):**
    - `lopsided_friends (Diamond+Bronze)` (`n=36`): **FPR=`0.0000`** (`mean_risk=0.1083`).
    - `high_acs_50pct_duos` (`n=28`): **FPR=`0.2857`** (`mean_risk=0.2945`, `max_risk=0.7747`) — matching the ~`31%` false-flip rate predicted by binomial sampling noise (`SE(wr_lift) ≈ 0.161`) across the `wr_lift > 0.08` cliff.

### Checkpoint 16 — Cliff Cross-Tab Verification, Beta Posterior & Abstain State, Legal Rank Spread, and README Claims/Retraction
- **Cross-tab of the `8/28` flagged `high_acs_50pct_duos`:** Checked `(flagged, wr_lift > 0.08)` -> `{(True, True): 4, (True, False): 4, (False, True): 2, (False, False): 18}` (all had `n_solo=30`). Only `4` of the `8` flags (`risk=0.714–0.775`) actually crossed the `wr_lift > 0.08` cliff; the other `4` (`risk=0.424–0.476`) had `wr_lift <= 0.067` (as low as `-0.233`) and were pushed past `thr5=0.4143` by `unexpected_acs_diff` (`127–130`) and `kd_diff`. Overclaiming all `8/28` as cliff flips was corrected.
- **Pillar 2 Core Refactor (`src/boost_detection/pillar2_graph.py`):**
  - Replaced the `wr_lift > 0.08` discontinuity and `-0.60` inversion bonus with exact numerical quadrature over the **Beta posterior** `P(p_shared > p_solo | k_shared, n_shared, k_solo, n_solo)` (`Beta(2, 2)` prior) via `beta_posterior_prob_gt`.
  - Added an explicit **abstain state** when partner `n_solo < min_solo_matches` (`6`): sets `abstained=True`, `abstain_reason="insufficient_solo_history"`, `confidence=0.50`, avoids any solo-history penalty, and compares duo shared wins against lobby-tier expected win rate `1 / (1 + exp(-0.42 * (competitive_tier - lobby_avg_tier)))`.
  - Updated `simulate_party_ecosystem` to enforce **legal Valorant Duo rank-spread limits** (`+2..+4` tiers for friends; removed illegal Diamond+Bronze duos), added `n_duo_only_clean=6` and `n_duo_only_boosted=4` test cohorts, and shifted boosted vs. clean ACS/WR gaps into continuous overlapping covariate distributions.
- **Pillar 2 Evaluation (`scripts/run_pillar2.py`, `217` accounts = `169` clean vs. `48` collusion; `201` non-abstained, `16` abstained):**
  - Overall (`n=217`): ROC-AUC `0.9766 [0.9477, 0.9959]`, PR-AUC `0.9559 [0.9106, 0.9883]`.
  - Non-abstained (`n=201`, `157` clean vs. `44` collusion): ROC-AUC `0.9737 [0.9421, 0.9951]`, PR-AUC `0.9498 [0.9011, 0.9860]`.
  - **Negative Subgroups (`@ thr=0.6011`):** `high_acs_50pct_duos (n=28)` FPR=`0.1429` (`mean_risk=0.3320`, CI roughly `5–33%`; threshold & score scale changed `0.4143 -> 0.6011`, and this subgroup was tuned on); `legal_rank_gap_friends (+2..+4) (n=32)` FPR `0.0625`; `hot_streak_friends (n=20)` FPR `0.1500`; `balanced_friends (n=32)` `0.0000`; `duo_only_clean (n=12)` `0.0000` (`abstain=1.00`); `solo_clean (n=45)` `0.0000`.
  - **Positive Subgroups (`@ thr=0.6011`):** `duo_boost_client (n=24)` Recall `0.8333`; `duo_only_boosted (n=4)` Recall `1.0000` (`abstain=1.00`); `derank_stack (n=20)` Recall `1.0000`.
- **Documentation & Tests:** Updated `README.md` with the Claims & Evidence Table (`Claim | Cohort & n | Result & 95% CI | Caveat`) and Lichess Retraction & Reframing (`n=25` overlapping CIs -> no evidence UTB beats baselines; stationary-engine label mismatch; `ratingDiff*0.012 -> hs_pct` surrogate). Verified `tests/test_pillar2.py` + full test suite.

### Checkpoint 17 — Project Freeze: Fresh-Seed One-Shot Evaluation (`seed=20261299`), Worst-Subgroup & Mix Sweep, and Single-Core Latency
- **Freeze Rule Applied:** Zero model weights, thresholds, or simulator parameters modified. Evaluated once on brand-new unseen `seed=20261299` via `scripts/run_final_freeze_eval.py`, saved to `outputs/freeze/fresh_seed_eval.json`.
- **Single-Core Inference Latency (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`):**
  - **Pillar 1 (`precompute_account_windows` + `UTBVerifier.scan_account`, `340` x `80` matches):** **`44.34 ms/account`** (**`22.6 accounts/sec/core`**).
  - **Pillar 2 (`score_party_collusion` graph + Beta posterior, `245` accounts):** **`0.373 ms/account`** (**`2683.6 accounts/sec/core`**).
- **Pillar 1 Fresh Seed (`seed=20261299`, `160` clean vs `180` boosted):**
  - `UTB`: ROC-AUC `0.9293 [0.9033, 0.9514]`, PR-AUC `0.9441 [0.9236, 0.9626]`, Recall@5%FPR `0.7611 [0.6222, 0.8389]`.
  - Paired bootstrap (`n_boot=2000`): `UTB - DiscontinuityBaseline (0.8999)`: `dROC=+0.0294 [0.0000, 0.0592] (p=0.05)`, `dR@5%=+0.1000 [-0.0444, 0.1946] (p=0.189)`; essentially ties `SelfSupervisedLogReg (0.9252, dROC=+0.0042, p=0.727)` and `UntunedXGBoost (0.9252, dROC=+0.0041, p=0.365)`.
- **Pillar 2 Fresh Seed (`seed=20261299`, `169` clean vs `48` collusion; `201` non-abstained):**
  - Overall: ROC-AUC `0.9657 [0.9323, 0.9915]`, PR-AUC `0.9385 [0.8877, 0.9823]`, Recall@5%FPR `0.8958 [0.7917, 0.9792]`; Non-abstained: ROC-AUC `0.9625 [0.9254, 0.9913]`.
  - **Pooled vs Worst-Subgroup FPR:** `0.5%` pooled `0.0059` vs worst `0.0357` (`high_acs_50pct_duos`); `1.0%` pooled `0.0118` vs worst `0.0714` (`high_acs_50pct_duos`); `2.0%` pooled `0.0237` vs worst `0.1000` (`hot_streak_friends`); `5.0%` pooled `0.0533` (`thr=0.5641`) vs worst `0.1500` (`hot_streak_friends`) and `0.1071` (`high_acs_50pct_duos`); `10.0%` pooled `0.1006` vs worst `0.2500`.
  - **Hard-Negative Share Sweep (`@ thr=0.5641`, `hard_fpr=0.1000`, `easy_fpr=0.0112`, `recall=0.8958`):** `30%` hard share -> weighted FPR `0.0379` (`Prec@1:100=0.1929`, `Queue=464.4/10k`); `47.3%` base -> `0.0533` (`0.1452`, `616.8/10k`); `50%` -> `0.0556` (`0.1399`, `640.2/10k`); `65%` -> `0.0689` (`0.1160`, `772.0/10k`); `80%` -> `0.0822` (`0.0991`, `903.8/10k`).
- **OpenDota Reference Wording Fixed:** Explicitly reframed as *"synthetically spliced real Dota 2 histories"* with paired `dROC=+0.1259 [0.0578, 0.1964] (p=0)` vs. `DiscontinuityBaseline`, explicitly stating **no evidence on real boosting bans**. Repository frozen at Checkpoint 17.

---

### Checkpoint 18 — Algorithmic Audit, Rank-Teleportation Leak Fix, Simulator Realism Hardening & Valorant Community Site
- **Real Bugs & Leaks Fixed:**
  1. **Rank-Teleportation Leak Removed (`src/boost_detection/datasets.py`, `src/boost_detection/utb.py`, `scripts/run_real_opendota.py`):** Added `_anchor_tier_context()` so spliced positive windows keep `competitive_tier` and `lobby_avg_tier` on the owner's continuous rank track instead of teleporting to the donor's tier. Added `10%` `same_account_form_surge` hard negatives in `datasets.py`.
  2. **UTB Calibration & Smoothing Fixes (`src/boost_detection/utb.py`, `src/boost_detection/features.py`):** Added `acs_two_regime_r2` (now truly **33** features), replaced zero-padded `np.convolve(..., mode="same")` with edge-safe `_causal_smooth_logits()`, preserved calibrated `meta_b` intercept (instead of overwriting with `0.0`), and added non-MLP blend candidates (`[1,0,0,0]`, `[0.85,0.15,0,0]`, `[0.80,0,0,0.20]`) so `MLP` doesn't drag down small real-data domains.
  3. **Pillar 2 Mathematical Fixes (`src/boost_detection/pillar2_graph.py`):** Fixed `acs_gate` to gate on `unexpected_acs_diff` (instead of raw `acs_diff`), replaced binomial-approximated abstain null with exact analytical `1 - beta_dist.cdf(p_exp, a1, b1)`, and added natural ACS variation to `balanced_friends`.
  4. **Simulator Realism Hardening (`src/boost_detection/simulator.py`):** Added sustained clean hot streaks (`24%` of clean accounts, 8–14 matches at `+0.9..+1.7` form), higher AR(1) persistence (`0.65`), and subtle `+1..+4` tier boosts.
- **Post-Audit Verified Results (`8/8` unit tests passed in `18.567s`):**
  - **Hardened Simulator (`seed=20261299`, `160` clean vs `180` boosted):** `UTB` ROC-AUC `0.8560 [0.8156, 0.8923]`, PR-AUC `0.8853`, Recall@5%FPR `0.5389` (`derank_boost 0.9778`, `account_swap 0.6667`, `stealth_boost 0.2889`, `toggling 0.2222`), significantly beating `DiscontinuityBaseline` (`+0.0682`, `p=0.003`) and `StatisticalAnomalyBaseline` (`+0.0633`, `p=0.009`).
  - **OpenDota Real Splices (Rank-Anchored, `65` clean vs `60` spliced):** `UTB` ROC-AUC `0.7568 [0.6704, 0.8359]`, Recall@5%FPR `0.2500` (`0.1000` @1%FPR) — now significantly beats `UntunedXGBoost` (`0.7079`, `+0.0488`, `p=0.004`) and `LogReg` (`+0.0779`, `p=0.010`).
  - **Un-analyzed Lichess (`70` clean vs `25` `tosViolation`):** `UTB` improved `0.5960 -> 0.7183 [0.5954, 0.8372]` (`MWU p=0.00063`, `TP=5/25`), beating `Elo Perf` (`+0.1389`, `p=0.026`), still trailing `DiscontinuityBaseline` (`0.7646`).
  - **Pillar 2 (`seed=20261299`, `169` clean vs `48` collusion):** Overall ROC-AUC `0.9460 [0.9085, 0.9741]`, Recall@5%FPR `0.7500`, `high_acs_50pct_duos` FPR dropped `0.1071 -> 0.0357`, `hot_streak_friends` FPR `0.2500`.
- **Website & Technical Paper Published (`site/`):** Created `site/index.html` (interactive Match Detective, Friend vs. Carry Simulator, Moderator Inbox Queue) and `site/paper.html` (candid engineering report), verified across desktop (`1440x900`) and mobile (`390x844`).

---

### Checkpoint 19 — Solo-Queue Isolation (`party_id is None`), Pillar 1 Abstain State & Multi-Scale Sequential Changepoints
- **Design Fixes Applied:**
  1. **Solo Trajectory Isolation & Abstain State (`src/boost_detection/model.py`, `datasets.py`, `utb.py`, `evaluate.py`, `dossier.py`):** Pillar 1 now scores strictly `party_id is None` solo matches (leaving `party_id` carries to Pillar 2) and emits an explicit `abstained=True` (`confidence=0.0`, `risk_score=0.0`) state when `n_solo < baseline_len + candidate_len` (`37`). Added `18%` clean party-switchers in `simulator.py` and unit tests in `tests/test_pillar1.py`.
  2. **Multi-Scale Windows & Sequential CUSUM (`src/boost_detection/features.py`, `utb.py`):** Expanded to `36` features (`short_4game_acs_z`, `short_4game_kd_z`, `acs_seq_cusum_z`), added an auxiliary `6`-match short-window XGBoost head, and added a full-trajectory sequential ACS/WR CUSUM detector (`_trajectory_sequential_cusum`).
- **Post-Edit Verified Results (`8/8` unit tests passed in `34.582s`):**
  - **Hardened Simulator (`seed=20261299`, `160` clean w/ party-switchers vs. `180` boosted):** `UTB` ROC-AUC `0.8543 [0.8113, 0.8928]`, PR-AUC `0.8889`, Recall@5%FPR `0.5889` (`toggling` `0.2222 -> 0.3778`, `account_swap 0.7778`, `derank_boost 0.8667`, `stealth_boost 0.3333`), beating `DiscontinuityBaseline` (`0.7857`, `p=0.006`), `LogReg` (`0.8179`, `p=0.037`), and `UntunedXGBoost` (`0.8242`, `p<0.0005`). Latency: `251.15 ms/account` (`4.0 accts/sec/core`).
  - **OpenDota Real Histories (`31` clean vs. `15` solo-only splices; `34` party-heavy accounts abstained):** `UTB` ROC-AUC `0.8968 [0.7935, 0.9763]`, Recall@5%FPR `0.4000` (`toggling 0.40`), `1` of `3` qualitative smurf checks abstained at `n_solo=16 < 37`.
  - **Lichess Un-Analyzed (`70` clean vs. `25` `tosViolation`):** `UTB` `0.6806 [0.5480, 0.8069]` (MWU `p=0.00383`), trailing `DiscontinuityBaseline` (`0.7674`, `dPR=-0.1658`, paired `p=0.024`).
- **Paper & Site Updated (`site/paper.html`, `site/index.html`, `site/js/data.js`):** Documented Checkpoint 19 metrics alongside base-rate precision and missing IP/HWID/input-biometric limits.
- **Unseen Post-Audit One-Shot Evaluation (`seed=20261214`, zero hyperparameter/threshold edits) & External-Review Polish:**
  - **Pillar 1 (`seed=20261214`, `160` clean vs. `180` boosted):** `UTB` ROC-AUC `0.8587 [0.8201, 0.8924]`, PR-AUC `0.8790 [0.8445, 0.9107]`, Recall@5%FPR `0.4944 [0.3667, 0.6278]`. On this genuinely unseen seed, `UTB` ties `SelfSupervisedLogReg` (`0.8496`, `p=0.583`, R@5% `0.5611`), `UntunedXGBoost` (`0.8443`, `p=0.134`), and `DiscontinuityBaseline` (`0.8227`, `p=0.091`), while beating `StatisticalAnomalyBaseline` on ROC-AUC (`0.8025`, `p=0.017`, uncorrected). Single-core latency: `170.81 ms/account` for `UTB` (`5.9 accts/sec/core`) vs. `75.31 ms/account` end-to-end (`0.634 ms` scan-only) for `SelfSupervisedLogReg`.
  - **Pillar 2 (`seed=20261214`, `169` clean vs. `48` collusion):** ROC-AUC `0.9432 [0.8985, 0.9802]`, PR-AUC `0.9085 [0.8450, 0.9659]`, Recall@5%FPR `0.8542 [0.7292, 0.9375]`; operating-point queues `133.6` (`0.5%`), `196.3` (`1.0%`), `612.6` (`5.0%`). Latency `0.833 ms/account` (`1200.6 accts/sec/core`).
  - **Paper & PDF Polish (`site/paper.html`, `site/utb-technical-report.pdf`):** Shortened Abstract (~150 words), added `Raj (aka noa)` author & `https://github.com/raaajjjjj` BibTeX URL (removing localhost rewrite in `site/js/paper.js`), dropped sub-`3.23%` OpenDota rows (`1/31` min resolution), cut noisy `40% vs 0%` claim, added Pillar 2 post-freeze shift & latency progression explanations, verified all 9 references live, and regenerated `site/utb-technical-report.pdf`.




