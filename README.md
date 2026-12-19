# boost-triage-without-labels

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25168543.svg)](https://doi.org/10.5281/zenodo.25168543)

> **Technical Report (Zenodo Concept DOI):** [10.5281/zenodo.25168543](https://doi.org/10.5281/zenodo.25168543) · **PDF:** [site/utb-technical-report.pdf](site/utb-technical-report.pdf)

Technical report and code for evaluating account-boosting detection when confirmed ban labels are unavailable. Results are simulator, spliced-OpenDota and Lichess proxies, not production accuracy, and signals are for human review only.

Trust & Safety / Continuous Behavioral Authentication & Collusion Graph suite (**`UTB`: Unboosting the Boosting**) for studying account boosting, account sharing, toggling, stealth boosting, derank-then-boost, and duo/stack carries without ground-truth publisher ban labels.

## Core Architecture
1. **Pillar 1 — Self-Supervised Account-Swap Verification (`UTBVerifier`):**
   - Uses unlabeled 5v5 trajectories (`MatchRecord` / Valorant `MatchDto` schema) to construct `(baseline_window, candidate_window)` pairs (`same_account` + single-dimension drift hard negatives = `0` vs. spliced/stealth swaps & toggling blocks = `1`).
   - Extracts **36 behavioral features** (`src/boost_detection/features.py`) across 5 pillars (`performance`, `toggling`, `schedule`, `repertoire`, `outcome_rank`) with **corpus-calibrated role offsets** (`estimate_role_baselines`).
   - **`UTB` (`src/boost_detection/utb.py`):** Combines `GroupKFold`-tuned `XGBClassifier`, `MLPClassifier`, `LogisticRegression`, and an unsupervised divergence/CUSUM prior with strict OOF component pruning and account-level policy calibration (`_calibrate_account_policy`).
2. **Pillar 2 — Co-Queue `partyId` Carry Graph (`src/boost_detection/pillar2_graph.py`) [Expert-Rule Heuristic]:**
   - **Important:** Pillar 2 is an **expert-rule heuristic triage score** (hand-weighted rules over a `networkx` co-queue graph), **not** a trained ML model. Any AUC measured on our own synthetic generator (`simulate_party_ecosystem`) reflects rule-to-generator agreement and **must not** be read as real-world detection accuracy.
   - Tracks shared `partyId` win-rate lift, rank-adjusted ACS/K/D residual disparity, rank inversion, recent-onset concentration, and 5-stack surrender rates.
3. **Evaluation Rigor (`src/boost_detection/evaluate.py`):**
   - Disjoint unseen test seeds & frozen cohorts (`data/frozen/`).
   - **Stratified 95% bootstrap confidence intervals** (`n_boot=1000`) and **paired-bootstrap differences** (`n_boot=2000`) with two-sided $p$-values.
   - **5-point Recall @ FPR curve** (`0.5%`, `1%`, `2%`, `5%`, `10%` FPR) + **Precision & Review-Queue Size per 10,000 accounts at 1:100 (1%) prevalence**.
   - **`DiscontinuityBaseline`** ("Detect Any Discontinuity") and **`SingleFeatureBaseline`** ablations.

## Lichess $\rightarrow$ `MatchRecord` Mapping (Un-Analyzed Telemetry Only)
To avoid server-analysis presence leakage (`analysis.accuracy`/`acpl` are requested disproportionately on suspected cheaters), [lichess.py](src/boost_detection/lichess.py) maps strictly universally present Lichess fields:
- `createdAt` $\rightarrow$ `timestamp`
- `perf` / `speed` $\rightarrow$ `map_id` & `role`
- `opening.eco` $\rightarrow$ `character_id`
- `players.{color}.rating` & opponent rating (scaled `[700, 2500] -> [1, 27]`) $\rightarrow$ `competitive_tier` & `lobby_avg_tier`
- `winner == color` $\rightarrow$ `won`
- `status == "resign" and not won and n_moves <= 15` $\rightarrow$ `surrendered`
- `elo_perf = opp_rating + (+400 win / 0 draw / -400 loss)` $\rightarrow$ `acs` (`elo_perf / 8.0`, clipped `[50, 450]`)
- `pace * 22.0 + n_moves * 1.4` $\rightarrow$ `adr`
- `0.35 + ratingDiff * 0.012` $\rightarrow$ `hs_pct` (clipped `[0.05, 0.90]`)

> [!NOTE]
> **Honest Scope & Checkpoint 19 Post-Audit Summary:**
> - **Solo Trajectory Isolation & Abstain State (Fix #4):** Pillar 1 (`build_self_supervised_pairs`, `precompute_account_windows`, `UTBVerifier`) filters strictly to `party_id is None` solo-queue matches so legal party variance stops leaking into solo account-swap detection. Duo-heavy accounts with `n_solo < 37` (`baseline_len + candidate_len`) emit `abstained=True` (`confidence=0.0`, `risk_score=0.0`) and defer to Pillar 2 (`partyId` carry-graph).
> - **Multi-Scale Windows & Sequential CUSUM (Fix #3):** Expanded behavioral features to 36 dimensions (`short_4game_acs_z`, `short_4game_kd_z`, `acs_seq_cusum_z`) and paired the 12-match `UTB` trajectory with an auxiliary `candidate_len=6` XGBoost stream + trajectory-level sequential CUSUM (`_trajectory_sequential_cusum`). Simulator `toggling` recall rose from `22.22%` to `37.78%` at 5% FPR (`~2.4x` latency trade-off: `251.15 ms/account`), though `+1` tier stealth boosts (`33.33%` recall) remain close to the natural improvement noise floor.
> - **Does NOT Claim Confirmed Real-World Boosting Detection:** Neither Pillar 1 nor Pillar 2 has been validated against confirmed live boosting ban labels. No live Riot `val-match-v1` production data was accessed (requires Production API approval + RSO opt-in).
> - **Explicit Operational Limits (Not Fixable Externally):**
>   - **Base-Rate Precision at 1% Prevalence (Limit #2):** Even high AUC yields modest precision at `1%` prevalence (`0.3721` @ `0.5%` FPR, `0.2391` @ `1.0%` FPR, `0.1063` @ `5.0%` FPR on simulator; `0.0204` @ `1%` FPR on OpenDota solo splices). Practical deployment requires longitudinal per-account evidence accumulation, a two-stage cheap-to-expensive gate (`~1.26 ms` / heuristic pre-filter before `251 ms` multi-scale UTB), and a `0.5%–1.0%` FPR **human review queue — never auto-ban**.
>   - **Missing Telemetry (Limit #5):** Public match scorecards contain no IP, HWID, OS/client fingerprint, or mouse/input telemetry; external behavioral models cannot observe hardware swaps directly.

### Claims & Evidence Summary (Unseen Post-Audit `seed=20261214` & Audits)

| Claim | Cohort & Sample Size (`n`) | Result & 95% CI | Caveat / Scope |
|---|---|---|---|
| **Pillar 1: Zero-ban-label protocol & solo-isolated UTB on unseen simulator seed** | Hardened Valorant simulator (unseen post-audit `seed=20261214`, `160` clean incl. `18%` party-switchers, `180` boosted) | ROC-AUC `0.8587` `[0.8201, 0.8924]`, PR-AUC `0.8790` `[0.8445, 0.9107]`, Recall@5%FPR `0.4944` `[0.3667, 0.6278]` (`account_swap=0.6000`, `toggling=0.3556`, `derank=0.8000`, `stealth=0.2222`); ties `LogReg` (`0.8496`, `p=0.583`), `UntunedXGBoost` (`0.8443`, `p=0.134`), `Discontinuity` (`0.8227`, `p=0.091`); beats `StatisticalAnomaly` on ROC-AUC (nominally significant, uncorrected `p=0.017`) | Synthetic 5v5 generator; UTB ties simpler self-supervised baselines; `+1..+2` stealth boosts (`22.2%`) and toggling (`35.6%`) sit close to natural variance |
| **Pillar 1: Solo-only UTB on rank-anchored real Dota 2 splices** | Frozen OpenDota `v2` (`80` eval: `31` clean, `15` solo splices, `34` party-heavy abstained) | ROC-AUC `0.8968` `[0.7935, 0.9763]`, PR-AUC `0.7184`, Recall@target 5% (`achieved 2/31 = 6.5%` FPR) `0.4000` `[0.0000, 0.9333]` (Queue `678.7`); `Discontinuity` `0.9075` (`p=0.749`), `UntunedXGBoost` `0.8634` (`p=0.352`) | Synthetic solo splices across real Dota 2 players, **no evidence on real boosting bans**; `34/80` party-heavy accounts abstained to Pillar 2; wide CIs; sub-`3.2%` FPR omitted (`1/31 ≈ 3.23%` min step) |
| **Pillar 2: Party-graph heuristic + rank-adjusted ACS gate on unseen seed** | Hardened party ecosystem (unseen `seed=20261214`, `169` clean, `48` collusion) | Overall ROC-AUC `0.9432` `[0.8985, 0.9802]`, PR-AUC `0.9085` `[0.8450, 0.9659]`, Recall@5%FPR `0.8542` `[0.7292, 0.9375]`; `Prec@1:100=0.5615` @ `0.5%` / `0.4032` @ `1.0%` / `0.1394` @ `5.0%` | Expert-rule heuristic on our simulator; @ `5%` pooled FPR: `duo_only_clean` `16.7%`, `high_acs_50pct_duos` `14.3%`, `hot_streak_friends` `10.0%` |
| **External Smurf Check: Low-lifetime Dota 2 proxy accounts** | Live OpenDota `/players/{id}/wl` (`N=3` case studies) | Low-lifetime high-tier proxy accounts; solo-thin account (`n_solo=16 < 37`) cleanly emitted `abstained=True` | Qualitative case studies (`N=3`); no real boost labels |

### Operating Points at 1:100 Base Rate (Unseen `seed=20261214`)

| Detector | Target FPR (Pooled) | Recall `[95% CI]` | Prec @ 1:100 | Queue / 10k | Caveat |
|---|---:|---:|---:|---:|---|
| **Pillar 1 UTB (`seed=20261214`)** | `0.5% (0.63%)` | `0.2833 [0.1222, 0.4389]` | `0.3141` | `90.2` | Highest single-scan triage precision; misses `~72%` of boosts |
| **Pillar 1 UTB (`seed=20261214`)** | `1.0% (1.25%)` | `0.3444 [0.1500, 0.4778]` | `0.2177` | `158.2` | Practical single-scan review queue ceiling |
| **Pillar 1 UTB (`seed=20261214`)** | `5.0% (5.00%)` | `0.4944 [0.3667, 0.6278]` | `0.0908` | `544.4` | Unusable for autonomous enforcement (`~10` clean flags per catch) |
| **Pillar 2 Heuristic (`seed=20261214`)** | `0.5% (0.59%)` | `0.7500 [0.6042, 0.9167]` | `0.5615` | `133.6` | Strict human review queue threshold |
| **Pillar 2 Heuristic (`seed=20261214`)** | `1.0% (1.18%)` | `0.7917 [0.6458, 0.9167]` | `0.4032` | `196.3` | Balances recall vs. review burden |
| **Pillar 2 Heuristic (`seed=20261214`)** | `5.0% (5.33%)` | `0.8542 [0.7292, 0.9375]` | `0.1394` | `612.6` | Elevated `duo_only_clean` (`16.7%`) and `high_acs_50pct_duos` (`14.3%`) FPR |

### Single-Core Inference Latency (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`)

| Pipeline Stage | Workload Measured | Latency (`ms / account`) | Throughput (`accounts / sec / core`) |
|---|---|---:|---:|
| **Pillar 1 (`SelfSupervisedLogReg` on `seed=20261214`)** | `340` accounts x `80` matches | `75.31 ms` (`0.634 ms` scan-only) | `13.3 / sec` |
| **Pillar 1 (Checkpoint 19 multi-scale `UTBVerifier` on `seed=20261214`)** | `340` accounts x `80` matches | `170.81 ms` (up from `44.34 ms` C17 / `102.83 ms` C18) | `5.9 / sec` |
| **Pillar 2 (`score_party_collusion` co-queue graph + Beta posterior)** | `245` accounts (`seed=20261214`) | `0.833 ms` | `1200.6 / sec` |

### Lichess Retraction & Reframing

- **Retracted prior small-sample (`n=7`) claim:** Earlier `0.9619` AUC Lichess results suffered from tiny sample size (`7` positives) and server-analysis availability leakage (`analysis.accuracy` / `acpl`). Those prior numbers are **retracted**.
- **Un-analyzed out-of-domain benchmark (`70` clean vs. `25` `tosViolation`):** After removing server-analysis presence leakage and applying Checkpoint 19 solo multi-scale UTB, `UTB` scores `0.6806` ROC-AUC `[0.5480, 0.8069]`, PR-AUC `0.4887`, `TP=6/25 (0.240)`, MWU `p=0.003833`, while trailing `Self-Supervised XGBoost` (`0.7286`, paired `dROC=-0.0480`, `p=0.047`) and `DiscontinuityBaseline` (`0.7674`, paired `dPR=-0.1658`, `p=0.024`).
- **Interpretation (no overclaiming):** Because Lichess `tosViolation` is dominated by **stationary engine cheating** without a mid-history human takeover, and mapping `ratingDiff * 0.012 -> hs_pct` is a synthetic surrogate, a multi-scale regime-swap verifier is ill-suited for chess engine bans (negative transfer).

## Project Layout
- `src/boost_detection/schema.py` — `MatchRecord`, `AccountTrajectory`, `BoostArchetype`
- `src/boost_detection/simulator.py` — 5v5 Valorant-schema simulator (clean drift, `18%` party-switchers, 4 boost archetypes)
- `src/boost_detection/opendota.py` — Rate-limited OpenDota public API collector, 5v5 adapter, and `/wl` fetcher
- `src/boost_detection/lichess.py` — Public Lichess API collector & un-analyzed `tosViolation` adapter
- `src/boost_detection/features.py` — 36-feature behavioral divergence, short-window z-scores, sequential CUSUM & `RoleBaselines`
- `src/boost_detection/datasets.py` — Hardened zero-ban-label self-supervised pair generator (`solo_only=True`)
- `src/boost_detection/model.py` — `DiscontinuityBaseline`, `SingleFeatureBaseline`, `StatisticalAnomalyBaseline`, `SelfSupervisedSwapVerifier`, `make_abstained_scan`
- `src/boost_detection/utb.py` — Multi-scale `(6, 12)` + sequential CUSUM `UTBVerifier` (**`UTB`: Unboosting the Boosting**)
- `src/boost_detection/pillar2_graph.py` — `partyId` expert-rule carry-graph & 5-stack collusion heuristic
- `src/boost_detection/evaluate.py` — Abstain-aware bootstrap 95% CIs, paired-bootstrap differences, FPR curve, and 1:100 queue sizing
- `src/boost_detection/dossier.py` — JSON & Markdown investigator dossiers (including abstain deferral status)
- `app.py` — Read-only interactive Streamlit Trust & Safety Explorer (`streamlit run app.py`)
- `log.md` — Checkpoint-by-checkpoint project journey log

## Running
```powershell
python -m unittest discover -s tests -v
python scripts/run_pillar1.py
python scripts/run_real_opendota.py
python scripts/run_pillar2.py
python scripts/run_lichess_benchmark.py
python scripts/run_final_freeze_eval.py
streamlit run app.py
```
