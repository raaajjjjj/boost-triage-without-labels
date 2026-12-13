# Research Notes: How Lichess & Valorant Work in Cross-Domain Cheat & Booster Detection

## 1. Core Research Premise: Why Bridge Lichess and Valorant?

Building a machine learning detector for **cheating** and **account boosting** in **Valorant** hits a fundamental data bottleneck:
- **Valorant** has aggressive anti-cheat (Vanguard), but Riot Games does **not** publish a large, open dataset of confirmed cheaters/boosters with full historical match trajectories. Match history access (`val-match-v1`) is also gated behind Production API approval and Riot Sign-On (RSO) player opt-in.
- **Lichess** (open-source chess platform), by contrast, provides a public API with **real moderation ground-truth labels** (`tosViolation`) alongside complete timestamped game histories, rating trajectories, move-time cadences, and engine accuracy metrics.

**The Research Hypothesis:**  
Even though chess and tactical FPS games have completely different mechanics, **cheating and boosting are human/account-level behavioral phenomena**. They leave similar *domain-invariant* footprints in an account's time-series trajectory:
1. Sudden skill discontinuities relative to the account's own baseline.
2. Bimodal performance variance ("toggling" or alternating between real owner and booster/engine).
3. Behavioral context shifts (play hours/timezone, character/opening pool, queue patterns).
4. Abnormal rating velocity and win-streak surprise relative to opponent skill.

By training models on **real labeled trajectories from Lichess** using only **domain-invariant (normalized) trajectory features**, you can transfer or adapt the detector to flag anomalous Valorant accounts and generate structured investigation reports.

---

## 2. How Lichess Works (Source Domain — Real Labels)

### 2.1 Rating & Skill Tracking (Glicko-2)
Lichess rates players separately by speed/variant (`bullet`, `blitz`, `rapid`, `classical`, etc.) using **Glicko-2**, exposed inside the `perfs` object on `GET /api/user/{username}`:
- **`rating`**: Current numerical skill estimate for that pool.
- **`rd` (Rating Deviation)**: Uncertainty in the rating. Active players have low `rd` (e.g., `< 60`); inactive or newly erratic accounts have higher `rd`.
- **`prog` (Progress)**: Net rating change over recent games (typically the last ~12 games).
- **`prov` (Provisional)**: Boolean indicating too few games for a confident rating.

**Why this matters for detection:**  
When an account sits at a stable rating with low `rd` for hundreds of games and suddenly goes on a massive positive `prog` streak—or oscillates wildly—that anomaly is mathematically measurable via expected win probability vs. actual outcome.

### 2.2 Ground-Truth Labels (`tosViolation`)
On `GET /api/user/{username}` (and user objects), Lichess exposes:
- **`tosViolation`** (`true` / `false`): Indicates the account was flagged for violating Lichess Terms of Service.

> [!IMPORTANT]
> **Critical Research Nuance:** `tosViolation` is a **composite moderation label**. In Lichess, it covers multiple infractions:
> - **Engine assistance (cheating)**
> - **Sandbagging (intentional rating loss)**
> - **Rating manipulation / boosting / multi-accounting**
>
> Your pipeline should document this explicitly. You can optionally create heuristic sub-labels inside the `tosViolation` cohort (e.g., *high-accuracy / low-ACPL spike* $\rightarrow$ cheat-like; *deliberate loss streak followed by surge* $\rightarrow$ sandbagging/boost-like) to analyze whether your model separates sub-types.

### 2.3 Game-Level Telemetry (`GET /api/games/user/{username}`)
Lichess streams game histories in **NDJSON** (`application/x-ndjson`), where each line is one JSON game object:
- **Timestamps & Cadence:** `createdAt`, `lastMoveAt` (epoch ms) $\rightarrow$ derives play schedule (hour of day / timezone shifts), session length, and rest gaps.
- **Pool & Format:** `rated`, `variant`, `speed`, `perf` $\rightarrow$ controls for casual vs. rated pools.
- **Outcome & Rating Trajectory:** `status` (`mate`, `resign`, `outOfTime`, `draw`), `players.white` / `players.black` containing `rating`, `ratingDiff`, and `user`.
- **Optional Deep Signals (query params):**
  - `clocks=true`: Per-move remaining clock times $\rightarrow$ exposes unnatural, robotic move-time uniformity (classic engine signal) or abrupt pacing changes (different human playing).
  - `accuracy=true` & `evals=true`: Engine-computed accuracy % and centipawn evaluations (when server analysis exists) $\rightarrow$ measures sudden jumps in move quality.
  - `moves` / opening tags: Tracks shifts in opening repertoire (analogous to agent pool shifts in FPS).

---

## 3. How Valorant Works (Target Domain — Unlabeled / Weakly Labeled)

### 3.1 Rank, MMR, and Anti-Cheat Structure
Valorant separates what players see from what matchmaking uses:
- **Visible Rank (`competitiveTier`)**: Tiers from Iron through Radiant, updated via **RR (Rank Rating)** points after each competitive match.
- **Hidden MMR**: Riot's internal skill rating used for matchmaking and RR gain/loss sizing. When MMR $\gg$ visible rank (e.g., a smurf or booster), RR gains per win spike and losses shrink.
- **Vanguard (Anti-Cheat)**: Operates at the client/kernel level to detect memory/input cheats and triggers mid-match terminations ("Cheater Detected") or delayed ban waves. However, **boosting (account sharing or carried stacks)** does not trigger traditional binary-cheat signatures—making behavioral trajectory detection especially valuable.

### 3.2 Data Access & API Rules
1. **Official Riot API (`val-match-v1`, `val-ranked-v1`, `account-v1`):**
   - `val-ranked-v1` exposes public top-tier leaderboards without player sign-in.
   - `val-match-v1` (`/val/match/v1/matchlists/by-puuid/{puuid}` and `/val/match/v1/matches/{matchId}`) requires a **Production API Key** (temporary dev keys do not have access) **and** explicit **Riot Sign-On (RSO) OAuth opt-in** per player, with consent audit tracking. Pre-game opponent scouting is strictly prohibited by Riot policy.
2. **Research Collection Strategy:**
   - For compliant research, data comes from **RSO opt-in users**, **open/publicly released research datasets**, or **authorized tracker exports** structured around the `MatchDto` schema.

### 3.3 Match-Level Telemetry (`MatchDto` & `PlayerDto`)
Each Valorant match payload provides rich per-player and per-round structure:
- **`matchInfo`**: `matchId`, `mapId`, `queueID` (filter to `competitive`), `gameMode`, `seasonId`, `isCompleted`, match start/length timestamps.
- **`players` (`PlayerDto`)**:
  - `subject` (`puuid`), `gameName`, `tagLine`: Account identity.
  - `teamId`: `"Blue"` or `"Red"`.
  - `characterId`: **Agent played** (tracks role/agent pool shifts—e.g., a Sentinel/Controller main suddenly locking Reyna/Jett and dropping 30 kills).
  - `competitiveTier`: Rank tier during that match.
  - **`partyId`**: Shared UUID among players who queued together in a pre-made party. **Crucial for duo/stack boost detection** (e.g., tracking if an account suddenly queues with a suspiciously low-rank, high-K/D carry account).
  - `stats`:
    - `score` & `roundsPlayed` $\rightarrow$ **ACS** ($\text{score} / \text{roundsPlayed}$).
    - `kills`, `deaths`, `assists` $\rightarrow$ **K/D**, **KDA**, **KPR**.
    - `damage`: `damage`, `headshots`, `bodyshots`, `legshots` $\rightarrow$ **ADR** and **HS%**.
- **`teams` & `roundResults`**: Rounds won/lost, surrender status (useful for spotting intentional deranking/5-stack surrenders), economy, plants/defuses, and clutch/multi-kill rounds.

---

## 4. Cross-Domain Feature Mapping (How Lichess Transfers to Valorant)

To train on Lichess and evaluate/score on Valorant, **raw game-specific numbers cannot be fed directly** (a 2000 rating in chess is meaningless in Valorant, and ACS doesn't exist in chess). Instead, both pipelines map into a **Unified Behavioral Trajectory Schema**:

| Behavioral Concept | Lichess Source Signal | Valorant Target Signal | Domain-Invariant Feature (Model Input) |
| :--- | :--- | :--- | :--- |
| **Skill / Rank Proxy** | `rating` (Glicko-2) + `ratingDiff` | `competitiveTier` + win/loss RR proxy | Rolling rank velocity ($\Delta\text{rank} / N$ matches) & rank percentile |
| **Core Performance** | Move accuracy % / inverse ACPL | ACS ($\text{score}/\text{rounds}$), K/D, HS%, ADR | **Self-relative rolling $z$-score** vs. player's prior baseline window |
| **Inconsistency / Toggling** | High variance in accuracy or `clocks` across consecutive games | Bimodal ACS / HS% across consecutive matches | Rolling IQR, skewness, or bimodality index of performance $z$-scores |
| **Play Schedule Shift** | `createdAt` hour-of-day distribution | Match start timestamp hour-of-day distribution | **KL-divergence / Wasserstein distance** between baseline & recent play hours |
| **Repertoire / Style Shift** | Opening lines played (`moves` prefix) | Agent selection (`characterId` distribution) | Cosine distance or JS-divergence of character/opening usage |
| **Intentional Throwing** | Rapid `resign` losses (`status`), short move counts | Early surrenders, 0-impact fast losses, 5-stack throws | Derank streak detector (high-frequency short losses before a win surge) |
| **Social / Carry Signal** | Repeated matches / rating transfer patterns | **`partyId`** co-occurrence with high-performing alt/low-rank duo | Party-carry index (teammate performance disparity & repeated duo frequency) |
| **Outcome Surprise** | Win rate vs. Glicko-2 expected score | Win rate vs. lobby average `competitiveTier` | Cumulative **CUSUM / Page-Hinkley** surprise statistic |

---

## 5. End-to-End Pipeline Architecture

```mermaid
flowchart LR
    A["Lichess Collector<br/>(Clean + tosViolation)"] --> C["Unified Trajectory<br/>Normalizer"]
    B["Valorant Collector<br/>(Opt-in / Dataset)"] --> C
    C --> D["Domain-Invariant<br/>Feature Extractor<br/>(Rolling Z-scores, Change-Points,<br/>Schedule/Pool Shifts)"]
    D --> E["Model Training & Calibration<br/>(Trained on Lichess Labels)"]
    E --> F["Valorant Risk Scoring<br/>& Anomaly Clustering"]
    F --> G["Automated Report Generator<br/>(Cohort Metrics + Per-Account Dossiers)"]
```

### What Each Stage Gives Your Final Report
1. **Collection & Diagnostics:** Sample sizes, class balance (`tosViolation` vs. clean), match-count thresholds (e.g., requiring $\ge 30$–$50$ historical games to establish a baseline), and missing-data stats.
2. **Lichess Benchmark (Supervised Validation):** PR-AUC, ROC-AUC, Recall @ 1% FPR, and SHAP feature importance showing which trajectory signals actually detect real moderation violations.
3. **Domain Alignment Check:** Distribution comparison of normalized features between Lichess and Valorant to verify that scaling/z-scoring removes raw game differences.
4. **Valorant Inference & Case Studies (Target Validation):**
   - Risk score distribution across sampled Valorant accounts.
   - Precision/detection on any curated known-banned or known-boosted validation accounts.
   - **Per-Account Investigation Dossiers** showing the exact match-window change-point, sub-scores (*Performance Spike* vs. *Schedule/Agent Shift* vs. *Party Carry*), and human-readable explanations.
