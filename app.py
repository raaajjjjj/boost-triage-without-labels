"""Plain-English Interactive Explorer for UTB Boost Detection.

Launch with:
    streamlit run app.py

Designed so anyone (gamers, moderators, recruiters, or product teams) can inspect
how the detector spots boosted accounts, why false alarms happen, and how honest
uncertainty prevents punishing innocent friends—without altering any frozen models.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist
import streamlit as st

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from boost_detection.datasets import build_self_supervised_pairs
from boost_detection.loader import load_trajectories_from_jsonl
from boost_detection.pillar2_graph import (
    beta_posterior_prob_gt,
    build_party_graph,
    score_party_collusion,
    simulate_party_ecosystem,
)
from boost_detection.simulator import simulate_corpus
from boost_detection.utb import UTBVerifier

plt.rcParams.update(
    {
        "axes.edgecolor": "#444B5A",
        "axes.linewidth": 0.8,
        "figure.facecolor": "#0E1117",
        "axes.facecolor": "#161B22",
        "text.color": "#E6EDF3",
        "axes.labelcolor": "#C9D1D9",
        "xtick.color": "#8B949E",
        "ytick.color": "#8B949E",
        "grid.color": "#30363D",
    }
)

ARCHETYPE_LABELS: dict[str, str] = {
    "clean": "Honest Player (No Boosting)",
    "account_swap": "Account Swap (Someone else logged in to play)",
    "toggling": "On-and-Off Boosting (Booster only plays some matches)",
    "derank_boost": "Derank-Then-Boost (Throws games first, then dominates)",
    "stealth_boost": "Stealth Boost (Higher-skilled player hides by playing carefully)",
}

SUBGROUP_PLAIN: dict[str, str] = {
    "legal_rank_gap_friends": "Friends with a normal allowed rank gap",
    "high_acs_50pct_duos": "Skilled friend duo (high score, 50% wins)",
    "hot_streak_friends": "Normal friends on a lucky winning streak",
    "balanced_friends": "Matched-skill friends playing together",
    "duo_only_clean": "Clean friends who never play solo (paused)",
    "solo_clean": "Normal solo player",
    "duo_boost_client": "Boosted client carried by an alt account",
    "duo_only_boosted": "Boosted client with no solo history",
    "derank_stack": "5-player group losing on purpose to drop rank",
    "duo_booster_alt": "Suspected booster alt account",
}

MODEL_PLAIN: dict[str, str] = {
    "UTB": "Our Smart Detector (UTB)",
    "UTB (Unboosting the Boosting)": "Our Smart Detector (UTB)",
    "UntunedXGBoost": "Standard Tree AI (Untuned)",
    "SelfSupervisedLogReg": "Simple Linear AI",
    "StatisticalAnomalyBaseline": "Basic Stats Alarm",
    "DiscontinuityBaseline": "Simple Sudden-Spike Alarm",
    "Ablation: Detect Any Discontinuity": "Simple Sudden-Spike Alarm",
    "Unsupervised Baseline": "Basic Stats Alarm",
    "Self-Supervised LogReg": "Simple Linear AI",
    "Self-Supervised XGBoost (Untuned)": "Standard Tree AI (Untuned)",
    "Single-Feature RatingDiff Surprise": "Single-Number Rating Shortcut",
}


@st.cache_data
def load_json(rel_path: str) -> dict | list | None:
    p = ROOT / rel_path
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


@st.cache_data
def load_cohort_accounts(jsonl_rel: str, labels_rel: str) -> list:
    jp = ROOT / jsonl_rel
    lp = ROOT / labels_rel
    if not jp.exists():
        return []
    return load_trajectories_from_jsonl(jp, labels_path=lp if lp.exists() else None)


@st.cache_resource
def load_frozen_utb_model() -> UTBVerifier:
    """Load the frozen Pillar 1 detector without changing any settings."""
    train_accounts, _ = simulate_corpus(
        n_clean_train=300, n_eval_clean=0, n_eval_per_boost=0, n_matches=80, seed=42
    )
    pair_ds = build_self_supervised_pairs(
        train_accounts, baseline_len=25, candidate_len=12, pairs_per_account=8, seed=42
    )
    return UTBVerifier(
        baseline_len=25, candidate_len=12, stride=2, n_cv_splits=3, random_state=42
    ).fit(pair_ds, train_accounts=train_accounts)


@st.cache_data
def run_pillar2_ecosystem(seed: int, min_shared: int, min_solo: int) -> tuple:
    trajs, gt_labels = simulate_party_ecosystem(seed=seed)
    G = build_party_graph(trajs)
    results = score_party_collusion(
        trajs, min_shared_matches=min_shared, min_solo_matches=min_solo
    )
    return trajs, gt_labels, G, results


def _subgroup_key(aid: str) -> str:
    if aid.startswith("p2_lop_"):
        return "legal_rank_gap_friends"
    if aid.startswith("p2_hiacs50_"):
        return "high_acs_50pct_duos"
    if aid.startswith("p2_hot_"):
        return "hot_streak_friends"
    if aid.startswith("p2_fduo_"):
        return "balanced_friends"
    if aid.startswith("p2_duoonly_clean_"):
        return "duo_only_clean"
    if aid.startswith("p2_solo_"):
        return "solo_clean"
    if aid.startswith("p2_client_"):
        return "duo_boost_client"
    if aid.startswith("p2_duoonly_boost_u_"):
        return "duo_only_boosted"
    if aid.startswith("p2_derank_"):
        return "derank_stack"
    return "duo_booster_alt"


def _render_overview_tab() -> None:
    freeze = load_json("outputs/freeze/fresh_seed_eval.json")
    od_sum = load_json("outputs/opendota_real/benchmark_summary.json")
    li_sum = load_json("outputs/lichess_real/lichess_benchmark_summary.json")

    st.info(
        "**What this project does in plain English:** In games like Valorant, some players pay "
        "a much stronger player to log into their account (*Account Swap / Stealth Boost*) or duo "
        "with them on a hidden alt account (*Carry Partner*). Because game companies don't give out "
        "secret ban lists, we trained a system **without ban labels** to spot sudden changes in how "
        "an account plays—and built a second checker for suspicious duo partnerships.\n\n"
        "**Important honesty note:** None of these tests had access to official Riot ban records. "
        "Our tests measure realistic simulated games and real Dota 2 match histories mixed together; "
        "there is **no verified proof on confirmed real-world boosting bans yet.**"
    )

    if isinstance(freeze, dict):
        p1 = freeze["pillar1"]
        p2 = freeze["pillar2"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric(
            "Solo Account-Swap Detector",
            f"{p1['models']['UTB']['roc_auc']*100:.1f}%",
            "Separation score (100% = perfect, 50% = guess)",
        )
        c2.metric(
            "Checking Speed (Solo Checker)",
            f"{p1['latency_single_core']['accounts_per_sec_per_core']:.0f} players / sec",
            f"{p1['latency_single_core']['ms_per_account']:.1f} ms per player (1 CPU core)",
        )
        c3.metric(
            "Duo & Team Carry Checker",
            f"{p2['overall']['roc_auc']*100:.1f}%",
            "Rule-based partner score on simulator",
        )
        c4.metric(
            "Checking Speed (Duo Checker)",
            f"{p2['latency_single_core']['accounts_per_sec_per_core']:.0f} players / sec",
            f"{p2['latency_single_core']['ms_per_account']:.2f} ms per player (1 CPU core)",
        )

    dataset_choice = st.selectbox(
        "Which test would you like to inspect?",
        [
            "Test 1: Simulated Valorant Matches (Fresh Unseen Group)",
            "Test 2: Real Dota 2 Player Histories Spliced Together",
            "Test 3: Chess Cheaters Control Test (Why This Doesn't Fit Engine Bans)",
        ],
    )

    col_left, col_right = st.columns([1.2, 1.0])
    if dataset_choice.startswith("Test 1:") and isinstance(freeze, dict):
        models = freeze["pillar1"]["models"]
        diffs = freeze["pillar1"]["paired_diffs_vs_UTB"]
        rows = [
            {
                "Detector": MODEL_PLAIN.get(name, name),
                "Separation Score (%)": round(m["roc_auc"] * 100, 1),
                "Low Range (%)": round(m["roc_auc_ci95"][0] * 100, 1),
                "High Range (%)": round(m["roc_auc_ci95"][1] * 100, 1),
                "Boosters Caught (at 5% False Alarms)": f"{m['recall_at_5pct_fpr']*100:.1f}%",
            }
            for name, m in models.items()
        ]
        diff_rows = [
            {
                "Comparison": f"Our Detector minus {MODEL_PLAIN.get(k, k)}",
                "Difference (%)": round(v["delta_roc_auc"] * 100, 1),
                "lo": round(v["delta_roc_auc_ci95"][0] * 100, 1),
                "hi": round(v["delta_roc_auc_ci95"][1] * 100, 1),
                "Meaning": "Clear edge" if v["delta_roc_auc_ci95"][0] > 0 else "Essentially tied",
            }
            for k, v in diffs.items()
        ]
    elif dataset_choice.startswith("Test 2:") and isinstance(od_sum, dict):
        models = od_sum["spliced_real_5v5"]
        diffs = od_sum["splice_paired_diffs_vs_UTB"]
        rows = []
        for name, m in models.items():
            r5 = [pt for pt in m["fpr_curve"] if abs(pt["fpr_target"] - 0.05) < 1e-6][0]
            rows.append(
                {
                    "Detector": MODEL_PLAIN.get(name, name),
                    "Separation Score (%)": round(m["roc_auc"] * 100, 1),
                    "Low Range (%)": round(m["roc_auc_ci95"][0] * 100, 1),
                    "High Range (%)": round(m["roc_auc_ci95"][1] * 100, 1),
                    "Boosters Caught (at 5% False Alarms)": f"{r5['recall']*100:.1f}%",
                }
            )
        diff_rows = [
            {
                "Comparison": f"Our Detector minus {MODEL_PLAIN.get(k, k)}",
                "Difference (%)": round(v["delta_roc_auc"] * 100, 1),
                "lo": round(v["delta_roc_auc_ci95"][0] * 100, 1),
                "hi": round(v["delta_roc_auc_ci95"][1] * 100, 1),
                "Meaning": "Clear win" if v["delta_roc_auc_ci95"][0] > 0 else ("Other model wins" if v["delta_roc_auc_ci95"][1] < 0 else "Too close to call"),
            }
            for k, v in diffs.items()
        ]
    elif isinstance(li_sum, dict):
        models = li_sum["models"]
        diffs = li_sum["paired_bootstrap_diffs_vs_UTB"]
        rows = [
            {
                "Detector": MODEL_PLAIN.get(name, name),
                "Separation Score (%)": round(m["roc_auc"] * 100, 1),
                "Low Range (%)": round(m["roc_auc_ci95"][0] * 100, 1),
                "High Range (%)": round(m["roc_auc_ci95"][1] * 100, 1),
                "Boosters Caught (at 5% False Alarms)": f"{m['recall_at_5pct_fpr']*100:.1f}%",
            }
            for name, m in models.items()
        ]
        diff_rows = [
            {
                "Comparison": f"Our Detector minus {MODEL_PLAIN.get(k, k)}",
                "Difference (%)": round(v["delta_roc_auc"] * 100, 1),
                "lo": round(v["delta_roc_auc_ci95"][0] * 100, 1),
                "hi": round(v["delta_roc_auc_ci95"][1] * 100, 1),
                "Meaning": "Other baseline wins (label mismatch)" if v["delta_roc_auc_ci95"][1] < 0 else "Overlapping / No edge",
            }
            for k, v in diffs.items()
        ]
    else:
        st.warning("Saved benchmark files were not found.")
        return

    df_m = pd.DataFrame(rows)
    df_d = pd.DataFrame(diff_rows)

    with col_left:
        st.subheader("How Well Each Method Ranks Boosters vs. Honest Players")
        st.caption("100% = perfect separation, 50% = random guessing. White whiskers show the realistic uncertainty range.")
        fig, ax = plt.subplots(figsize=(7.2, 3.8))
        y_pos = np.arange(len(df_m))
        colors = ["#58A6FF" if "Our Smart Detector" in n else "#8B949E" for n in df_m["Detector"]]
        xerr_lo = df_m["Separation Score (%)"] - df_m["Low Range (%)"]
        xerr_hi = df_m["High Range (%)"] - df_m["Separation Score (%)"]
        ax.barh(y_pos, df_m["Separation Score (%)"], color=colors, height=0.55, alpha=0.88)
        ax.errorbar(
            df_m["Separation Score (%)"],
            y_pos,
            xerr=[xerr_lo, xerr_hi],
            fmt="none",
            ecolor="#F0F6FC",
            elinewidth=1.4,
            capsize=4,
        )
        ax.axvline(50.0, color="#F85149", linestyle=":", alpha=0.6, label="50% = Guessing")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(df_m["Detector"])
        ax.set_xlim(max(35.0, float(df_m["Low Range (%)"].min()) - 5.0), 102.0)
        ax.set_xlabel("Separation Score (%)")
        ax.grid(axis="x", linestyle="--", alpha=0.35)
        st.pyplot(fig, clear_figure=True)
        st.dataframe(df_m, width="stretch", hide_index=True)

    with col_right:
        st.subheader("Head-to-Head Difference Against Other Alarms")
        st.caption("Above 0% (green) means our detector did better. Crossing 0% (yellow) means the two are basically tied.")
        fig2, ax2 = plt.subplots(figsize=(6.4, 3.8))
        yd = np.arange(len(df_d))
        d_colors = [
            "#3FB950" if (lo > 0) else ("#F85149" if hi < 0 else "#D29922")
            for lo, hi in zip(df_d["lo"], df_d["hi"])
        ]
        ax2.axvline(0.0, color="#F0F6FC", linestyle="--", linewidth=1.0, alpha=0.7)
        ax2.errorbar(
            df_d["Difference (%)"],
            yd,
            xerr=[df_d["Difference (%)"] - df_d["lo"], df_d["hi"] - df_d["Difference (%)"]],
            fmt="o",
            color="#F0F6FC",
            ecolor="#58A6FF",
            elinewidth=1.8,
            capsize=5,
        )
        ax2.scatter(df_d["Difference (%)"], yd, color=d_colors, s=75, zorder=5)
        ax2.set_yticks(yd)
        ax2.set_yticklabels(df_d["Comparison"])
        ax2.set_xlabel("Score Difference (percentage points)")
        ax2.grid(axis="x", linestyle="--", alpha=0.35)
        st.pyplot(fig2, clear_figure=True)
        st.dataframe(
            df_d.rename(columns={"lo": "Low Range (%)", "hi": "High Range (%)"}),
            width="stretch",
            hide_index=True,
        )

    if dataset_choice.startswith("Test 3:"):
        st.warning(
            "**Why did chess look worse?** Most banned chess cheaters use a computer bot from Game 1—so "
            "their skill never suddenly jumps mid-account. Our tool specifically looks for *changes over time* "
            "(like a friend logging into your account halfway through a season). We openly retracted an earlier "
            "overclaimed tiny chess test (`n=7`) because of that mismatch."
        )


def _render_queue_simulator_tab() -> None:
    freeze = load_json("outputs/freeze/fresh_seed_eval.json")
    p1_full = load_json("outputs/pillar1/benchmark_summary.json")
    if not isinstance(freeze, dict):
        st.warning("Missing outputs/freeze/fresh_seed_eval.json")
        return

    st.subheader("What Does a Human Moderation Team Actually Deal With?")
    st.write(
        "Even a very accurate detector makes mistakes when real boosters are rare (say **1 in 100** players). "
        "Move the sliders below to see how many accounts land in a moderator's review inbox every day—and how "
        "many of those flagged players are actually innocent!"
    )

    c_ctrl1, c_ctrl2, c_ctrl3 = st.columns(3)
    prev_pct = c_ctrl1.slider("How common is boosting? (% of all players)", 0.2, 5.0, 1.0, 0.1)
    daily_accounts = c_ctrl2.select_slider(
        "Players checked every day", options=[1000, 5000, 10000, 50000, 100000], value=10000
    )
    hard_share = c_ctrl3.slider(
        "How many innocent players duo with a strong friend? (%)",
        min_value=10,
        max_value=85,
        value=47,
        step=5,
        help="Skilled friends and lucky winning streaks are the hardest innocent cases to tell apart from boosting.",
    )

    prev = prev_pct / 100.0
    p2_data = freeze["pillar2"]
    op_rows = p2_data["overall"]["operating_table"]

    subs = p2_data["negative_subgroups_at_thr5"]
    hard_names = {"high_acs_50pct_duos", "hot_streak_friends", "legal_rank_gap_friends"}
    hard_n = sum(subs[k]["n"] for k in hard_names)
    hard_fp = sum(subs[k]["n"] * subs[k]["fpr"] for k in hard_names)
    easy_n = sum(subs[k]["n"] for k in subs if k not in hard_names)
    easy_fp = sum(subs[k]["n"] * subs[k]["fpr"] for k in subs if k not in hard_names)
    hard_fpr = hard_fp / max(hard_n, 1)
    easy_fpr = easy_fp / max(easy_n, 1)
    p2_rec5 = [r for r in op_rows if abs(r["fpr_target"] - 0.05) < 1e-6][0]["recall"]

    share_f = hard_share / 100.0
    mixed_fpr = share_f * hard_fpr + (1.0 - share_f) * easy_fpr
    tp_daily = daily_accounts * prev * p2_rec5
    fp_daily = daily_accounts * (1.0 - prev) * mixed_fpr
    q_daily = tp_daily + fp_daily
    ppv = tp_daily / max(q_daily, 1e-9)

    st.success(
        f"**Daily Moderator Inbox (Duo Checker):** Out of **{daily_accounts:,}** players checked today, "
        f"**{q_daily:,.0f}** get flagged for review. Roughly **{tp_daily:,.0f}** are real boosters "
        f"and **{fp_daily:,.0f}** are innocent players — meaning **{ppv*100:.1f}%** of flagged alerts are real hits."
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Overall False Alarm Rate", f"{mixed_fpr * 100:.2f}%", "Percent of honest players flagged")
    m2.metric("Daily Review Inbox Size", f"{q_daily:,.0f} cases", f"Out of {daily_accounts:,} checked")
    m3.metric("Real Boosters Caught", f"{tp_daily:.0f} ({p2_rec5*100:.0f}%)", "Out of expected boosters")
    m4.metric("True Hit Rate in Inbox", f"{ppv * 100:.1f}%", "Higher = less wasted moderator time")

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Average False Alarms vs. Worst Group of Innocent Friends**")
        st.caption("Averages hide pain: friends on a hot streak get flagged up to 15% of the time at the 5% average setting.")
        df_op = pd.DataFrame(op_rows)
        fig, ax = plt.subplots(figsize=(6.4, 3.8))
        x = np.arange(len(df_op))
        w = 0.36
        ax.bar(x - w / 2, df_op["pooled_fpr"] * 100, w, label="Average Honest Player", color="#58A6FF")
        ax.bar(x + w / 2, df_op["worst_subgroup_fpr"] * 100, w, label="Worst Honest Subgroup", color="#F85149")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{v*100:.1f}% avg" for v in df_op["fpr_target"]])
        ax.set_xlabel("Chosen Sensitivity Setting")
        ax.set_ylabel("Honest Players Flagged (%)")
        ax.legend(facecolor="#161B22", edgecolor="#30363D")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        st.pyplot(fig, clear_figure=True)

    with col_b:
        st.markdown("**What Happens If More Skilled Friends Queue Together?**")
        st.caption("As the share of strong-partner duos rises, true hit rate in the moderator inbox drops.")
        shares = np.linspace(0.10, 0.85, 16)
        sweep_fpr = shares * hard_fpr + (1.0 - shares) * easy_fpr
        sweep_ppv = (prev * p2_rec5) / np.maximum(prev * p2_rec5 + (1.0 - prev) * sweep_fpr, 1e-9)
        fig2, ax2 = plt.subplots(figsize=(6.4, 3.8))
        ax2.plot(shares * 100, sweep_ppv * 100, marker="o", color="#3FB950", linewidth=2.0, label="Real Boosters in Inbox (%)")
        ax2.axvline(hard_share, color="#D29922", linestyle="--", label=f"Your Slider ({hard_share}%)")
        ax2.set_xlabel("Share of Honest Players with a Strong Friend (%)")
        ax2.set_ylabel("Real Boosters in Inbox (%)")
        ax2.legend(facecolor="#161B22", edgecolor="#30363D")
        ax2.grid(True, linestyle="--", alpha=0.35)
        st.pyplot(fig2, clear_figure=True)

    if isinstance(p1_full, dict) and "UTB (Unboosting the Boosting)" in p1_full:
        st.markdown("**Trade-Off Table for the Solo Account-Swap Detector (`UTB`)**")
        st.caption("Strict settings catch mostly real boosters with tiny inboxes; looser settings catch more boosters but create way more false alarms.")
        p1_rows = []
        for pt in p1_full["UTB (Unboosting the Boosting)"]["fpr_curve"]:
            rec = pt["recall"]
            fpr_eff = pt["fpr_target"]
            tp = daily_accounts * prev * rec
            fp = daily_accounts * (1.0 - prev) * fpr_eff
            p1_rows.append(
                {
                    "Strictness (False Alarm Target)": f"{fpr_eff*100:.1f}%",
                    "Boosters Caught": f"{rec*100:.1f}%",
                    "Real Boosters in Inbox": round(tp, 1),
                    "Innocent Players Flagged": round(fp, 1),
                    "Total Daily Inbox": round(tp + fp, 1),
                    "Real Hits in Inbox (%)": f"{(tp / max(tp + fp, 1e-9))*100:.1f}%",
                }
            )
        st.dataframe(pd.DataFrame(p1_rows), width="stretch", hide_index=True)


def _render_trajectory_inspector_tab() -> None:
    st.subheader("Read One Player's Match History Like a Detective")
    st.write(
        "Pick any account below to watch how its combat score, wins, and rank behave game by game. "
        "Notice how boosted accounts show a sudden shift—like someone completely different sat down at the keyboard."
    )
    cohort_choice = st.radio(
        "Choose Game Dataset",
        [
            "Simulated Valorant Matches (Unseen Test Group)",
            "Real Dota 2 Matches Spliced Between Two Players",
        ],
        horizontal=True,
    )
    if cohort_choice.startswith("Simulated"):
        accounts = load_cohort_accounts(
            "data/frozen/valorant_unseen_eval.jsonl",
            "data/frozen/valorant_unseen_eval_labels.json",
        )
        dossiers = load_json("outputs/pillar1/top_flagged_dossiers.json") or []
    else:
        accounts = load_cohort_accounts(
            "data/frozen/opendota_eval.jsonl",
            "data/frozen/opendota_eval_labels.json",
        )
        dossiers = load_json("outputs/opendota_real/top_flagged_dossiers.json") or []

    if not accounts:
        st.warning("Match history files not found on disk.")
        return

    dossier_map = {d["account_id"]: d for d in dossiers} if isinstance(dossiers, list) else {}
    acct_map = {a.account_id: a for a in accounts}

    prioritized = [aid for aid in dossier_map if aid in acct_map] + [
        a.account_id for a in accounts if a.account_id not in dossier_map
    ]
    selected_id = st.selectbox(
        "Pick a Player Account (Most Suspicious Cases Listed First)",
        prioritized,
        format_func=lambda aid: f"{aid} {'[FLAGGED CASE FILE]' if aid in dossier_map else ''}",
    )
    acct = acct_map[selected_id]
    ms = acct.sorted_matches()

    run_live = st.checkbox(
        "Show live game-by-game suspicion meter (~8 seconds to warm up the first time)",
        value=False,
    )
    scan_res = None
    if run_live:
        with st.spinner("Scanning this player's timeline..."):
            utb = load_frozen_utb_model()
        scan_res = utb.scan_account(acct)

    true_cp = acct.eval_label.changepoint_idx if acct.eval_label else None
    true_arch = acct.eval_label.archetype.value if acct.eval_label else "clean"
    dos = dossier_map.get(selected_id)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Matches Played", len(ms))
    c2.metric("True Story", ARCHETYPE_LABELS.get(true_arch, true_arch).split(" (")[0])
    c3.metric("Actual Shift Match #", str(true_cp) if true_cp is not None else "Never (Honest)")
    if scan_res is not None:
        c4.metric("Suspicion Score", f"{scan_res.risk_score*100:.1f}%", f"Guarded shift @ Match #{scan_res.predicted_changepoint_idx}")
    elif dos is not None:
        c4.metric("Suspicion Score", f"{dos['risk_score']*100:.1f}%", f"Detector spotted shift @ Match #{dos['predicted_changepoint_match_idx']}")
    else:
        c4.metric("Suspicion Score", "Tick box above", "To compute live curve")

    df_m = pd.DataFrame(
        {
            "match_idx": np.arange(len(ms)),
            "acs": [m.acs for m in ms],
            "won": [1 if m.won else 0 for m in ms],
            "tier": [m.competitive_tier for m in ms],
        }
    )
    df_m["acs_roll5"] = df_m["acs"].rolling(5, min_periods=1).mean()
    df_m["wr_roll8"] = df_m["won"].rolling(8, min_periods=1).mean()

    pred_cp = (
        scan_res.predicted_changepoint_idx
        if scan_res is not None
        else (dos["predicted_changepoint_match_idx"] if dos else None)
    )

    n_rows = 3 if scan_res is not None else 2
    fig, axes = plt.subplots(n_rows, 1, figsize=(10.5, 2.8 * n_rows), sharex=False)
    axes[0].plot(df_m["match_idx"], df_m["acs"], alpha=0.3, color="#58A6FF", label="Single-Game Performance")
    axes[0].plot(df_m["match_idx"], df_m["acs_roll5"], color="#58A6FF", linewidth=2.2, label="5-Game Average")
    if true_cp is not None:
        axes[0].axvline(true_cp, color="#F85149", linestyle="--", linewidth=1.8, label=f"Actual Changeover (Match {true_cp})")
    if pred_cp is not None:
        axes[0].axvline(pred_cp, color="#3FB950", linestyle=":", linewidth=2.2, label=f"Detector Guess (Match {pred_cp})")
    axes[0].set_ylabel("Combat Score (ACS)")
    axes[0].legend(loc="upper left", facecolor="#161B22", edgecolor="#30363D")
    axes[0].grid(True, linestyle="--", alpha=0.3)

    ax_wr = axes[1].twinx()
    axes[1].plot(df_m["match_idx"], df_m["tier"], color="#D29922", linewidth=2.0, label="In-Game Rank")
    ax_wr.plot(df_m["match_idx"], df_m["wr_roll8"] * 100, color="#A371F7", linewidth=1.8, label="Recent Win Rate %")
    axes[1].set_ylabel("Rank Tier (1-27)", color="#D29922")
    ax_wr.set_ylabel("Win Rate %", color="#A371F7")
    if true_cp is not None:
        axes[1].axvline(true_cp, color="#F85149", linestyle="--", linewidth=1.5)
    if pred_cp is not None:
        axes[1].axvline(pred_cp, color="#3FB950", linestyle=":", linewidth=2.0)
    axes[1].grid(True, linestyle="--", alpha=0.3)

    if scan_res is not None:
        splits = [p.split_idx for p in scan_res.timeline]
        scores = [p.score * 100 for p in scan_res.timeline]
        axes[2].plot(splits, scores, marker="o", markersize=4, color="#3FB950", linewidth=2.0, label="Suspicion Meter (%)")
        axes[2].set_ylim(0, 105)
        axes[2].set_ylabel("Suspicion (%)")
        axes[2].set_xlabel("Match Number")
        axes[2].legend(loc="upper left", facecolor="#161B22", edgecolor="#30363D")
        axes[2].grid(True, linestyle="--", alpha=0.3)
    else:
        axes[1].set_xlabel("Match Number")

    st.pyplot(fig, clear_figure=True)

    if dos is not None:
        st.markdown("**Plain-English Case Clues Found on This Account:**")
        for ev in dos["evidence"]:
            st.markdown(f"- {ev}")
    elif scan_res is not None:
        st.markdown("**Which Clue Groups Triggered Most?** *(0 = Normal, 1 = Extreme Shift)*")
        pretty_groups = {
            "Skill & Combat Jump": round(scan_res.group_scores.get("performance", 0.0), 2),
            "Hot/Cold Inconsistency": round(scan_res.group_scores.get("toggling", 0.0), 2),
            "Play-Time Shift": round(scan_res.group_scores.get("schedule", 0.0), 2),
            "New Characters/Agents": round(scan_res.group_scores.get("repertoire", 0.0), 2),
            "Unexpected Wins & Rank Climb": round(scan_res.group_scores.get("outcome_rank", 0.0), 2),
        }
        st.json(pretty_groups)


def _render_pillar2_graph_tab() -> None:
    st.subheader("Who's Playing Together? (Duo & Group Carry Web)")
    st.write(
        "Instead of looking at one account alone, this view draws lines between players who repeatedly queue "
        "in the same party—and shows when the detector **pauses** instead of guessing on players with too few solo games."
    )
    c1, c2, c3 = st.columns(3)
    seed = c1.number_input("Test World ID (Seed)", value=20261299, step=1)
    min_solo = c2.slider("Minimum Solo Games Needed Before Judging", 2, 15, 6)
    flag_thr = c3.slider("Alert Cutoff (Suspicion Score)", 0.20, 0.90, 0.56, 0.01)

    trajs, gt_labels, G, results = run_pillar2_ecosystem(int(seed), 3, int(min_solo))
    eval_ids = sorted(aid for aid, lbl in gt_labels.items() if lbl != "duo_booster_alt")

    filter_mode = st.selectbox(
        "Show Which Groups?",
        [
            "Flagged Pairs & Real Boosting Groups",
            "Tricky Innocent Friends (Skilled Duos & Lucky Streaks)",
            "Paused Accounts (Not Enough Solo History)",
        ],
    )

    if filter_mode.startswith("Flagged"):
        focus_nodes = {
            a
            for a in results
            if results[a].collusion_risk >= flag_thr or gt_labels.get(a, "clean") != "clean"
        }
    elif filter_mode.startswith("Tricky"):
        focus_nodes = {
            a
            for a in results
            if _subgroup_key(a)
            in {"high_acs_50pct_duos", "hot_streak_friends", "legal_rank_gap_friends"}
        }
    else:
        focus_nodes = {a for a in results if results[a].abstained}

    sub_nodes = set(focus_nodes)
    for n in list(focus_nodes):
        if n in G:
            sub_nodes.update(G.neighbors(n))
    H = G.subgraph(sorted(sub_nodes))

    col_graph, col_detail = st.columns([1.35, 1.0])
    with col_graph:
        st.markdown(f"**Party Connection Map (`{H.number_of_nodes()}` players connected by `{H.number_of_edges()}` partnerships)**")
        fig, ax = plt.subplots(figsize=(7.6, 5.2))
        pos = nx.spring_layout(H, seed=42, k=0.42)
        node_colors = []
        edgecolors = []
        for n in H.nodes():
            res = results[n]
            lbl = gt_labels.get(n, "clean")
            if lbl == "duo_booster_alt":
                node_colors.append("#A371F7")
            elif lbl != "clean":
                node_colors.append("#F85149")
            elif res.collusion_risk >= flag_thr:
                node_colors.append("#D29922")
            else:
                node_colors.append("#3FB950")
            edgecolors.append("#58A6FF" if res.abstained else "#F0F6FC")

        edge_widths = [max(0.8, min(4.5, H[u][v]["shared_matches"] / 6.0)) for u, v in H.edges()]
        nx.draw_networkx_edges(H, pos, width=edge_widths, edge_color="#8B949E", alpha=0.65, ax=ax)
        nx.draw_networkx_nodes(
            H,
            pos,
            node_size=150,
            node_color=node_colors,
            edgecolors=edgecolors,
            linewidths=1.4,
            ax=ax,
        )
        ax.set_title(
            "Red=Boosted | Purple=Carry Partner | Yellow=Innocent Mistake | Green=Innocent | Blue Ring=Paused",
            fontsize=8.3,
            color="#C9D1D9",
        )
        ax.axis("off")
        st.pyplot(fig, clear_figure=True)

    with col_detail:
        st.markdown("**Inspect One Player & Their Top Partner**")
        inspect_choices = sorted(focus_nodes) if focus_nodes else eval_ids
        chosen = st.selectbox("Select Player ID", inspect_choices)
        r = results[chosen]
        st.write(f"**Who they actually are:** {SUBGROUP_PLAIN.get(_subgroup_key(chosen), _subgroup_key(chosen))}")
        st.write(
            f"**Suspicion Score:** `{r.collusion_risk*100:.1f}%` | **Certainty:** `{r.confidence*100:.0f}%` | "
            f"**Status:** {'Paused (Too few solo games)' if r.abstained else 'Normal Review'}"
        )
        if r.top_partner is not None:
            tp = r.top_partner
            st.dataframe(
                pd.DataFrame(
                    [
                        {"Clue": "Main Partner", "Finding": tp.partner_id},
                        {"Clue": "Games Together vs. Alone", "Finding": f"{tp.shared_matches} together / {tp.solo_matches} alone"},
                        {
                            "Clue": "Win Rate Together vs. Alone",
                            "Finding": f"{tp.shared_win_rate*100:.0f}% together vs. {tp.solo_win_rate*100:.0f}% alone"
                            if tp.solo_win_rate is not None
                            else f"{tp.shared_win_rate*100:.0f}% together (No solo baseline)",
                        },
                        {"Clue": "Chance Together-Wins Are Real (Not Luck)", "Finding": f"{tp.beta_lift_prob*100:.1f}%"},
                        {"Clue": "Partner Extra Combat Score Gap", "Finding": f"{tp.unexpected_acs_diff:+.0f} points"},
                        {"Clue": "Partner Rank Minus Player Rank", "Finding": f"{tp.partner_tier_minus_target:+.1f} tiers"},
                    ]
                ),
                width="stretch",
                hide_index=True,
            )

    st.divider()
    st.subheader("Why Small Lucky Streaks Shouldn't Trigger Instant Bans")
    st.write(
        "Imagine two friends win **10 out of 15** games together (67%), while the player only won **14 out of 30** alone (47%). "
        "That looks like a +20% jump—but over just 15 games, coin-flip luck alone swings wildly! "
        "Try dragging the sliders below to watch how **sample size** changes our confidence that the boost is real."
    )
    b1, b2, b3, b4 = st.columns(4)
    k_sh = b1.slider("Wins Together", 0, 30, 10)
    n_sh = b2.slider("Total Games Together", max(1, k_sh), 30, max(15, k_sh))
    k_so = b3.slider("Wins Playing Solo", 0, 60, 14)
    n_so = b4.slider("Total Solo Games", max(1, k_so), 60, max(30, k_so))

    post_p = beta_posterior_prob_gt(k_sh, n_sh, k_so, n_so)
    raw_lift = (k_sh / n_sh) - (k_so / n_so)
    st.metric(
        "Confidence That Win Rate Really Jumped Together",
        f"{post_p*100:.1f}%",
        f"Raw difference: {raw_lift*100:+.1f}% (smooth curve—no sudden cliff)",
    )
    grid = np.linspace(0.01, 0.99, 200)
    fig_b, ax_b = plt.subplots(figsize=(8.8, 2.8))
    ax_b.plot(grid * 100, beta_dist.pdf(grid, 2 + k_sh, 2 + n_sh - k_sh), color="#58A6FF", linewidth=2.0, label="Likely True Win Rate Together")
    ax_b.plot(grid * 100, beta_dist.pdf(grid, 2 + k_so, 2 + n_so - k_so), color="#D29922", linewidth=2.0, label="Likely True Win Rate Alone")
    ax_b.fill_between(grid * 100, beta_dist.pdf(grid, 2 + k_sh, 2 + n_sh - k_sh), alpha=0.18, color="#58A6FF")
    ax_b.fill_between(grid * 100, beta_dist.pdf(grid, 2 + k_so, 2 + n_so - k_so), alpha=0.18, color="#D29922")
    ax_b.set_xlabel("Possible True Win Rate (%)")
    ax_b.set_ylabel("How Plausible")
    ax_b.legend(facecolor="#161B22", edgecolor="#30363D")
    ax_b.grid(True, linestyle="--", alpha=0.3)
    st.pyplot(fig_b, clear_figure=True)


def main() -> None:
    st.set_page_config(
        page_title="Can AI Spot Game Boosters? — Visual Explorer",
        layout="wide",
    )
    st.title("Can AI Spot Game Boosters Without Ban Lists?")
    st.caption(
        "A visual walkthrough of how we spot someone else taking over a player's account—and how we avoid falsely blaming skilled friends."
    )

    with st.expander("Quick Plain-English Guide (Click to Read First)"):
        st.markdown(
            """
- **What is Boosting?** Paying a much stronger player either to log into your account and rank it up for you (**Solo Account Swap**), or to team up with you on a hidden low-rank alt account (**Duo Carry**).
- **Why is it hard to catch?** Legitimate players go on lucky hot streaks, have bad days, or queue with a friend who plays a high-scoring role. If your alarm is too trigger-happy, innocent players flood customer support.
- **How our detector works:** Instead of training on secret ban lists, it learns what a normal single human looks like over time, then flags accounts whose gameplay, schedule, and character choices suddenly transform into someone else.
            """
        )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "1. Big Picture & Honesty Check",
            "2. Moderator Inbox Simulator",
            "3. Inspect One Player's History",
            "4. Team & Friend-Carry Map",
        ]
    )
    with tab1:
        _render_overview_tab()
    with tab2:
        _render_queue_simulator_tab()
    with tab3:
        _render_trajectory_inspector_tab()
    with tab4:
        _render_pillar2_graph_tab()


if __name__ == "__main__":
    main()
