// Verified data snapshots from outputs/freeze/fresh_seed_eval.json,
// outputs/pillar1/top_flagged_dossiers.json, outputs/pillar2/pillar2_summary.json,
// outputs/opendota_real/benchmark_summary.json, and outputs/lichess_real/lichess_benchmark_summary.json.

window.UTB_DATA = {
  headlineMetrics: {
    unseenValorantRocAuc: 0.8587,
    unseenValorantPrAuc: 0.8790,
    unseenValorantRecall5: 0.4944,
    pillar1LatencyMs: 170.81,
    pillar2RocAuc: 0.9432,
    pillar2LatencyMs: 0.833,
    openDotaSplicesRocAuc: 0.8968,
    lichessUnanalyzedRocAuc: 0.6806
  },

  // Match-by-match Detective scenarios anchored to real dossier evidence
  detectiveCases: {
    honest_drift: {
      title: "Honest Player Switching Agents & Playing Late Weekends",
      tag: "Clean Account",
      badgeClass: "badge-green",
      riskScore: 0.14,
      changepointMatch: null,
      verdictPlain:
        "No takeover detected. Even though this player tried a new Duelist agent and queued later on weekends, their underlying aim, damage consistency, and win-rate surprise stayed within their normal range.",
      evidencePlain: [
        "Score stayed steady around their usual ~212 ACS (+0.18 SD, completely normal).",
        "Weekend hours shifted by ~2.5 hours, but performance and K/D did not jump.",
        "No sudden win-streak shock against higher-rated lobbies."
      ],
      // 40-match representative ACS & expected baseline
      acs: [208, 195, 224, 210, 188, 215, 229, 202, 198, 218, 222, 205, 191, 214, 232, 209, 201, 216, 225, 194, 219, 228, 207, 199, 212, 236, 218, 204, 221, 230, 211, 206, 227, 215, 202, 224, 219, 209, 221, 216],
      baselineMean: 211
    },
    account_swap: {
      title: "Solo Account Swap (eval_account_swap_0000)",
      tag: "Flagged CRITICAL — Risk 0.992",
      badgeClass: "badge-red",
      riskScore: 0.9923,
      changepointMatch: 24,
      verdictPlain:
        "Strong account takeover signal around Match 24 (Match #39 in full 80-game log). Multiple habits shifted together.",
      evidencePlain: [
        "Performance jump: role-adjusted ACS +0.53 SD, K/D +1.03 SD, Headshot% +1.56 SD.",
        "Play hours shifted by 5.2 hours on average (different timezone / schedule).",
        "92% of matches switched to agents this account almost never played before.",
        "Note: on unseen post-audit simulator seed 20261214, 60.0% of all solo swaps are caught at 5% false alarms."
      ],
      acs: [189, 176, 202, 194, 181, 196, 184, 205, 179, 191, 188, 199, 182, 195, 190, 201, 185, 192, 178, 197, 186, 193, 188, 258, 274, 265, 289, 252, 271, 294, 261, 282, 257, 298, 269, 276, 288, 259, 292, 279],
      baselineMean: 190
    },
    derank_boost: {
      title: "Throw-Then-Boost (eval_derank_boost_0033)",
      tag: "Flagged CRITICAL — Risk 0.989",
      badgeClass: "badge-red",
      riskScore: 0.9894,
      changepointMatch: 22,
      verdictPlain:
        "Classic derank-then-boost pattern: a burst of fast surrenders and short losses dropped the account's MMR, followed immediately by a +24.8% win-rate surge.",
      evidencePlain: [
        "Pre-surge throwing: 50% short losses and 40% early surrenders right before the takeover.",
        "Performance jump: ACS +0.85 SD, K/D +0.55 SD, Headshot% +1.59 SD.",
        "Play hours shifted by 3.9 hours; 50% matches on previously unplayed agents.",
        "Win rate jumped +24.8% above expected lobby odds (80.0% recall on unseen seed 20261214)."
      ],
      acs: [195, 188, 204, 191, 199, 186, 201, 193, 145, 128, 118, 134, 122, 112, 129, 119, 131, 115, 126, 138, 121, 274, 292, 265, 304, 281, 298, 275, 309, 286, 269, 297, 302, 278, 291, 305, 279, 295, 289, 301],
      baselineMean: 194
    },
    toggling: {
      title: "On-and-Off Toggling (Hardest Case to Catch)",
      tag: "Modest — 35.6% Recall @ 5% FPR",
      badgeClass: "badge-amber",
      riskScore: 0.68,
      changepointMatch: 18,
      verdictPlain:
        "The owner and booster alternate playing in short 3–4 game blocks. Multi-scale (6- and 12-match) windows plus sequential CUSUM reach 35.6% recall at 5% false alarms on unseen seed 20261214, leaving short blocks close to natural variance.",
      evidencePlain: [
        "Alternating blocks of ~185 ACS (owner) and ~285 ACS (booster) create bimodal swings.",
        "6-match short windows + sequential ACS CUSUM catch sharper bursts without waiting 12 games.",
        "Still only catches 35.6% @ 5% FPR on unseen seed 20261214—reported openly as a limit."
      ],
      acs: [186, 194, 179, 192, 185, 201, 188, 195, 181, 190, 184, 197, 189, 193, 182, 196, 187, 278, 291, 272, 184, 191, 178, 285, 294, 269, 189, 183, 195, 281, 290, 274, 187, 192, 180, 286, 293, 271, 188, 194],
      baselineMean: 189
    }
  },

  // Pillar 2 interactive presets matching Checkpoint 17 subgroup behavior
  duoPresets: {
    balanced: {
      label: "Matched-Skill Friends",
      note: "Equal ranks playing together regularly.",
      nShared: 26,
      kShared: 13,
      nSolo: 34,
      kSolo: 17,
      partnerAcsGap: 18,
      tierDiff: 0,
      surrenderRate: 0.03
    },
    skilled_50wr: {
      label: "Cracked Friend (50% Wins)",
      note: "High-fragging Duelist friend, but overall win rate stays ~50%.",
      nShared: 24,
      kShared: 12,
      nSolo: 30,
      kSolo: 15,
      partnerAcsGap: 118,
      tierDiff: 1,
      surrenderRate: 0.04
    },
    lucky_streak: {
      label: "Lucky 5-Win Streak Friends",
      note: "Normal friends on a hot weekend streak (68% recent WR).",
      nShared: 18,
      kShared: 12,
      nSolo: 30,
      kSolo: 15,
      partnerAcsGap: 34,
      tierDiff: 1,
      surrenderRate: 0.02
    },
    duo_boost: {
      label: "Hidden Alt Carry (Duo Boost)",
      note: "Lower-rank alt suddenly hard-carrying +20% win lift.",
      nShared: 22,
      kShared: 17,
      nSolo: 28,
      kSolo: 13,
      partnerAcsGap: 145,
      tierDiff: -3,
      surrenderRate: 0.03
    },
    duo_only: {
      label: "New Duo (No Solo History)",
      note: "Only played 2 solo games—too little history to judge.",
      nShared: 20,
      kShared: 13,
      nSolo: 2,
      kSolo: 1,
      partnerAcsGap: 88,
      tierDiff: -1,
      surrenderRate: 0.03
    }
  },

  // Frozen Pillar 2 operating points (unseen post-audit seed=20261214)
  operatingPoints: [
    { label: "Ultra-Strict (0.5% FP)", fpr: 0.0059, recall: 0.7500, worstSubgroup: "high_acs_50pct_duos (3.6%)" },
    { label: "Strict (1.0% FP)", fpr: 0.0118, recall: 0.7917, worstSubgroup: "hot_streak_friends (5.0%)" },
    { label: "Balanced (2.0% FP)", fpr: 0.0237, recall: 0.8333, worstSubgroup: "high_acs_50pct_duos (10.7%)" },
    { label: "Wide Net (5.0% FP)", fpr: 0.0533, recall: 0.8542, worstSubgroup: "duo_only_clean (16.7%)" }
  ],

  // Archetypes filterable grid
  archetypes: [
    {
      id: "account_swap",
      category: "solo",
      name: "Solo Account Swap",
      plain: "Someone else logs into your solo-queue account to rank it up.",
      signals: ["Solo-only (ignores partyId)", "ACS / K/D / HS% jump", "Timezone & agent shift"],
      recall: "60.0% (unseen sim)",
      status: "Strongest solo signal"
    },
    {
      id: "derank_boost",
      category: "solo",
      name: "Derank-Then-Boost",
      plain: "Throwing matches to tank hidden MMR before a booster sweeps in.",
      signals: ["Early surrender burst", "Short 13–2 style losses", "Immediate WR surge"],
      recall: "80.0% (unseen sim)",
      status: "High confidence"
    },
    {
      id: "stealth_boost",
      category: "solo",
      name: "Stealth Boost (+1–3 Tiers)",
      plain: "Booster mimics the owner's favorite agents and exact play hours.",
      signals: ["Role-adjusted ACS P90 jump", "Multi-metric consensus", "Close to natural noise floor"],
      recall: "22.2% (unseen sim)",
      status: "Hard near +1 tier noise"
    },
    {
      id: "toggling",
      category: "solo",
      name: "On-and-Off Toggling",
      plain: "Owner and booster trade the account back and forth every few games.",
      signals: ["6-game short window head", "Sequential ACS CUSUM", "Two-regime block split R²"],
      recall: "35.6% (unseen sim)",
      status: "Hardest pattern"
    },
    {
      id: "duo_carry",
      category: "party",
      name: "Hidden Alt Duo Carry",
      plain: "A skilled player queues on a lower-ranked alt to carry a client.",
      signals: ["Beta posterior win-rate lift", "Rank-adjusted ACS gap", "Recent duo concentration"],
      recall: "85.4% (P2 @ 5% FP)",
      status: "Expert-rule triage"
    },
    {
      id: "duo_abstain",
      category: "party",
      name: "Duo-Only Abstain Guard",
      plain: "Friends who almost never queue solo—we pause instead of guessing.",
      signals: ["n_solo < 6 triggers Abstain", "Confidence capped at 0.50", "Exact Beta CDF vs lobby tier"],
      recall: "16.7% FP @ 5% (n=12)",
      status: "Fairness safeguard"
    }
  ]
};
