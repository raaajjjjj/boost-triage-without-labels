(function () {
  "use strict";

  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  /* 1. Theme Toggle */
  const themeBtn = document.getElementById("theme-toggle");
  const themeIcon = document.getElementById("theme-icon");
  function syncThemeUI() {
    const t = document.documentElement.getAttribute("data-theme") || "dark";
    if (themeIcon) themeIcon.textContent = t === "dark" ? "☀" : "☾";
  }
  syncThemeUI();
  if (themeBtn) {
    themeBtn.addEventListener("click", () => {
      const cur = document.documentElement.getAttribute("data-theme") || "dark";
      const next = cur === "dark" ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      try { localStorage.setItem("utb-theme", next); } catch (_) {}
      syncThemeUI();
      if (typeof renderDetectiveChart === "function") renderDetectiveChart();
    });
  }

  /* 2. Scroll Progress & Reveal Animations */
  const progressBar = document.getElementById("scroll-progress");
  function updateProgress() {
    if (!progressBar) return;
    const h = document.documentElement.scrollHeight - window.innerHeight;
    const ratio = h > 0 ? Math.min(1, Math.max(0, window.scrollY / h)) : 0;
    progressBar.style.transform = "scaleX(" + ratio + ")";
  }
  window.addEventListener("scroll", updateProgress, { passive: true });
  updateProgress();

  const revealEls = document.querySelectorAll("[data-reveal]");
  if (!reducedMotion && "IntersectionObserver" in window) {
    const revObs = new IntersectionObserver(
      (entries) => {
        entries.forEach((e) => {
          if (e.isIntersecting) {
            e.target.classList.add("is-visible");
            revObs.unobserve(e.target);
          }
        });
      },
      { threshold: 0.12 }
    );
    revealEls.forEach((el) => revObs.observe(el));
  } else {
    revealEls.forEach((el) => el.classList.add("is-visible"));
  }

  /* 3. Pointer Spotlight Cards */
  document.querySelectorAll(".spotlight-card").forEach((card) => {
    card.addEventListener("pointermove", (e) => {
      const r = card.getBoundingClientRect();
      card.style.setProperty("--mx", e.clientX - r.left + "px");
      card.style.setProperty("--my", e.clientY - r.top + "px");
    });
  });

  /* 4. Animated Stat Counters */
  document.querySelectorAll("[data-count]").forEach((el) => {
    const rawAttr = el.getAttribute("data-count") || "0";
    const target = parseFloat(rawAttr);
    const suffix = el.getAttribute("data-suffix") || "";
    if (reducedMotion || target === 0) {
      el.textContent = rawAttr + suffix;
      return;
    }
    const decimals = rawAttr.includes(".") ? rawAttr.split(".")[1].length : 0;
    const start = performance.now();
    const dur = 900;
    function step(now) {
      const p = Math.min(1, (now - start) / dur);
      const eased = 1 - Math.pow(1 - p, 3);
      el.textContent = (target * eased).toFixed(decimals) + suffix;
      if (p < 1) requestAnimationFrame(step);
    }
    requestAnimationFrame(step);
  });

  /* 5. Lightweight WebGL2 / Canvas 2D Tactical Shader Backdrop */
  const heroCanvas = document.getElementById("hero-shader");
  if (heroCanvas) {
    const gl = heroCanvas.getContext("webgl");
    let visible = true;
    let raf = 0;
    let mx = 0.5;
    let my = 0.5;
    let tx = 0.5;
    let ty = 0.5;

    window.addEventListener("pointermove", (e) => {
      tx = e.clientX / Math.max(1, window.innerWidth);
      ty = 1.0 - e.clientY / Math.max(1, window.innerHeight);
    }, { passive: true });

    const io = new IntersectionObserver(([entry]) => {
      visible = entry.isIntersecting;
    });
    io.observe(heroCanvas);

    if (gl) {
      const vsSrc = "attribute vec2 p; void main(){ gl_Position = vec4(p, 0.0, 1.0); }";
      const fsSrc = `
        precision mediump float;
        uniform float u_time;
        uniform vec2 u_res;
        uniform vec2 u_mouse;
        void main() {
          vec2 uv = gl_FragCoord.xy / u_res;
          vec2 d = uv - u_mouse;
          float wave = sin(uv.x * 5.0 + u_time * 0.45) * cos(uv.y * 4.0 - u_time * 0.35);
          float pulse = exp(-dot(d, d) * 5.5);
          float grid = smoothstep(0.97, 1.0, abs(sin(uv.x * 28.0))) * 0.05;
          vec3 bg = vec3(0.04, 0.06, 0.09);
          vec3 crimson = vec3(0.92, 0.22, 0.30);
          vec3 cyan = vec3(0.18, 0.68, 0.94);
          vec3 col = bg + crimson * (0.14 + 0.09 * wave) + cyan * pulse * 0.30 + vec3(grid);
          gl_FragColor = vec4(col, 1.0);
        }
      `;
      function compile(type, src) {
        const s = gl.createShader(type);
        gl.shaderSource(s, src);
        gl.compileShader(s);
        return s;
      }
      const prog = gl.createProgram();
      gl.attachShader(prog, compile(gl.VERTEX_SHADER, vsSrc));
      gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, fsSrc));
      gl.linkProgram(prog);
      gl.useProgram(prog);

      const buf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
      const loc = gl.getAttribLocation(prog, "p");
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);

      const uTime = gl.getUniformLocation(prog, "u_time");
      const uRes = gl.getUniformLocation(prog, "u_res");
      const uMouse = gl.getUniformLocation(prog, "u_mouse");

      const resize = () => {
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        const r = heroCanvas.getBoundingClientRect();
        heroCanvas.width = Math.max(1, Math.floor(r.width * dpr));
        heroCanvas.height = Math.max(1, Math.floor(r.height * dpr));
        gl.viewport(0, 0, heroCanvas.width, heroCanvas.height);
      };
      new ResizeObserver(resize).observe(heroCanvas);
      resize();

      const draw = (t) => {
        if (visible && document.visibilityState === "visible") {
          mx += (tx - mx) * 0.06;
          my += (ty - my) * 0.06;
          gl.uniform1f(uTime, reducedMotion ? 0.0 : t * 0.001);
          gl.uniform2f(uRes, heroCanvas.width, heroCanvas.height);
          gl.uniform2f(uMouse, mx, my);
          gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
        }
        if (!reducedMotion) raf = requestAnimationFrame(draw);
      };
      raf = requestAnimationFrame(draw);
    }
  }

  /* 6. Command Palette & Mobile Drawer */
  const cmdDialog = document.getElementById("cmd-dialog");
  const cmdInput = document.getElementById("cmd-input");
  const cmdList = document.getElementById("cmd-list");
  const destinations = [
    { label: "How It Works (Two Simple Ideas)", href: "#how-it-works", tag: "Section" },
    { label: "Interactive: Match History Detective", href: "#detective", tag: "Demo" },
    { label: "Interactive: Friend vs. Carry Simulator", href: "#duo-sim", tag: "Demo" },
    { label: "Interactive: Moderator Inbox Queue", href: "#inbox-sim", tag: "Demo" },
    { label: "All 6 Boosting & Safeguard Patterns", href: "#archetypes", tag: "Guide" },
    { label: "Frequently Asked Questions", href: "#faq", tag: "FAQ" },
    { label: "Research Paper (Full Methods & Tables)", href: "./paper.html", tag: "Paper" },
    { label: "Paper: Lichess Leak Audit & Retraction", href: "./paper.html#lichess-audit", tag: "Paper" }
  ];

  function renderCmdList(q) {
    if (!cmdList) return;
    const term = (q || "").toLowerCase().trim();
    const matches = destinations.filter((d) => d.label.toLowerCase().includes(term) || d.tag.toLowerCase().includes(term));
    cmdList.innerHTML = "";
    matches.forEach((item) => {
      const li = document.createElement("li");
      const btn = document.createElement("button");
      btn.type = "button";
      btn.innerHTML = `<span>${item.label}</span><span class="kbd-pill">${item.tag}</span>`;
      btn.addEventListener("click", () => {
        cmdDialog.close();
        if (item.href.startsWith("#")) {
          document.querySelector(item.href)?.scrollIntoView({ behavior: reducedMotion ? "auto" : "smooth" });
        } else {
          window.location.href = item.href;
        }
      });
      li.appendChild(btn);
      cmdList.appendChild(li);
    });
  }

  if (cmdDialog) {
    document.getElementById("open-cmd")?.addEventListener("click", () => {
      renderCmdList("");
      cmdDialog.showModal();
      cmdInput?.focus();
    });
    document.getElementById("close-cmd")?.addEventListener("click", () => cmdDialog.close());
    cmdInput?.addEventListener("input", (e) => renderCmdList(e.target.value));
    cmdDialog.addEventListener("click", (e) => {
      if (e.target === cmdDialog) cmdDialog.close();
    });
    window.addEventListener("keydown", (e) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        if (cmdDialog.open) cmdDialog.close();
        else {
          renderCmdList("");
          cmdDialog.showModal();
          cmdInput?.focus();
        }
      }
    });
  }

  const mobDialog = document.getElementById("mobile-dialog");
  if (mobDialog) {
    document.getElementById("open-mobile-nav")?.addEventListener("click", () => mobDialog.showModal());
    document.getElementById("close-mobile-nav")?.addEventListener("click", () => mobDialog.close());
    mobDialog.querySelectorAll("a").forEach((a) => a.addEventListener("click", () => mobDialog.close()));
  }

  /* 7. Interactive Demo 1: Match History Detective */
  const DATA = window.UTB_DATA;
  let activeCaseKey = "honest_drift";
  const detCanvas = document.getElementById("detective-canvas");

  function renderDetectiveChart() {
    if (!detCanvas || !DATA) return;
    const item = DATA.detectiveCases[activeCaseKey];
    const ctx = detCanvas.getContext("2d");
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = detCanvas.getBoundingClientRect();
    detCanvas.width = Math.max(300, Math.floor(rect.width * dpr));
    detCanvas.height = Math.max(200, Math.floor(rect.height * dpr));
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const w = rect.width;
    const h = rect.height;
    const pad = { l: 42, r: 18, t: 22, b: 28 };
    const isDark = document.documentElement.getAttribute("data-theme") === "dark";
    const gridCol = isDark ? "rgba(255,255,255,0.08)" : "rgba(0,0,0,0.08)";
    const textCol = isDark ? "#98a2b3" : "#4b5263";
    const lineCol = item.changepointMatch ? (item.riskScore > 0.8 ? "#ff4655" : "#fbbf24") : "#34d399";

    ctx.clearRect(0, 0, w, h);

    const minY = 90;
    const maxY = 380;
    const xFor = (i) => pad.l + (i / (item.acs.length - 1)) * (w - pad.l - pad.r);
    const yFor = (v) => pad.t + (1 - (v - minY) / (maxY - minY)) * (h - pad.t - pad.b);

    ctx.strokeStyle = gridCol;
    ctx.fillStyle = textCol;
    ctx.font = "11px JetBrains Mono, monospace";
    [120, 200, 280, 360].forEach((val) => {
      const y = yFor(val);
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(w - pad.r, y);
      ctx.stroke();
      ctx.fillText(String(val), 6, y + 4);
    });

    // Baseline dashed average
    const baseY = yFor(item.baselineMean);
    ctx.save();
    ctx.setLineDash([5, 5]);
    ctx.strokeStyle = textCol;
    ctx.beginPath();
    ctx.moveTo(pad.l, baseY);
    ctx.lineTo(w - pad.r, baseY);
    ctx.stroke();
    ctx.restore();

    // Changepoint vertical pin
    if (item.changepointMatch !== null) {
      const cx = xFor(item.changepointMatch - 1);
      ctx.save();
      ctx.strokeStyle = "#ff4655";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(cx, pad.t);
      ctx.lineTo(cx, h - pad.b);
      ctx.stroke();
      ctx.fillStyle = "#ff4655";
      ctx.fillText("Shift Pin", Math.min(w - 68, cx + 6), pad.t + 12);
      ctx.restore();
    }

    // ACS Trajectory curve
    ctx.strokeStyle = lineCol;
    ctx.lineWidth = 2.6;
    ctx.beginPath();
    item.acs.forEach((v, i) => {
      const x = xFor(i);
      const y = yFor(v);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    ctx.fillStyle = textCol;
    ctx.fillText("Match 1", pad.l, h - 8);
    ctx.fillText("Match 40", w - 62, h - 8);
  }

  function selectDetectiveCase(key) {
    activeCaseKey = key;
    const item = DATA.detectiveCases[key];
    document.getElementById("detective-title").textContent = item.title;
    const badge = document.getElementById("detective-badge");
    badge.textContent = item.tag;
    badge.className = "badge " + item.badgeClass;
    document.getElementById("detective-verdict").textContent = item.verdictPlain;
    const clues = document.getElementById("detective-clues");
    clues.innerHTML = "";
    item.evidencePlain.forEach((line) => {
      const li = document.createElement("li");
      li.textContent = line;
      clues.appendChild(li);
    });

    document.querySelectorAll("#detective-tabs .pill-btn").forEach((btn) => {
      btn.setAttribute("aria-selected", String(btn.getAttribute("data-case") === key));
    });
    renderDetectiveChart();
  }

  document.querySelectorAll("#detective-tabs .pill-btn").forEach((btn) => {
    btn.addEventListener("click", () => selectDetectiveCase(btn.getAttribute("data-case")));
  });
  if (detCanvas) {
    selectDetectiveCase("honest_drift");
    new ResizeObserver(renderDetectiveChart).observe(detCanvas);
  }

  /* 8. Interactive Demo 2: Friend vs Carry Simulator */
  const slSharedWr = document.getElementById("sl-shared-wr");
  const slSoloN = document.getElementById("sl-solo-n");
  const slAcsGap = document.getElementById("sl-acs-gap");
  const slTierDiff = document.getElementById("sl-tier-diff");

  function computeDuoTriage() {
    if (!slSharedWr) return;
    const sharedWr = parseInt(slSharedWr.value, 10) / 100;
    const soloN = parseInt(slSoloN.value, 10);
    const acsGap = parseInt(slAcsGap.value, 10);
    const tierDiff = parseInt(slTierDiff.value, 10);

    document.getElementById("val-shared-wr").textContent = Math.round(sharedWr * 100) + "%";
    document.getElementById("val-solo-n").textContent = String(soloN);
    document.getElementById("val-acs-gap").textContent = (acsGap >= 0 ? "+" : "") + acsGap;
    document.getElementById("val-tier-diff").textContent = (tierDiff > 0 ? "+" : "") + tierDiff;

    const abstained = soloN < 6;
    const expectedAcsDiff = Math.max(0, -tierDiff * 14);
    const unexpectedAcs = Math.max(0, acsGap - expectedAcsDiff);

    // Smooth logistic approximation of Pillar 2 logic (educational mirror)
    const wrLift = abstained ? Math.max(0, sharedWr - 0.50) : Math.max(0, sharedWr - 0.50);
    const liftTerm = abstained ? Math.min(1, wrLift / 0.25) * 0.30 : Math.min(1, wrLift / 0.22) * 0.44;
    const acsTerm = Math.min(1, unexpectedAcs / 150) * 0.34;
    const tierTerm = tierDiff < 0 ? Math.min(1, (-tierDiff) / 4) * 0.22 : 0;
    const rawRisk = Math.min(0.98, Math.max(0.04, 0.08 + liftTerm + acsTerm + tierTerm));
    const confidence = abstained ? 0.50 : 1.0;

    const riskPct = Math.round(rawRisk * 100);
    const confPct = Math.round(confidence * 100);
    document.getElementById("duo-risk-pct").textContent = riskPct + "%";
    document.getElementById("duo-conf-pct").textContent = confPct + "%";

    const riskBar = document.getElementById("duo-risk-bar");
    const confBar = document.getElementById("duo-conf-bar");
    riskBar.style.width = riskPct + "%";
    confBar.style.width = confPct + "%";

    const badge = document.getElementById("duo-badge");
    const headline = document.getElementById("duo-headline");
    const explain = document.getElementById("duo-explain");

    if (abstained) {
      badge.className = "badge badge-amber";
      badge.textContent = "Paused (Abstained)";
      headline.textContent = "Not Enough Solo History — System Pauses";
      explain.textContent =
        "Because this partner has fewer than 6 solo matches, we cannot compare their duo win rate to a solo baseline. Confidence drops to 50% and the account is held out of automatic flags.";
      riskBar.style.background = "var(--amber)";
      confBar.style.background = "var(--amber)";
    } else if (rawRisk >= 0.60) {
      badge.className = "badge badge-red";
      badge.textContent = "Review Recommended";
      headline.textContent = "Suspected Hidden Carry / Boost Pattern";
      explain.textContent =
        "Win-rate lift, unexpected score disparity, and/or reverse rank gap all align. In production this goes into a human analyst's review queue.";
      riskBar.style.background = "var(--accent)";
      confBar.style.background = "var(--cyan)";
    } else if (rawRisk >= 0.38) {
      badge.className = "badge badge-amber";
      badge.textContent = "Borderline / Watch";
      headline.textContent = "Could Be a Lucky Streak or Cracked Friend";
      explain.textContent =
        "High scores without a sustained win-rate jump—or a short hot streak—keep risk below the strict review cutoff to avoid false bans.";
      riskBar.style.background = "var(--amber)";
      confBar.style.background = "var(--cyan)";
    } else {
      badge.className = "badge badge-green";
      badge.textContent = "Looks Normal";
      headline.textContent = "Consistent With Honest Friends";
      explain.textContent =
        "Shared win rate and score gaps look normal for friends queuing together.";
      riskBar.style.background = "var(--emerald)";
      confBar.style.background = "var(--emerald)";
    }
  }

  document.querySelectorAll("#duo-presets .pill-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const p = DATA.duoPresets[btn.getAttribute("data-preset")];
      if (!p) return;
      document.querySelectorAll("#duo-presets .pill-btn").forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
      slSharedWr.value = Math.round((p.kShared / p.nShared) * 100);
      slSoloN.value = p.nSolo;
      slAcsGap.value = p.partnerAcsGap;
      slTierDiff.value = p.tierDiff;
      computeDuoTriage();
    });
  });

  [slSharedWr, slSoloN, slAcsGap, slTierDiff].forEach((s) => s?.addEventListener("input", computeDuoTriage));
  computeDuoTriage();

  /* 9. Interactive Demo 3: Moderator Inbox Queue Simulator */
  let selectedOpIdx = 1;
  const slPrev = document.getElementById("sl-prev");
  function updateInboxSim() {
    if (!slPrev || !DATA) return;
    const boosters = parseInt(slPrev.value, 10);
    const clean = 10000 - boosters;
    const op = DATA.operatingPoints[selectedOpIdx];

    const tp = Math.round(boosters * op.recall);
    const fp = Math.round(clean * op.fpr);
    const prec = tp + fp > 0 ? (tp / (tp + fp)) * 100 : 0;

    document.getElementById("val-prev").textContent = boosters + " (" + (boosters / 100).toFixed(2) + "%)";
    document.getElementById("inbox-tp").textContent = String(tp);
    document.getElementById("inbox-fp").textContent = String(fp);
    document.getElementById("inbox-prec").textContent = prec.toFixed(1) + "%";
    document.getElementById("op-caveat").textContent =
      "Measured on frozen seed=20261299: pooled false alarms = " +
      (op.fpr * 100).toFixed(2) +
      "%, but hardest honest subgroup (" +
      op.worstSubgroup +
      ") gets flagged more often.";
  }

  document.querySelectorAll("#op-point-btns .pill-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      selectedOpIdx = parseInt(btn.getAttribute("data-op"), 10);
      document.querySelectorAll("#op-point-btns .pill-btn").forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
      updateInboxSim();
    });
  });
  slPrev?.addEventListener("input", updateInboxSim);
  updateInboxSim();

  /* 10. Archetypes Filterable Grid */
  const archGrid = document.getElementById("arch-grid");
  function renderArchetypes(filter) {
    if (!archGrid || !DATA) return;
    archGrid.innerHTML = "";
    DATA.archetypes
      .filter((a) => filter === "all" || a.category === filter)
      .forEach((a) => {
        const el = document.createElement("article");
        el.className = "card spotlight-card col-4";
        el.innerHTML = `
          <div style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem">
            <span class="badge ${a.id === "toggling" ? "badge-amber" : a.category === "solo" ? "badge-red" : "badge-cyan"}">${a.status}</span>
            <span class="mono" style="font-size:0.82rem;font-weight:600">${a.recall}</span>
          </div>
          <h3 style="margin-top:0.75rem">${a.name}</h3>
          <p class="muted" style="margin-top:0.45rem;font-size:0.92rem">${a.plain}</p>
          <ul style="padding-left:1.1rem;margin:0.75rem 0 0;font-size:0.86rem;color:var(--text-muted)">
            ${a.signals.map((s) => `<li>${s}</li>`).join("")}
          </ul>
        `;
        el.addEventListener("pointermove", (e) => {
          const r = el.getBoundingClientRect();
          el.style.setProperty("--mx", e.clientX - r.left + "px");
          el.style.setProperty("--my", e.clientY - r.top + "px");
        });
        archGrid.appendChild(el);
      });
  }
  document.querySelectorAll("#arch-filter .pill-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const f = btn.getAttribute("data-filter");
      document.querySelectorAll("#arch-filter .pill-btn").forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
      renderArchetypes(f);
    });
  });
  renderArchetypes("all");

  /* 11. Validated Community Form + Toast */
  const form = document.getElementById("community-form");
  const toast = document.getElementById("toast");
  function showToast(msg) {
    if (!toast) return;
    toast.textContent = msg;
    toast.classList.add("is-visible");
    setTimeout(() => toast.classList.remove("is-visible"), 4000);
  }
  if (form) {
    form.addEventListener("submit", (e) => {
      e.preventDefault();
      if (form.website_hp && form.website_hp.value) return;
      const handle = document.getElementById("f-handle");
      const notes = document.getElementById("f-notes");
      const errH = document.getElementById("err-handle");
      const errN = document.getElementById("err-notes");
      errH.textContent = "";
      errN.textContent = "";
      let ok = true;
      if (!handle.value || handle.value.trim().length < 3) {
        errH.textContent = "Please enter a handle (at least 3 characters).";
        ok = false;
      }
      if (!notes.value || notes.value.trim().length < 10) {
        errN.textContent = "Please include at least 10 characters describing the case.";
        ok = false;
      }
      if (!ok) return;
      form.reset();
      showToast("Feedback validated and saved locally in this demo session.");
    });
  }
})();
