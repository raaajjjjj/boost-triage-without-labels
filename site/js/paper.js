(function () {
  "use strict";

  const themeBtn = document.getElementById("theme-toggle");
  const themeIcon = document.getElementById("theme-icon");
  function syncThemeUI() {
    const t = document.documentElement.getAttribute("data-theme") || "dark";
    if (themeIcon) themeIcon.textContent = t === "dark" ? "☀" : "☾";
  }
  syncThemeUI();
  themeBtn?.addEventListener("click", () => {
    const cur = document.documentElement.getAttribute("data-theme") || "dark";
    const next = cur === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    try { localStorage.setItem("utb-theme", next); } catch (_) {}
    syncThemeUI();
  });

  const progressBar = document.getElementById("scroll-progress");
  function updateProgress() {
    if (!progressBar) return;
    const h = document.documentElement.scrollHeight - window.innerHeight;
    const ratio = h > 0 ? Math.min(1, Math.max(0, window.scrollY / h)) : 0;
    progressBar.style.transform = "scaleX(" + ratio + ")";
  }
  window.addEventListener("scroll", updateProgress, { passive: true });
  updateProgress();

  const toast = document.getElementById("toast");
  function showToast(msg) {
    if (!toast) return;
    toast.textContent = msg;
    toast.classList.add("is-visible");
    setTimeout(() => toast.classList.remove("is-visible"), 3200);
  }

  const downloadPdfBtn = document.getElementById("download-pdf");
  downloadPdfBtn?.addEventListener("click", async (e) => {
    const href = downloadPdfBtn.getAttribute("href") || "./utb-technical-report.pdf";
    const filename = downloadPdfBtn.getAttribute("download") || "UTB-Boost-Detection-Technical-Report.pdf";
    if (!window.fetch || !window.URL?.createObjectURL) {
      showToast("Downloading PDF...");
      return;
    }
    e.preventDefault();
    try {
      const res = await fetch(href, { cache: "no-store" });
      if (!res.ok) throw new Error("HTTP " + res.status);
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 4000);
      showToast("Downloaded " + filename);
    } catch (_) {
      window.open(href, "_blank", "noopener");
      showToast("Opening PDF report...");
    }
  });

  document.getElementById("print-paper")?.addEventListener("click", () => window.print());

  document.getElementById("copy-bib")?.addEventListener("click", async () => {
    const txt = document.getElementById("bibtex-block")?.textContent || "";
    try {
      await navigator.clipboard.writeText(txt);
      showToast("BibTeX copied to clipboard.");
    } catch (_) {}
  });

  // TOC Scroll-spy
  const tocLinks = Array.from(document.querySelectorAll(".paper-toc a"));
  const sections = tocLinks
    .map((a) => document.querySelector(a.getAttribute("href")))
    .filter(Boolean);

  if ("IntersectionObserver" in window && sections.length) {
    const obs = new IntersectionObserver(
      (entries) => {
        entries.forEach((e) => {
          if (e.isIntersecting) {
            tocLinks.forEach((a) =>
              a.classList.toggle("is-active", a.getAttribute("href") === "#" + e.target.id)
            );
          }
        });
      },
      { rootMargin: "-20% 0px -65% 0px" }
    );
    sections.forEach((s) => obs.observe(s));
  }
})();
