// Timing correction: the OmniMMI clip of the paper's Figure 4, and the stage-by-stage numbers of Table 6.
(function () {
  const ES = window.ES, R = window.RESULTS;
  const svg = document.getElementById("tl-svg");
  if (!svg) return;
  const S = ES.svg;
  const T0 = 55, T1 = 105;                     // seconds shown, 0:55 to 1:45
  const X0 = 22, X1 = 578;
  const x = (t) => X0 + (X1 - X0) * (t - T0) / (T1 - T0);
  const EV = [74, 88];                         // the awaited event, 1:14 to 1:28

  // from the paper's Figure 4: the SFT model alerts at 1:05 (too early), again at 1:17, and at 1:34 (after the event);
  // the final model alerts once, at 1:14
  const RUNS = {
    sft: [
      { t: 65, kind: "early", label: "too early", text: "“A man is painting a portrait on the side of the road.”" },
      { t: 77, kind: "repeat", label: "again", text: "It alerts again." },
      { t: 94, kind: "late", label: "after the event", text: "And again, after the event is over." },
    ],
    ours: [
      { t: 74, kind: "ok", label: "once, inside the event", text: "“A man sits on a chair by the roadside, holding a paintbrush and working on a canvas …”" },
    ],
  };
  const COL = { early: "var(--bad)", repeat: "var(--warn)", late: "var(--bad)", ok: "var(--good)" };
  const out = document.getElementById("tl-out");

  function draw(which) {
    svg.innerHTML = "";
    // event window
    const ev = S("rect", { x: x(EV[0]), y: 30, width: x(EV[1]) - x(EV[0]), height: 70, rx: 8 }, svg);
    ev.style.fill = "color-mix(in srgb, var(--good) 14%, transparent)";
    ev.style.stroke = "var(--good)"; ev.style.strokeDasharray = "4 3";
    const evl = S("text", { x: (x(EV[0]) + x(EV[1])) / 2, y: 22, "text-anchor": "middle", "font-size": 13, "font-weight": 700 }, svg);
    evl.style.fill = "var(--good)"; evl.textContent = "event, 1:14–1:28";
    // filmstrip
    for (let t = T0; t < T1; t++) {
      const r = S("rect", { x: x(t) + 0.8, y: 56, width: (X1 - X0) / (T1 - T0) - 1.6, height: 26, rx: 2 }, svg);
      const inEv = t >= EV[0] && t < EV[1];
      r.style.fill = inEv ? "color-mix(in srgb, var(--good) 45%, var(--bg-sunk))" : "var(--bg-sunk)";
      r.style.stroke = "var(--line)";
    }
    // axis
    for (let t = T0 + 5; t <= T1; t += 10) {
      const tx = S("text", { x: x(t), y: 140, "text-anchor": "middle", "font-size": 12.5 }, svg);
      tx.style.fill = "var(--ink-3)"; tx.textContent = ES.fmt(t);
      const tk = S("line", { x1: x(t), x2: x(t), y1: 84, y2: 90 }, svg); tk.style.stroke = "var(--chart-axis)";
    }
    // alerts
    RUNS[which].forEach((a, i) => {
      const g = S("g", {}, svg);
      g.style.opacity = 0; g.style.transition = "opacity .35s, transform .35s";
      g.style.transform = "translateY(-6px)";
      const ln = S("line", { x1: x(a.t), x2: x(a.t), y1: 44, y2: 96 }, g); ln.style.stroke = COL[a.kind]; ln.style.strokeWidth = 3;
      const c = S("circle", { cx: x(a.t), cy: 44, r: 9 }, g); c.style.fill = COL[a.kind];
      const tt = S("text", { x: x(a.t), y: 48, "text-anchor": "middle", "font-size": 11, "font-weight": 800 }, g); tt.style.fill = "#fff"; tt.textContent = a.kind === "ok" ? "✓" : "!";
      const lb = S("text", { x: x(a.t), y: 116, "text-anchor": a.t < 60 ? "start" : a.t > 100 ? "end" : "middle", "font-size": 12.5, "font-weight": 700 }, g);
      lb.style.fill = COL[a.kind]; lb.textContent = `${ES.fmt(a.t)} · ${a.label}`;
      setTimeout(() => { g.style.opacity = 1; g.style.transform = "none"; }, ES.reduceMotion ? 0 : 180 * i + 60);
    });
    out.innerHTML = RUNS[which].map((a) =>
      `<div class="o"><span class="badge" style="background:${COL[a.kind]}">${ES.fmt(a.t)}</span><span>${ES.esc(a.text)}</span></div>`).join("") +
      (which === "sft"
        ? `<p class="small muted" style="margin:8px 0 0">Early alerts reach the user as false alarms, and the repeats as interruptions. Stage 2 removes the early one, Stage 1 the repeats.</p>`
        : `<p class="small muted" style="margin:8px 0 0">One alert, inside the event, and silence afterwards.</p>`);
  }
  ES.seg(document.querySelector('#timing .seg'), "data-tl", draw);
  draw("sft");

  // ----- stages -----
  const seg = document.getElementById("stage-seg"), metrics = document.getElementById("metrics"), desc = document.getElementById("stage-desc");
  const ST = R.timingStages;
  const DESC = [
    "The SFT model π₀ is trained on streams that end at their answer, built from labels instead of its own outputs.",
    "Stage 1 appends silence after the last answer of each training stream, so the model learns to stop. It mostly cuts late answers.",
    "Stage 2 rolls the model out on its training videos, relabels only its wrong answers as silence and keeps them in its history, with a KL term on every other step. It cuts early answers too.",
  ];
  const M = [
    { k: "ovo", label: "OVO-Timing F1 (%)", better: "high", dec: 1 },
    { k: "omni", label: "OmniMMI-PA (%)", better: "high", dec: 1 },
    { k: "late", label: "Late answers per question", better: "low", dec: 2 },
    { k: "early", label: "Early answers (% of questions)", better: "low", dec: 1 },
    { k: "missed", label: "Missed alerts (% of clips)", better: "low", dec: 1 },
  ];
  // an inset grouped list: label, value, change from the SFT model
  metrics.innerHTML = M.map((m) => `<div class="mrow"><span class="ml">${m.label}<small>${m.better === "high" ? "higher is better" : "lower is better"}</small></span><span class="md" data-d="${m.k}"></span><span class="mv" data-k="${m.k}">–</span></div>`).join("");
  let shown = ST[0];
  function animate(el, from, to, dec) {
    if (ES.reduceMotion) { el.textContent = to.toFixed(dec); return; }
    const t0 = performance.now();
    (function f(n) { const p = Math.min(1, (n - t0) / 600), k = 1 - Math.pow(1 - p, 3); el.textContent = (from + (to - from) * k).toFixed(dec); if (p < 1) requestAnimationFrame(f); })(t0);
  }
  function setStage(i) {
    const s = ST[i];
    desc.textContent = DESC[i];
    M.forEach((m) => {
      animate(metrics.querySelector(`[data-k="${m.k}"]`), shown[m.k], s[m.k], m.dec);
      const d = metrics.querySelector(`[data-d="${m.k}"]`);
      if (i === 0) { d.textContent = ""; d.className = "md"; return; }
      const diff = s[m.k] - ST[0][m.k];
      const good = m.better === "high" ? diff > 0 : diff < 0;
      d.textContent = `${diff > 0 ? "+" : "−"}${Math.abs(diff).toFixed(m.dec)} vs π₀`;
      d.className = "md " + (Math.abs(diff) < 1e-9 ? "" : good ? "up" : "down");
    });
    shown = s;
  }
  ST.forEach((s, i) => {
    const b = ES.h("button", { type: "button", "aria-pressed": String(i === 0) }, ES.esc(s.short));
    b.addEventListener("click", () => { [...seg.children].forEach((x) => x.setAttribute("aria-pressed", String(x === b))); setStage(i); });
    seg.appendChild(b);
  });
  metrics.querySelectorAll(".mv").forEach((el) => (el.textContent = ST[0][el.dataset.k].toFixed(M.find((m) => m.k === el.dataset.k).dec)));
  setStage(0);
})();
