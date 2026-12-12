// Results charts and tables, drawn as SVG from results-data.js.
(function () {
  const ES = window.ES, R = window.RESULTS, S = ES.svg;
  const C = { ours: "var(--series-ours)", rival: "var(--series-rival)", other: "var(--series-other)" };
  const fx = (v, d = 1) => Number(v).toFixed(d);
  const tipRows = (rows) => rows.map(([k, v]) => `<div class="tr"><span>${k}</span><span>${v}</span></div>`).join("");
  function hover(el, html) {
    el.addEventListener("mouseenter", (e) => ES.tip.show(html(), e.clientX, e.clientY));
    el.addEventListener("mousemove", (e) => ES.tip.show(html(), e.clientX, e.clientY));
    el.addEventListener("mouseleave", () => ES.tip.hide());
    el.addEventListener("focus", () => { const r = el.getBoundingClientRect(); ES.tip.show(html(), r.right, r.top); });
    el.addEventListener("blur", () => ES.tip.hide());
    el.setAttribute("tabindex", "0");
  }
  function text(parent, x, y, str, attrs) {
    const t = S("text", Object.assign({ x, y }, attrs || {}), parent);
    t.textContent = str;
    return t;
  }
  function line(parent, x1, y1, x2, y2, cls) { return S("line", { x1, y1, x2, y2, class: cls }, parent); }

  // =============== frontier: accuracy vs latency (Table 2) ===============
  const fr = document.getElementById("chart-frontier");
  let frGrp = "pm";
  const QWEN = "assets/img/logos/qwen-color.svg";
  const L = "assets/img/logos/";
  // brand logos, or the avatar of the GitHub organization that released the model (checked by hand; models released
  // from personal accounts keep a plain dot)
  const LOGO = {
    "GPT-5.4": L + "openai.svg", "Gemini-3.1-Pro": L + "gemini-color.svg", "Qwen3-VL": QWEN, "Qwen3.5-0.8B": QWEN, "Qwen3.5-2B": QWEN,
    "Mage-VL": L + "microsoft-color.svg", "MOSS-VL-Realtime": L + "gh-OpenMOSS.png", "JoyAI-VL": L + "gh-jd-opensource.png",
    OneStreamer: L + "gh-MCG-NJU.png", StreamForest: L + "gh-MCG-NJU.png", "VideoLLM-online": L + "gh-showlab.png",
    M4: L + "gh-OmniMMI.png", Streamo: L + "gh-maifoundations.png", InfiniteVL: L + "gh-hustvl.png",
  };
  function drawFrontier() {
    fr.innerHTML = "";
    const Wd = 900, Ht = 440, m = { l: 58, r: 28, t: 24, b: 52 };
    const svg = S("svg", { viewBox: `0 0 ${Wd} ${Ht}`, role: "img", "aria-label": "Scatter plot of average accuracy against seconds to answer" }, fr);
    const col = frGrp === "pm" ? 5 : 10;
    const rows = R.sota;  // closed-source models are always shown
    const ys = rows.map((r) => r.v[col]);
    const y0 = Math.floor((Math.min(...ys) - 2) / 5) * 5, y1 = Math.ceil((Math.max(...ys) + 2) / 5) * 5;
    const lx0 = Math.log(0.7), lx1 = Math.log(14);
    const X = (v) => m.l + (Wd - m.l - m.r) * (Math.log(v) - lx0) / (lx1 - lx0);
    const Y = (v) => Ht - m.b - (Ht - m.t - m.b) * (v - y0) / (y1 - y0);
    const g = S("g", {}, svg);
    for (let v = y0; v <= y1; v += 5) {
      line(g, m.l, Y(v), Wd - m.r, Y(v), "gridline");
      text(g, m.l - 10, Y(v) + 4, v, { "text-anchor": "end" });
    }
    [0.8, 1, 2, 4, 8, 12].forEach((v) => {
      line(g, X(v), m.t, X(v), Ht - m.b, "gridline");
      text(g, X(v), Ht - m.b + 20, v + " s", { "text-anchor": "middle" });
    });
    line(g, m.l, Ht - m.b, Wd - m.r, Ht - m.b, "axis");
    text(g, (m.l + Wd - m.r) / 2, Ht - 8, "Seconds from a question to the end of its answer (log scale)", { "text-anchor": "middle" });
    const yl = text(g, 0, 0, frGrp === "pm" ? "Average accuracy, perception & memory (%)" : "Average accuracy, proactive (%)", { "text-anchor": "middle", transform: `translate(16 ${(m.t + Ht - m.b) / 2}) rotate(-90)` });
    yl.style.fontSize = "12px";
    text(g, m.l + 8, m.t + 14, "↖ better", { class: "lbl-strong" });

    // ours: connect the three sizes
    const ours = rows.filter((r) => r.ours).sort((a, b) => a.lat - b.lat);
    const rival = rows.find((r) => r.rival);
    const path = S("path", { d: ours.map((r, i) => `${i ? "L" : "M"}${X(r.lat)},${Y(r.v[col])}`).join(" "), fill: "none" }, g);
    path.style.stroke = C.ours; path.style.strokeWidth = 2;
    // the gap to OneStreamer
    const top = ours.find((r) => r.name.endsWith("4B"));
    if (top && rival) {
      const a = S("path", { d: `M${X(rival.lat) - 10},${Y(rival.v[col])} L${X(top.lat) + 14},${Y(top.v[col])}`, fill: "none", "stroke-dasharray": "5 4", "marker-end": "url(#arr)" }, g);
      a.style.stroke = "var(--ink-3)"; a.style.strokeWidth = 1.5;
      const defs = S("defs", {}, svg);
      const mk = S("marker", { id: "arr", viewBox: "0 0 10 10", refX: 8, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto-start-reverse" }, defs);
      const mp = S("path", { d: "M0,0 L10,5 L0,10 z" }, mk); mp.style.fill = "var(--ink-3)";
      const ratio = rival.lat / top.lat, gain = top.v[col] - rival.v[col];
      const mx = (X(rival.lat) + X(top.lat)) / 2, my = (Y(rival.v[col]) + Y(top.v[col])) / 2 - 12;
      const t = text(g, mx, my, `${fx(ratio)}× faster, ${gain >= 0 ? "+" : "−"}${fx(Math.abs(gain))}%`, { "text-anchor": "middle", class: "lbl-strong" });
      t.style.fontSize = "13px";
    }
    const tipFor = (r) => () => `<b>${ES.esc(r.name)}${r.poll ? " ★" : ""}</b>` + tipRows([
      ["Params", r.params], ["Perception & memory avg.", fx(r.v[5]) + "%"], ["Proactive avg.", fx(r.v[10]) + "%"],
      ["Latency", fx(r.lat, 2) + " s" + (r.group === "closed" ? " (API)" : "")]]);
    // others first, then the rival, then ours on top
    const LABELED = ["GPT-5.4", "Gemini-3.1-Pro", "Qwen3-VL", "Qwen3.5-0.8B", "Qwen3.5-2B"];
    const rank = (r) => (r.ours ? 4 : r.rival ? 3 : LABELED.includes(r.name) ? 2 : LOGO[r.name] ? 1 : 0);
    const order = rows.slice().sort((a, b) => rank(a) - rank(b));  // gray dots first, logos and ours on top
    order.forEach((r) => {
      const cx = X(r.lat), cy = Y(r.v[col]);
      const logo = r.ours ? "assets/img/logo-128.png" : LOGO[r.name];
      if (logo) {
        // a logo on a white disc: ours ringed in emerald, OneStreamer in ocean blue, closed source dashed (not timed on
        // the MI210); organization avatars are clipped to the disc
        const big = r.ours || r.rival, rr = r.ours ? 15 : r.rival ? 14 : 12;
        const disc = S("circle", { cx, cy, r: rr }, g);
        disc.style.fill = "#fff";
        disc.style.stroke = r.ours ? C.ours : r.rival ? C.rival : "var(--chart-axis)";
        disc.style.strokeWidth = big ? 2.5 : 1.25;
        if (r.group === "closed") disc.style.strokeDasharray = "3 2.5";
        if (/\.png$/.test(logo) && !r.ours) {
          const id = "clip-" + r.name.replace(/[^a-z0-9]/gi, "");
          const cp = S("clipPath", { id }, g);
          S("circle", { cx, cy, r: rr - (big ? 2.5 : 1.5) }, cp);
          const d = 2 * (rr - (big ? 2.5 : 1.5));
          S("image", { href: logo, x: cx - d / 2, y: cy - d / 2, width: d, height: d, "clip-path": `url(#${id})`, preserveAspectRatio: "xMidYMid slice" }, g);
        } else {
          const sz = r.ours ? 24 : 15;
          S("image", { href: logo, x: cx - sz / 2, y: cy - sz / 2, width: sz, height: sz, preserveAspectRatio: "xMidYMid meet" }, g);
        }
      } else {
        const mark = S("circle", { cx, cy, r: 6, class: "pt" }, g);
        mark.style.fill = C.other;
        mark.style.stroke = "var(--bg-elev)"; mark.style.strokeWidth = 2;
      }
      // hand-placed labels, per benchmark group, so none collide
      const LP = {
        pm: { "EfficientStream-0.8B": [0, 32, "middle"], "EfficientStream-2B": [18, 6, "start"], "EfficientStream-4B": [0, -22, "middle"],
          OneStreamer: [0, 30, "middle"], "GPT-5.4": [-17, 4, "end"], "Gemini-3.1-Pro": [17, 4, "start"], "Qwen3-VL": [17, 4, "start"],
          "Qwen3.5-0.8B": [0, 29, "middle"], "Qwen3.5-2B": [17, 4, "start"] },
        pro: { "EfficientStream-0.8B": [0, 32, "middle"], "EfficientStream-2B": [18, 6, "start"], "EfficientStream-4B": [0, -22, "middle"],
          OneStreamer: [0, -21, "middle"], "GPT-5.4": [0, 29, "middle"], "Gemini-3.1-Pro": [17, 4, "start"], "Qwen3-VL": [-17, 4, "end"],
          "Qwen3.5-0.8B": [0, 29, "middle"], "Qwen3.5-2B": [17, 4, "start"] },
      };
      const lp = LP[frGrp][r.name];
      if (lp) {
        const lab = r.ours ? r.name.replace("EfficientStream-", "Ours-") : r.rival ? r.name + "-4B" : r.name;
        const t = text(g, cx + lp[0], cy + lp[1], lab, { "text-anchor": lp[2], class: r.ours ? "lbl-ours" : r.rival ? "lbl-rival" : "lbl-strong" });
        t.style.fontSize = r.ours || r.rival ? "13px" : "11.5px";
      }
      const hit = S("circle", { cx, cy, r: logo ? 16 : 13, class: "hit", "aria-label": r.name }, g);
      hover(hit, tipFor(r));
    });
  }
  if (fr) {
    const segG = document.querySelector('[aria-label="Benchmark group"]');
    ES.seg(segG, "data-grp", (v) => { frGrp = v; drawFrontier(); });
    if (/[?&]proactive\b/.test(location.search)) segG.querySelector('[data-grp="pro"]').click();  // link straight to the proactive view
    drawFrontier();
  }

  // =============== Table 2 ===============
  const tbl = document.getElementById("tbl-sota");
  let tFilter = "all", sortKey = null, sortDir = -1;
  function bestIdx() {
    const le4 = R.sota.filter((r) => r.group === "le4");
    const best = {};
    R.sotaCols.forEach((c) => (best[c.key] = Math.max(...le4.map((r) => r.v[c.key]))));
    best.lat = Math.min(...le4.map((r) => r.lat));
    return best;
  }
  const WB = { "OVO-Bench": "OVO-<wbr>Bench", StreamingBench: "Streaming<wbr>Bench", StreamBench: "Stream<wbr>Bench", "ODV-Bench": "ODV-<wbr>Bench", TwinPast: "Twin<wbr>Past",
    "OVO-Timing": "OVO-<wbr>Timing", "OmniMMI-PA": "OmniMMI-<wbr>PA", ProactiveVQA: "Proactive<wbr>VQA", LiveProBench: "LivePro<wbr>Bench" };
  function drawTable() {
    const best = bestIdx();
    let rows = R.sota.filter((r) => tFilter === "all" || r.group === tFilter);
    const cols = R.sotaCols;
    let h = `<thead><tr class="grp"><th></th><th></th><th colspan="6" class="sep">Perception and memory</th><th colspan="5" class="sep">Proactive</th><th class="sep"></th></tr><tr>`;
    h += `<th class="sortable${sortKey === "name" ? " sorted" : ""}" data-k="name">Model</th><th>Params</th>`;
    cols.forEach((c, i) => {
      const sep = i === 0 || i === 6 ? " sep" : "";
      h += `<th class="sortable${sep}${sortKey === c.key ? " sorted" : ""}" data-k="${c.key}">${WB[c.label] || c.label}${sortKey === c.key ? `<span class="arr">${sortDir < 0 ? "▼" : "▲"}</span>` : ""}</th>`;
    });
    h += `<th class="sortable sep${sortKey === "lat" ? " sorted" : ""}" data-k="lat">Latency<br>(s)${sortKey === "lat" ? `<span class="arr">${sortDir < 0 ? "▼" : "▲"}</span>` : ""}</th></tr></thead><tbody>`;
    const rowHtml = (r) => {
      let s = `<tr class="${r.ours ? "ours" : ""}"><td>${ES.esc(r.name)}${r.poll ? "<sup>★</sup>" : ""}</td><td>${r.params}</td>`;
      cols.forEach((c, i) => {
        const isBest = r.group === "le4" && r.v[c.key] === best[c.key];
        s += `<td class="${c.avg ? "avg" : ""}${i === 0 || i === 6 ? " sep" : ""}${isBest ? " best" : ""}">${fx(r.v[c.key])}</td>`;
      });
      s += `<td class="sep${r.group === "le4" && r.lat === best.lat ? " best" : ""}">${r.latS || fx(r.lat, 2)}</td></tr>`;
      return s;
    };
    if (sortKey == null) {
      Object.keys(R.groups).forEach((gk) => {
        const gr = rows.filter((r) => r.group === gk);
        if (!gr.length) return;
        h += `<tr class="group-row"><td colspan="14">${R.groups[gk]}</td></tr>` + gr.map(rowHtml).join("");
      });
    } else {
      const val = (r) => (sortKey === "name" ? r.name : sortKey === "lat" ? r.lat : r.v[sortKey]);
      rows = rows.slice().sort((a, b) => {
        const A = val(a), B = val(b);
        return (typeof A === "string" ? A.localeCompare(B) : A - B) * sortDir;
      });
      h += rows.map(rowHtml).join("");
    }
    tbl.innerHTML = h + "</tbody>";
    tbl.querySelectorAll("th.sortable").forEach((th) => th.addEventListener("click", () => {
      const k = th.dataset.k === "name" || th.dataset.k === "lat" ? th.dataset.k : +th.dataset.k;
      if (sortKey === k) {
        // third click returns to the grouped order
        if ((k === "lat" || k === "name") ? sortDir === -1 : sortDir === 1) { sortKey = null; }
        else sortDir = -sortDir;
      } else { sortKey = k; sortDir = k === "lat" || k === "name" ? 1 : -1; }
      drawTable();
    }));
  }
  if (tbl) {
    const tf = document.getElementById("tbl-filter");
    [["all", "All models"], ["le4", "≤ 4B"], ["le9", "≤ 9B"], ["gt10", "> 10B"], ["closed", "Closed source"]].forEach(([k, l], i) => {
      const b = ES.h("button", { class: "chip", type: "button", "aria-pressed": String(i === 0) }, l);
      b.addEventListener("click", () => { [...tf.children].forEach((x) => x.setAttribute("aria-pressed", String(x === b))); tFilter = k; drawTable(); });
      tf.appendChild(b);
    });
    drawTable();
  }

  // =============== Table 3: building the 0.8B model ===============
  const tb = document.getElementById("tbl-build");
  if (tb) {
    const maxT = Math.max(...R.build.map((r) => r.time)), maxS = Math.max(...R.build.map((r) => r.speed));
    let h = `<thead><tr><th>Step</th><th>OVO</th><th>SB</th><th>StB</th><th>TP</th><th>Speed ↑</th><th>Time (s) ↓</th></tr></thead><tbody>`;
    R.build.forEach((r, i) => {
      const p = i ? R.build[i - 1] : null;
      const dl = (k) => {
        if (!p) return "";
        const d = r[k] - p[k];
        if (Math.abs(d) < 0.05) return "";
        return `<span class="delta ${d > 0 ? "up" : "down"}">${d > 0 ? "+" : "−"}${fx(Math.abs(d))}</span>`;
      };
      h += `<tr><td>${ES.esc(r.step)}</td><td>${fx(r.ovo)}</td><td>${fx(r.sb)}</td><td>${fx(r.stb)}${dl("stb")}</td><td>${fx(r.tp)}${dl("tp")}</td>
        <td><div class="bar-cell"><span class="b ${i ? "" : "alt"}" style="width:${50 * r.speed / maxS}px"></span>${fx(r.speed, 2)}×</div></td>
        <td><div class="bar-cell"><span class="b ${i === R.build.length - 1 ? "" : "alt"}" style="width:${50 * r.time / maxT}px"></span>${fx(r.time, 2)}</div></td></tr>`;
    });
    tb.innerHTML = h + "</tbody>";
  }

  // =============== Table 10: time added by retrieval ===============
  const rc = document.getElementById("chart-retr");
  let dev = "iphone";
  function drawRetr() {
    rc.innerHTML = "";
    const Wd = 520, rowH = 46, m = { l: 168, r: 70, t: 10, b: 30 }, Ht = m.t + m.b + rowH * R.retrievalCost.length;
    const svg = S("svg", { viewBox: `0 0 ${Wd} ${Ht}`, role: "img", "aria-label": "Seconds added to the time to first token" }, rc);
    const lo = -0.5, hi = 6.5;
    const X = (v) => m.l + (Wd - m.l - m.r) * (v - lo) / (hi - lo);
    [0, 2, 4, 6].forEach((v) => { line(svg, X(v), m.t, X(v), Ht - m.b, v === 0 ? "axis" : "gridline"); text(svg, X(v), Ht - 10, (v ? "+" : "") + v + " s", { "text-anchor": "middle" }); });
    R.retrievalCost.forEach((r, i) => {
      const v = r[dev], y = m.t + i * rowH + 10, bh = rowH - 20;
      const t = text(svg, m.l - 12, y + bh / 2 + 4, r.label, { "text-anchor": "end", class: r.ours ? "lbl-ours" : "lbl-strong" });
      t.style.fontSize = "12.5px";
      const x0 = X(Math.min(0, v)), w = Math.max(2, Math.abs(X(v) - X(0)));
      const b = S("rect", { x: x0, y, width: w, height: bh, rx: 4 }, svg);
      b.style.fill = r.ours ? C.ours : C.other;
      const vl = text(svg, v >= 0 ? X(v) + 8 : X(v) - 8, y + bh / 2 + 4, `${v > 0 ? "+" : v < 0 ? "−" : "+"}${fx(Math.abs(v), 2)} s`, { "text-anchor": v >= 0 ? "start" : "end", class: "lbl-strong" });
      vl.style.fontSize = "12.5px";
      hover(b, () => `<b>${ES.esc(r.label)}</b>` + tipRows([["Search", r.search], ["Added TTFT, iPhone 17 Pro", (r.iphone > 0 ? "+" : "") + fx(r.iphone, 2) + " s"], ["Added TTFT, MI210", (r.mi210 > 0 ? "+" : "") + fx(r.mi210, 2) + " s"]]));
    });
  }
  if (rc) {
    ES.seg(document.querySelector("#retr-card .seg"), "data-dev", (d) => { dev = d; drawRetr(); });
    drawRetr();
  }

  // =============== timing alternatives (Table 6): two small bar charts side by side ===============
  const ac = document.getElementById("chart-alts");
  if (ac) {
    const rows = R.timingAlts.slice().sort((x, y) => y.ovo - x.ovo);
    const SHORT = { "π₀ + higher threshold": "π₀ + higher threshold", "π₀ + GRPO (2× GPU-hours)": "π₀ + GRPO, 2× GPU-h", "Hard targets instead of KL": "Hard targets, no KL", "Timing correction (ours)": "Timing correction" };
    const Wd = 380, rowH = 30, m = { l: 138, t: 34, b: 8 }, colW = 104, gap = 14, Ht = m.t + m.b + rowH * rows.length;
    const svg = S("svg", { viewBox: `0 0 ${Wd} ${Ht}`, role: "img", "aria-label": "OVO-Timing F1 and missed alerts for each training method" }, ac);
    const cols = [
      { k: "ovo", title: "OVO-Timing F1 ↑", max: 50, x0: m.l },
      { k: "missed", title: "No alert (% clips) ↓", max: 40, x0: m.l + colW + gap },
    ];
    cols.forEach((c) => {
      const t = text(svg, c.x0, 14, c.title, { class: "lbl-strong" }); t.style.fontSize = "11.5px";
      line(svg, c.x0, m.t - 6, c.x0, Ht - m.b, "axis");
    });
    rows.forEach((r, i) => {
      const y = m.t + i * rowH, bh = rowH - 12;
      const lab = text(svg, m.l - 8, y + bh / 2 + 4, SHORT[r.label] || r.label, { "text-anchor": "end", class: r.ours ? "lbl-ours" : "lbl-strong" });
      lab.style.fontSize = "11.5px";
      cols.forEach((c) => {
        const w = (colW - 30) * r[c.k] / c.max;
        const b = S("rect", { x: c.x0, y, width: Math.max(2, w), height: bh, rx: 3 }, svg);
        b.style.fill = r.ours ? C.ours : C.other;
        const v = text(svg, c.x0 + w + 4, y + bh / 2 + 4, fx(r[c.k]), { class: r.ours ? "lbl-ours" : "" });
        v.style.fontSize = "11px";
        hover(b, () => `<b>${ES.esc(r.label)}</b>` + tipRows([["OVO-Timing F1", fx(r.ovo) + "%"], ["OmniMMI-PA", fx(r.omni) + "%"], ["Clips without an alert", fx(r.missed) + "%"]]));
      });
    });
  }

  // =============== Table 11: needles ===============
  const nc = document.getElementById("chart-needles");
  if (nc) {
    const Wd = 340, Ht = 290, m = { l: 34, r: 4, t: 22, b: 70 };
    const svg = S("svg", { viewBox: `0 0 ${Wd} ${Ht}`, role: "img", "aria-label": "Needle accuracy per stream length" }, nc);
    const Y = (v) => Ht - m.b - (Ht - m.t - m.b) * v / 100;
    [0, 25, 50, 75, 100].forEach((v) => { line(svg, m.l, Y(v), Wd - m.r, Y(v), v ? "gridline" : "axis"); text(svg, m.l - 8, Y(v) + 4, v, { "text-anchor": "end" }); });
    const gw = (Wd - m.l - m.r) / R.needles.length, bw = 24;
    R.needles.forEach((r, i) => {
      const cx = m.l + gw * (i + 0.5);
      [["ours", C.ours, -bw / 2 - 1], ["captions", C.other, bw / 2 + 1]].forEach(([k, col, off]) => {
        const x = cx + off - bw / 2, v = r[k];
        const b = S("rect", { x, y: Y(v), width: bw, height: Y(0) - Y(v), rx: 4 }, svg);
        b.style.fill = col;
        const t = text(svg, x + bw / 2, Y(v) - 6, v, { "text-anchor": "middle", class: k === "ours" ? "lbl-ours" : "lbl-strong" });
        t.style.fontSize = "12px";
        hover(b, () => `<b>${r.len} stream</b>` + tipRows([["With the KV memory", r.ours + "%"], ["Captions only", r.captions + "%"], ["Index size", r.index], ["Retrieval, iPhone", r.ret]]));
      });
      const l1 = text(svg, cx, Y(0) + 20, r.len, { "text-anchor": "middle", class: "lbl-strong" }); l1.style.fontSize = "13px";
      text(svg, cx, Y(0) + 38, r.index, { "text-anchor": "middle" });
      text(svg, cx, Y(0) + 54, r.ret, { "text-anchor": "middle" });
    });
  }

  // =============== phone (Tables 5 and 13) ===============
  const pc = document.getElementById("chart-phone"), pm = document.getElementById("phone-metric"), psub = document.getElementById("phone-sub");
  let pKey = "battery";
  const SUB = {
    tp: "TwinPast accuracy (%) after the hour. Higher is better.",
    omni: "OmniMMI proactive alerting (%). Higher is better.",
    answer: "Seconds from a question to the end of its answer, log scale. Lower is better.",
    power: "Whole-device power draw from the battery gauge, screen on (W). Lower is better.",
    battery: "Battery used per hour of live video (%). Lower is better.",
    peak: "Peak device temperature over the hour (°C). Lower is better.",
  };
  const pfmt = (k, v) => (k === "answer" ? String(v) : k === "power" ? fx(v, 2) : fx(v, 1));
  function drawPhone() {
    pc.innerHTML = "";
    const col = R.phoneCols.find((c) => c.key === pKey);
    psub.textContent = SUB[pKey];
    const rows = R.phone.slice().sort((a, b) => (col.better === "low" ? a[pKey] - b[pKey] : b[pKey] - a[pKey]));
    const Wd = 450, rowH = 28, m = { l: 168, r: 50, t: 6, b: 28 }, Ht = m.t + m.b + rowH * rows.length;
    const svg = S("svg", { viewBox: `0 0 ${Wd} ${Ht}`, role: "img", "aria-label": col.label + " on the iPhone 17 Pro" }, pc);
    const max = Math.max(...rows.map((r) => r[pKey]));
    let X, ticks;
    if (col.log) {
      const a = Math.log10(0.1), b = Math.log10(1000);
      X = (v) => m.l + (Wd - m.l - m.r) * (Math.log10(v) - a) / (b - a);
      ticks = [0.1, 1, 10, 100, 1000];
    } else {
      const top = max * 1.04;
      X = (v) => m.l + (Wd - m.l - m.r) * v / top;
      const stepV = top > 40 ? 10 : top > 20 ? 5 : top > 8 ? 2 : 1;
      ticks = []; for (let v = 0; v <= top; v += stepV) ticks.push(v);
    }
    ticks.forEach((v) => { line(svg, X(v), m.t, X(v), Ht - m.b, "gridline"); text(svg, X(v), Ht - 10, v >= 1 || v === 0 ? String(v) : v, { "text-anchor": "middle" }); });
    rows.forEach((r, i) => {
      const y = m.t + i * rowH + 6, bh = rowH - 12;
      const t = text(svg, m.l - 10, y + bh / 2 + 4, r.name, { "text-anchor": "end", class: r.ours ? "lbl-ours" : r.rival ? "lbl-rival" : "" });
      t.style.fontSize = "12.5px";
      const x0 = col.log ? X(0.1) : X(0);
      const b = S("rect", { x: x0, y, width: Math.max(2, X(r[pKey]) - x0), height: bh, rx: 4 }, svg);
      b.style.fill = r.ours ? C.ours : r.rival ? C.rival : C.other;
      b.style.transition = "width .5s ease";
      const v = text(svg, X(r[pKey]) + 6, y + bh / 2 + 4, `${pfmt(pKey, r[pKey])}${col.unit === "%" ? "%" : " " + col.unit}`, { class: "lbl-strong" });
      v.style.fontSize = "12px";
      hover(b, () => `<b>${ES.esc(r.name)}</b>` + tipRows(R.phoneCols.map((c) => [c.label, `${pfmt(c.key, r[c.key])}${c.unit === "%" ? "%" : " " + c.unit}`])));
    });
  }
  if (pc) {
    R.phoneCols.forEach((c) => {
      const b = ES.h("button", { class: "chip", type: "button", "aria-pressed": String(c.key === pKey) }, `${c.label} ${c.better === "low" ? "↓" : "↑"}`);
      b.addEventListener("click", () => { [...pm.children].forEach((x) => x.setAttribute("aria-pressed", String(x === b))); pKey = c.key; drawPhone(); });
      pm.appendChild(b);
    });
    drawPhone();
  }

  // =============== battery ===============
  const bt = document.getElementById("batteries");
  if (bt) {
    const pick = [R.phone.find((r) => r.ours), R.phone.find((r) => r.rival), R.phone.find((r) => r.name === "ReKV-0.5B")];
    const NAMES = ["EfficientStream-0.8B", "Same weights, OneStreamer protocol", "ReKV-0.5B"];
    const COLS = [C.ours, C.rival, C.other];
    bt.innerHTML = pick.map((r, i) => `<div class="batt"><div class="batt-body"><div class="batt-fill" style="--c:${COLS[i]}"></div></div><div class="pct">100%</div><div class="nm">${NAMES[i]}</div></div>`).join("");
    const fills = [...bt.querySelectorAll(".batt-fill")], pcts = [...bt.querySelectorAll(".pct")], clock = document.getElementById("batt-time");
    let running = false;
    function run() {
      if (running) return;
      running = true;
      fills.forEach((f) => { f.style.transition = "none"; f.style.height = "calc(100% - 8px)"; });
      void bt.offsetHeight;
      const dur = ES.reduceMotion ? 0 : 4000, t0 = performance.now();
      fills.forEach((f, i) => { f.style.transition = `height ${dur}ms linear`; f.style.height = `calc(${100 - pick[i].battery}% - 8px)`; });
      (function tick(n) {
        const p = dur ? Math.min(1, (n - t0) / dur) : 1;
        pcts.forEach((el, i) => (el.textContent = (100 - pick[i].battery * p).toFixed(p < 1 ? 0 : 1) + "%"));
        clock.textContent = `${Math.round(60 * p)} of 60 min`;
        if (p < 1) requestAnimationFrame(tick); else running = false;
      })(t0);
    }
    document.getElementById("batt-run").addEventListener("click", run);
    let done = false;
    new IntersectionObserver((ents) => ents.forEach((e) => { if (e.isIntersecting && !done) { done = true; setTimeout(run, 400); } }), { threshold: 0.6 }).observe(bt);
  }
})();
