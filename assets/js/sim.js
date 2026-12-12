// Interactive illustration of the streaming cache, the KV memory on disk and retrieval by the GPU index.
(function () {
  const ES = window.ES;
  const svg = document.getElementById("sim-svg");
  if (!svg) return;
  const S = ES.svg;
  const W = 8;                       // window drawn with 8 chunks (the models use 32)
  const X0 = 262, SLOT = 88, TW = 78, TH = 56, TY = 74;
  const DX0 = 172, DSTEP = 30, DW = 26, DH = 34, DY = 192, DCAP = 27;
  const IY = 330;
  const END = 59;
  const ASK_AT = 10;                 // the chunk the question is about

  // the illustrated stream: one state token per second, captions where the model writes one
  const SCRIPT = {
    2: ["Observe", "A person sets a glass bowl on the counter."],
    10: ["Observe", "The person cracks the egg into a bowl."],
    14: ["Observe", "The person pours a dark liquid, likely soy sauce, into the bowl."],
    18: ["Summary", "[0:00–0:17] The person cracks an egg into a bowl and adds soy sauce."],
    22: ["Observe", "The person chops green onions on a wooden board."],
    26: ["Rolled", "The person chops green onions on a board."],
    31: ["Summary", "[0:18–0:30] The person chops green onions."],
    35: ["Observe", "The person heats oil in a pan on the stove."],
    41: ["Observe", "The person pours the egg mixture into the pan."],
  };
  const sceneOf = (t) => (t < 18 ? 0 : t < 31 ? 1 : 2);
  const SCENE_HUE = [36, 140, 8];
  const tileColor = (t) => {
    const s = sceneOf(t), h = SCENE_HUE[s] + ((t * 7) % 9) - 4;
    return `hsl(${h} ${s === 1 ? 42 : 58}% ${42 + ((t * 5) % 7)}%)`;
  };
  const TOK = { Silence: "--tok-silence", Observe: "--tok-observe", Summary: "--tok-summary", Response: "--tok-response", Rolled: "--tok-silence" };

  let mode = "cache", now = -1, timer = 0, playing = false, asking = false;
  let chunks = {}, disk = [], dots = {}, bars = {}, ansLayer = null;

  // ----- static layers -----
  function lane(y, h, label, sub, id) {
    const g = S("g", { id }, svg);
    S("rect", { x: 160, y, width: 826, height: h, rx: 12, class: "lane-bg" }, g);
    const l = S("text", { x: 16, y: y + h / 2 - 4, class: "lane-label" }, g); l.textContent = label;
    const s = S("text", { x: 16, y: y + h / 2 + 12, class: "lane-sub" }, g); s.textContent = sub;
    return g;
  }
  let laneCache, laneDisk, laneIdx, diskNote, idxNote;
  function drawStatic() {
    svg.innerHTML = "";
    svg.setAttribute("viewBox", "0 30 1000 322");
    laneCache = lane(40, 112, "GPU cache", "sink + window", "lane-cache");
    // sink
    for (let i = 0; i < 2; i++) {
      const r = S("rect", { x: 172 + i * 38, y: TY, width: 32, height: TH, rx: 7 }, laneCache);
      r.style.fill = "#e0a63b";
      const tx = S("text", { x: 172 + i * 38 + 16, y: TY + 33, "text-anchor": "middle", class: "lane-label" }, laneCache);
      tx.style.fill = "#fff"; tx.textContent = "P";
    }
    const sl = S("text", { x: 210, y: 146, "text-anchor": "middle", class: "lane-sub" }, laneCache); sl.textContent = "prompt (sink)";
    const wl = S("text", { x: X0 + 3.5 * SLOT + TW / 2, y: 146, "text-anchor": "middle", class: "lane-sub" }, laneCache); wl.textContent = "window of recent chunks";
    const nl = S("text", { x: X0 + 7 * SLOT + TW / 2, y: 146, "text-anchor": "middle", class: "lane-sub" }, laneCache); nl.textContent = "newest, high-res";
    laneDisk = lane(170, 70, "Disk", "4-bit keys and values", "lane-disk");
    laneIdx = lane(256, 86, "GPU index", "1 embedding per chunk", "lane-idx");
    diskNote = S("text", { x: 573, y: 210, "text-anchor": "middle", class: "lane-sub" }, laneDisk);
    idxNote = S("text", { x: 573, y: 304, "text-anchor": "middle", class: "lane-sub" }, laneIdx);
    S("g", { id: "sim-bars" }, svg);
    S("g", { id: "sim-dots" }, svg);
    S("g", { id: "sim-chunks" }, svg);
    notes();
  }
  function notes() {
    const rebuild = mode === "rebuild";
    diskNote.textContent = rebuild ? "Nothing is kept: a chunk that leaves the window is dropped." : (disk.length ? "" : "Evicted chunks land here, once, as 4-bit keys and values.");
    idxNote.textContent = rebuild ? "No index: the past cannot be searched." : (disk.length ? "" : "One embedding per stored chunk, matched against the question.");
    laneDisk.style.opacity = laneIdx.style.opacity = rebuild ? 0.55 : 1;
  }

  // ----- chunks -----
  function makeChunk(t) {
    const g = S("g", { class: "chunk" }, svg.querySelector("#sim-chunks"));
    const body = S("rect", { width: TW, height: TH, rx: 8, class: "body" }, g);
    body.style.fill = tileColor(t);
    // a faint horizon so a tile reads as a frame
    S("rect", { x: 0, y: TH * 0.62, width: TW, height: TH * 0.38, rx: 0, fill: "rgba(0,0,0,.14)" }, g);
    const lbl = S("g", { class: "lbl" }, g);
    const tx = S("text", { x: 7, y: TH - 8 }, lbl); tx.textContent = ES.fmt(t);
    const hd = S("text", { x: TW - 7, y: 14, "text-anchor": "end" }, lbl); hd.textContent = "HD";
    const pill = S("g", { class: "tokpill" }, g);
    const pr = S("rect", { x: 0, y: -19, width: TW, height: 15, rx: 5 }, pill);
    const pt = S("text", { x: TW / 2, y: -8, "text-anchor": "middle" }, pill);
    const sc = SCRIPT[t];
    const tok = sc ? sc[0] : "Silence";
    pr.style.fill = `var(${TOK[tok]})`;
    pt.textContent = tok === "Rolled" ? "Silence ↺" : tok;
    const c = { t, g, body, lbl, hd, pill, state: "window" };
    g.style.opacity = 0;
    place(c, X0 + W * SLOT, TY, 1, 1);
    chunks[t] = c;
    requestAnimationFrame(() => requestAnimationFrame(() => { g.style.opacity = 1; layout(); }));
    return c;
  }
  function place(c, x, y, sx, sy) {
    c.g.style.transform = `translate(${x}px, ${y}px) scale(${sx}, ${sy})`;
  }
  // disk slots shrink once more chunks are stored than fit at full size, so every stored chunk stays visible
  function diskGeom() {
    const n = disk.length;
    const step = n <= DCAP ? DSTEP : (975 - DX0) / n;
    return { step, w: Math.min(DW, step - 3) };
  }
  const diskX = (i) => DX0 + i * diskGeom().step;
  function layout() {
    const first = now - W + 1;
    const g = diskGeom();
    Object.values(chunks).forEach((c) => {
      if (c.state === "window") {
        place(c, X0 + (c.t - first) * SLOT, TY, 1, 1);
        c.lbl.style.opacity = 1; c.pill.style.opacity = 1;
        c.hd.style.opacity = c.t === now ? 1 : 0;
      } else if (c.state === "disk") {
        const i = disk.indexOf(c.t), x = DX0 + i * g.step;
        place(c, x, DY, g.w / TW, DH / TH);
        c.lbl.style.opacity = 0; c.pill.style.opacity = 0;
        c.g.style.opacity = 1;
        const d = dots[c.t];
        if (d) { d.style.transform = `translate(${x + g.w / 2}px, ${IY}px)`; d.style.opacity = 1; d.setAttribute("r", Math.min(6, g.step / 2 - 1)); }
        const b = bars[c.t];
        if (b) {
          const bw = Math.max(3, Math.min(10, g.step - 4));
          b.setAttribute("width", bw);
          b.style.transform = `translate(${x + g.w / 2 - bw / 2}px, ${IY - 12}px) scaleY(${b.dataset.k || 0})`;
        }
      } else if (c.state === "gone") {
        place(c, X0 - SLOT * 0.6, DY + 10, 0.5, 0.5);
        c.g.style.opacity = 0;
      }
    });
  }

  // ----- caption memory -----
  const capmem = document.getElementById("capmem");
  function addCaption(t, tok, text) {
    const empty = capmem.querySelector(".empty"); if (empty) empty.remove();
    const rolled = tok === "Rolled";
    const el = ES.h("div", { class: "cm" + (rolled ? " rolled" : "") },
      `<span class="tk" style="background:var(${TOK[tok]})">${ES.fmt(t)} ${rolled ? "Silence" : tok}</span><span>${ES.esc(text)}${rolled ? ' <em class="muted">rolled back: its first six tokens repeat the previous caption</em>' : ""}</span>`);
    if (rolled) el.querySelector("span:last-child").style.textDecoration = "none";
    capmem.appendChild(el);
    capmem.scrollTop = capmem.scrollHeight;
  }

  // ----- meters -----
  const mEnc = document.getElementById("m-enc"), mPre = document.getElementById("m-pre");
  const mEncV = document.getElementById("m-enc-v"), mPreV = document.getElementById("m-pre-v"), mNote = document.getElementById("m-note");
  function meters() {
    const n = Math.min(W, Math.max(1, now + 1));
    if (mode === "cache") {
      mEnc.style.width = (100 / W) + "%"; mPre.style.width = (100 / W) + "%";
      mEncV.textContent = "1"; mPreV.textContent = "1 chunk";
      mNote.innerHTML = "Each step encodes and prefills only the new chunk on top of the cache. Measured on an MI210, the cached 0.8B model streams <b>4.80×</b> faster than real time.";
    } else {
      mEnc.style.width = (100 * n / W) + "%"; mPre.style.width = (100 * n / W) + "%";
      mEncV.textContent = String(n); mPreV.textContent = n + " chunks";
      mNote.innerHTML = "Each step encodes and prefills the whole window again, though only one chunk is new. Measured on an MI210, the rebuilt 0.8B model streams <b>1.85×</b> faster than real time, so caching is 2.6× faster.";
    }
  }

  // ----- the step -----
  const clock = document.getElementById("sim-clock"), ask = document.getElementById("sim-ask");
  function step() {
    if (now >= END) { setPlaying(false); return; }
    now++;
    clock.textContent = "t = " + ES.fmt(now);
    makeChunk(now);
    const sc = SCRIPT[now];
    if (sc) addCaption(now, sc[0], sc[1]);
    const out = now - W;
    if (out >= 0 && chunks[out] && chunks[out].state === "window") {
      if (mode === "cache") {
        chunks[out].state = "disk";
        disk.push(out);
        const d = S("circle", { r: 6, class: "idx-dot" }, svg.querySelector("#sim-dots"));
        d.style.fill = tileColor(out);
        d.style.opacity = 0;
        dots[out] = d;
      } else {
        chunks[out].state = "gone";
        const g = chunks[out].g;
        setTimeout(() => { g.remove(); delete chunks[out]; }, 900);
      }
    }
    if (mode === "rebuild") Object.values(chunks).forEach((c) => {
      if (c.state === "window") { c.g.classList.remove("pulse"); void c.g.getBBox(); c.g.classList.add("pulse"); }
    });
    notes();
    meters();
    layout();
    ask.disabled = !(mode === "cache" && disk.includes(ASK_AT));
    ask.title = mode === "rebuild" ? "Switch to the EfficientStream cache: a rebuilt context keeps no past to retrieve." : "";
  }

  function setPlaying(p) {
    playing = p;
    clearInterval(timer);
    const b = document.getElementById("sim-play");
    b.innerHTML = p ? `${ES.icon("i-pause")}<span>Pause</span>` : `${ES.icon("i-play")}<span>${now >= END ? "Done" : "Play"}</span>`;
    if (p) { if (now >= END) return reset(true); timer = setInterval(step, 1000); }
  }

  function reset(play) {
    clearInterval(timer);
    now = -1; chunks = {}; disk = []; dots = {}; bars = {}; asking = false; ansLayer = null;
    capmem.innerHTML = '<span class="empty">Captions and summaries appear here as the model writes them.</span>';
    answerIdle();
    drawStatic();
    clock.textContent = "t = 0:00";
    ask.disabled = true;
    ask.textContent = "Ask: “What did I crack into the bowl at the start?”";
    meters();
    step();
    setPlaying(!!play);
  }

  // ----- asking about the past -----
  const abox = document.getElementById("answer-box");
  function answerIdle() {
    abox.innerHTML = `<h4>Question about the past</h4><p class="small muted" style="margin:0">Asking unlocks once the chunk at 0:10, where the egg goes into the bowl, has left the window.</p>`;
  }
  function score(t) {
    // similarity to the question, then small sharpness and recency terms (illustrative values)
    const sim = t >= 9 && t <= 11 ? (t === 10 ? 1 : 0.72) : t === 14 ? 0.62 : sceneOf(t) === 0 ? 0.34 : 0.12;
    return Math.min(1, sim + 0.04 * ((t * 13) % 5) / 4 + 0.05 * t / Math.max(1, now));
  }
  function doAsk() {
    if (asking) return resume();
    asking = true;
    setPlaying(false);
    ask.textContent = "Resume the stream";
    ask.disabled = false;
    // 1. score every stored chunk against the question
    const bg = svg.querySelector("#sim-bars");
    disk.forEach((t) => {
      const b = S("rect", { x: 0, y: -44, width: 10, height: 44, rx: 3, class: "score-bar" }, bg);
      b.style.fill = "var(--brand)";
      b.style.opacity = 0.85;
      b.style.transition = "transform .7s cubic-bezier(.2,.8,.2,1)";
      b.dataset.k = 0;
      bars[t] = b;
    });
    layout();
    setTimeout(() => { disk.forEach((t) => (bars[t].dataset.k = score(t).toFixed(3))); layout(); }, 60);
    // 2. top-p over the best steps, at least 3 chunks apart
    const picked = [10, 14].filter((t) => disk.includes(t));
    setTimeout(() => {
      picked.forEach((t) => { chunks[t].g.classList.add("hit"); bars[t].style.fill = "var(--good)"; });
      disk.filter((t) => !picked.includes(t)).forEach((t) => (bars[t].style.opacity = 0.35));
      // 3. place the retrieved blocks back, after the sink and the caption memory, before the window and the question
      ansLayer = S("g", {}, svg);
      const y = 362;
      const lab = S("text", { x: 16, y: y + 16, class: "lane-label" }, ansLayer); lab.textContent = "Answer prompt";
      const sub = S("text", { x: 16, y: y + 31, class: "lane-sub" }, ansLayer); sub.textContent = "built for this question";
      let x = 172;
      const block = (w, fill, text, white) => {
        const g = S("g", { class: "chunk" }, ansLayer);
        const r = S("rect", { width: w, height: 30, rx: 6 }, g); r.style.fill = fill;
        const tx = S("text", { x: w / 2, y: 19, "text-anchor": "middle" }, g); tx.textContent = text;
        if (!white) tx.style.fill = "#fff";
        g.style.opacity = 0;
        g.style.transform = `translate(${x}px, ${y + 4}px)`;
        x += w + 6;
        return g;
      };
      const parts = [block(30, "#e0a63b", "P"), block(96, "var(--tok-summary)", "captions")];
      picked.forEach((t) => {
        const i = disk.indexOf(t);
        const g = S("g", { class: "chunk" }, ansLayer);
        const r = S("rect", { width: 58, height: 30, rx: 6 }, g); r.style.fill = tileColor(t); r.style.stroke = "var(--good)"; r.style.strokeWidth = 3;
        const tx = S("text", { x: 29, y: 19, "text-anchor": "middle" }, g); tx.textContent = ES.fmt(t);
        g.style.transform = `translate(${diskX(i)}px, ${DY}px)`;
        g.dataset.to = `translate(${x}px, ${y + 4}px)`;
        x += 64;
        parts.push(g);
      });
      const win = S("g", { class: "chunk" }, ansLayer);
      for (let k = 0; k < W; k++) {
        const r = S("rect", { x: k * 24, width: 20, height: 30, rx: 4 }, win);
        r.style.fill = tileColor(now - W + 1 + k);
      }
      const wt = S("text", { x: W * 12, y: 46, "text-anchor": "middle", class: "lane-sub" }, win); wt.textContent = "window, from cached features";
      win.style.opacity = 0; win.style.transform = `translate(${x}px, ${y + 4}px)`; x += W * 24 + 6;
      parts.push(win);
      parts.push(block(34, "#b5506a", "Q"));
      parts.forEach((g, k) => setTimeout(() => {
        g.style.opacity = 1;
        if (g.dataset.to) g.style.transform = g.dataset.to;
      }, 120 * k + 50));
      setTimeout(showAnswer, 120 * parts.length + 700);
    }, 900);
    svg.setAttribute("viewBox", "0 30 1000 390");
  }
  function showAnswer() {
    const rc = (window.RESULTS && window.RESULTS.retrievalCost) || [];
    const row = (r) => `<div class="meter-row" style="grid-template-columns:1fr auto"><span>${ES.esc(r.label)}</span><b style="color:${r.ours ? "var(--good)" : "var(--ink)"}">${r.iphone > 0 ? "+" : "−"}${Math.abs(r.iphone).toFixed(2)} s</b></div>`;
    abox.innerHTML = `<h4>Question about the past</h4>
      <div class="q">“What did I crack into the bowl at the start?”</div>
      <div class="a">You cracked an egg into the bowl at the beginning.<small>From the KV memory, chunks 0:10 and 0:14, placed back without re-encoding a frame.</small></div>
      <h4 style="margin-top:14px">Time added to the first token, iPhone 17 Pro</h4>${rc.map(row).join("")}`;
  }
  function resume() {
    asking = false;
    if (ansLayer) ansLayer.remove();
    ansLayer = null;
    svg.querySelector("#sim-bars").innerHTML = "";
    bars = {};
    Object.values(chunks).forEach((c) => c.g.classList.remove("hit"));
    svg.setAttribute("viewBox", "0 30 1000 322");
    ask.textContent = "Ask: “What did I crack into the bowl at the start?”";
    answerIdle();
    layout();
    setPlaying(true);
  }

  // ----- controls -----
  ask.addEventListener("click", doAsk);
  document.getElementById("sim-play").addEventListener("click", () => { if (asking) resume(); else setPlaying(!playing); });
  document.getElementById("sim-reset").addEventListener("click", () => reset(true));
  ES.seg(document.querySelector("#sim .seg"), "data-mode", (m) => { mode = m; reset(true); });

  reset(false);
  let started = false;
  new IntersectionObserver((ents) => ents.forEach((e) => {
    if (e.isIntersecting && !started && !ES.reduceMotion) { started = true; setPlaying(true); }
    if (!e.isIntersecting && playing) { setPlaying(false); svg.dataset.autopaused = "1"; }
    else if (e.isIntersecting && svg.dataset.autopaused) { svg.dataset.autopaused = ""; if (!asking && now < END) setPlaying(true); }
  }), { threshold: 0.35 }).observe(svg);
})();
