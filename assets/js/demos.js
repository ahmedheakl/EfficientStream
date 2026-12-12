// Demo gallery: one video file, each scene played from its own start time, with a transcript synced to playback.
(function () {
  const ES = window.ES, ALL = window.DEMOS || [];
  if (!ALL.length) return;
  const $ = (id) => document.getElementById(id);
  const v = $("demo-video"), stage = $("stage"), big = $("big-play");
  const bPrev = $("d-prev"), bPlay = $("d-play"), bNext = $("d-next"), bMute = $("d-mute"), bAuto = $("d-auto"), bFull = $("d-full");
  const rail = $("rail"), fill = $("rail-fill"), head = $("rail-head"), marks = $("rail-marks"), timeEl = $("d-time");
  const tags = $("d-tags"), title = $("d-title"), blurb = $("d-blurb"), note = $("d-note");
  const tr = $("transcript"), items = $("demo-items"), filters = $("demo-filters");
  const SRC = ALL[0].video;
  const KIND = {
    user: { who: "Request", icon: "i-mic" },
    alert: { who: "Alert", icon: "i-alert" },
    app: { who: "EfficientStream", icon: "i-speaker" },
    box: { who: "On screen", icon: "i-target" },
    card: { who: "Tool", icon: "i-tool" },
  };
  const CHAPTERS = ["Safety", "Care & accessibility", "Find & remember", "Agent"];

  let list = ALL.slice(), cur = 0, srcSet = false, autoNext = true, lastCurrent = -2, raf = 0, dragging = false;
  const demo = () => list[cur];
  const local = () => v.currentTime - demo().start;

  // ----- filters -----
  [["All", ALL.length]].concat(CHAPTERS.map((c) => [c, ALL.filter((d) => d.chapter === c).length])).forEach(([c, n], i) => {
    const b = ES.h("button", { class: "chip", type: "button", "aria-pressed": String(i === 0) }, `${ES.esc(c)}<span class="count">${n}</span>`);
    b.addEventListener("click", () => {
      [...filters.children].forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
      const wasPlaying = !v.paused;
      list = c === "All" ? ALL.slice() : ALL.filter((d) => d.chapter === c);
      renderItems();
      select(0, wasPlaying);
    });
    filters.appendChild(b);
  });

  function renderItems() {
    items.innerHTML = "";
    list.forEach((d, i) => {
      const b = ES.h("button", { class: "demo-item", type: "button" },
        `<img src="${d.poster}" alt="" loading="lazy" width="86" height="48"><span><span class="t">${ES.esc(d.title)}</span><br><span class="c">${ES.esc(d.chapter)} · ${ES.fmt(d.duration)}</span></span>`);
      b.addEventListener("click", () => select(i, true));
      items.appendChild(b);
    });
  }

  // ----- one scene -----
  function render() {
    const d = demo();
    tags.innerHTML = `<span class="tag brand">${ES.esc(d.chapter)}</span>` + d.skills.map((s) => `<span class="tag">${ES.esc(s)}</span>`).join("") + `<span class="tag">${ES.esc(d.view)}</span>`;
    title.textContent = d.title;
    blurb.textContent = d.blurb;
    let n = d.note ? ES.esc(d.note) : "";
    if (d.credit) n += (n ? " " : "") + (d.credit[1] ? `<a href="${d.credit[1]}" target="_blank" rel="noopener">${ES.esc(d.credit[0])}</a>` : ES.esc(d.credit[0])) + ".";
    note.innerHTML = n;
    note.hidden = !n;
    v.poster = d.poster;
    [...items.children].forEach((x, i) => x.setAttribute("aria-current", String(i === cur)));

    marks.innerHTML = "";
    d.events.forEach((e) => {
      const m = ES.h("button", { class: "rail-mark k-" + e.kind, type: "button", "aria-label": `${KIND[e.kind].who} at ${ES.fmt(e.t)}` });
      m.style.left = (100 * e.t / d.duration) + "%";
      m.addEventListener("pointerdown", (ev) => ev.stopPropagation());
      m.addEventListener("click", (ev) => { ev.stopPropagation(); seek(e.t - 0.8, true); });
      m.addEventListener("mouseenter", (ev) => ES.tip.show(`<b>${KIND[e.kind].who} · ${ES.fmt(e.t)}</b>${ES.esc(e.text || (e.card && e.card.title) || "")}`, ev.clientX, ev.clientY));
      m.addEventListener("mouseleave", () => ES.tip.hide());
      marks.appendChild(m);
    });

    tr.innerHTML = `<h4>Transcript, from the phone's log</h4>`;
    d.events.forEach((e, i) => {
      const k = KIND[e.kind];
      let body = e.text ? `<div class="txt">${ES.esc(e.text)}</div>` : "";
      if (e.card) {
        body += `<div class="mini-card"><div class="mc-h"><span>${ES.esc(e.card.title)}</span><span>${ES.esc(e.card.tag)}</span></div><dl>` +
          e.card.rows.map((r) => `<dt>${ES.esc(r[0])}</dt><dd>${ES.esc(r[1])}</dd>`).join("") + `</dl></div>`;
      }
      let pills = "";
      if (e.box) pills += `<span class="lat">${ES.icon("i-target")}${ES.esc(e.box)}</span>`;
      (e.chips || []).forEach((c) => (pills += `<span class="lat">${ES.icon("i-zap")}${ES.esc(c)}</span>`));
      const row = ES.h("div", { class: "ev future k-" + e.kind, role: "button", tabindex: "0", "data-i": i },
        `<div class="dot">${ES.icon(k.icon)}</div><div><div class="who">${k.who}<span class="ts">${ES.fmt(e.t)}</span></div>${body}${pills ? "<div>" + pills + "</div>" : ""}</div>`);
      const go = () => seek(e.t - 0.8, true);
      row.addEventListener("click", go);
      row.addEventListener("keydown", (ev) => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); go(); } });
      tr.appendChild(row);
    });
    lastCurrent = -2;
  }

  function select(i, play) {
    cur = (i + list.length) % list.length;
    render();
    if (srcSet || play) seek(0, play);
    else update(0);
  }

  function ensureSrc() {
    if (srcSet) return;
    srcSet = true;
    v.preload = "auto";
    v.src = SRC;
  }

  function seek(t, play) {
    ensureSrc();
    const d = demo();
    t = Math.max(0, Math.min(t, d.duration - 0.15));
    const go = () => {
      v.currentTime = d.start + t + 0.02;
      if (play) v.play().catch(() => {});
    };
    if (v.readyState < 1) v.addEventListener("loadedmetadata", go, { once: true });
    else go();
    update(t);
  }

  function update(t) {
    const d = demo();
    if (t == null) t = local();
    t = Math.max(0, Math.min(t, d.duration));
    const pct = 100 * t / d.duration;
    fill.style.width = pct + "%";
    head.style.left = pct + "%";
    rail.setAttribute("aria-valuenow", String(Math.round(pct)));
    timeEl.textContent = `${ES.fmt(t)} / ${ES.fmt(d.duration)}`;
    let curI = -1;
    d.events.forEach((e, i) => { if (e.t <= t + 0.05) curI = i; });
    if (curI !== lastCurrent) {
      [...tr.querySelectorAll(".ev")].forEach((el, i) => {
        el.classList.toggle("future", i > curI);
        el.classList.toggle("current", i === curI);
      });
      const el = tr.querySelector(`.ev[data-i="${curI}"]`);
      if (el && curI >= 0 && tr.scrollHeight > tr.clientHeight) {
        const top = el.offsetTop - tr.clientHeight / 2 + el.clientHeight / 2;
        tr.scrollTo({ top, behavior: ES.reduceMotion ? "auto" : "smooth" });
      }
      lastCurrent = curI;
    }
  }

  function tick() {
    const d = demo(), t = local();
    if (!dragging && t >= d.duration - 0.05) {
      if (autoNext) { select(cur + 1, true); }
      else { v.pause(); update(d.duration); }
      return;
    }
    if (t > -0.5 && t < d.duration + 0.5) update(t);
    else if (!v.paused && !v.seeking && v.readyState >= 1) v.currentTime = d.start + 0.02;  // a seek that did not stick
  }
  function loop() { tick(); if (!v.paused) raf = requestAnimationFrame(loop); }

  // ----- events -----
  function playIcon() {
    const p = !v.paused;
    stage.classList.toggle("playing", p);
    bPlay.innerHTML = ES.icon(p ? "i-pause" : "i-play");
    bPlay.setAttribute("aria-label", p ? "Pause" : "Play");
  }
  v.addEventListener("play", () => { playIcon(); cancelAnimationFrame(raf); raf = requestAnimationFrame(loop); const fv = $("full-video"); if (fv && !fv.paused) fv.pause(); });
  v.addEventListener("pause", playIcon);
  v.addEventListener("waiting", () => stage.classList.add("waiting"));
  ["playing", "canplay", "seeked"].forEach((ev) => v.addEventListener(ev, () => stage.classList.remove("waiting")));
  v.addEventListener("timeupdate", () => { if (v.paused) tick(); });

  function toggle() {
    if (!srcSet) return seek(0, true);
    if (v.paused) {
      if (local() >= demo().duration - 0.2 || local() < -0.1) seek(0, true);
      else v.play().catch(() => {});
    } else v.pause();
  }
  big.addEventListener("click", toggle);
  bPlay.addEventListener("click", toggle);
  v.addEventListener("click", toggle);
  bPrev.addEventListener("click", () => select(cur - 1, !v.paused));
  bNext.addEventListener("click", () => select(cur + 1, !v.paused));
  bMute.addEventListener("click", () => {
    v.muted = !v.muted;
    bMute.innerHTML = ES.icon(v.muted ? "i-mute" : "i-speaker");
    bMute.setAttribute("aria-label", v.muted ? "Unmute" : "Mute");
  });
  bAuto.addEventListener("click", () => {
    autoNext = !autoNext;
    bAuto.setAttribute("aria-pressed", String(autoNext));
    bAuto.style.color = autoNext ? "var(--brand)" : "";
    bAuto.title = autoNext ? "Autoplay next: on" : "Autoplay next: off";
  });
  bAuto.style.color = "var(--brand)";
  bFull.addEventListener("click", () => {
    if (document.fullscreenElement) return document.exitFullscreen();
    if (stage.requestFullscreen) stage.requestFullscreen();
    else if (v.webkitEnterFullscreen) v.webkitEnterFullscreen();
  });

  function railSeek(ev) {
    const r = rail.getBoundingClientRect();
    const f = Math.max(0, Math.min(1, (ev.clientX - r.left) / r.width));
    seek(f * demo().duration, !v.paused);
  }
  rail.addEventListener("pointerdown", (ev) => { dragging = true; rail.setPointerCapture(ev.pointerId); railSeek(ev); });
  rail.addEventListener("pointermove", (ev) => { if (dragging) railSeek(ev); });
  rail.addEventListener("pointerup", () => (dragging = false));
  rail.addEventListener("pointercancel", () => (dragging = false));
  rail.addEventListener("keydown", (ev) => {
    if (ev.key === "ArrowLeft" || ev.key === "ArrowRight") {
      ev.preventDefault(); ev.stopPropagation();
      seek(local() + (ev.key === "ArrowLeft" ? -2 : 2), !v.paused);
    }
  });

  // keyboard: only while the gallery is on screen
  const section = document.getElementById("demos");
  document.addEventListener("keydown", (ev) => {
    if (ev.defaultPrevented || ev.metaKey || ev.ctrlKey || ev.altKey) return;
    const tag = (document.activeElement && document.activeElement.tagName) || "";
    if (/INPUT|TEXTAREA|SELECT/.test(tag)) return;
    const r = section.getBoundingClientRect();
    if (r.top > window.innerHeight * 0.5 || r.bottom < window.innerHeight * 0.4) return;
    if (ev.key === "ArrowRight") { ev.preventDefault(); select(cur + 1, !v.paused); }
    else if (ev.key === "ArrowLeft") { ev.preventDefault(); select(cur - 1, !v.paused); }
    else if (ev.key === " " && (document.activeElement === document.body || section.contains(document.activeElement)) && !(document.activeElement && document.activeElement.matches("button, [role=button]"))) {
      ev.preventDefault(); toggle();
    }
  });

  // pause when scrolled away
  new IntersectionObserver((ents) => ents.forEach((e) => { if (!e.isIntersecting && !v.paused) v.pause(); }), { threshold: 0.15 }).observe(stage);

  renderItems();
  select(0, false);
})();
