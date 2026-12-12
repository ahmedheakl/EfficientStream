// Shared helpers and page-level behavior.
(function () {
  const ES = (window.ES = {});
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  ES.reduceMotion = reduce;

  ES.svg = function (tag, attrs, parent) {
    const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
    if (attrs) for (const k in attrs) el.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(el);
    return el;
  };
  ES.h = function (tag, attrs, html) {
    const el = document.createElement(tag);
    if (attrs) for (const k in attrs) {
      if (k === "class") el.className = attrs[k];
      else el.setAttribute(k, attrs[k]);
    }
    if (html != null) el.innerHTML = html;
    return el;
  };
  ES.esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  ES.fmt = function (t) {
    t = Math.max(0, t || 0);
    const m = Math.floor(t / 60), s = Math.floor(t % 60);
    return m + ":" + String(s).padStart(2, "0");
  };
  ES.icon = (id) => `<svg aria-hidden="true"><use href="#${id}"/></svg>`;
  ES.css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

  // pressed-state segmented controls
  ES.seg = function (root, attr, onChange) {
    const btns = [...root.querySelectorAll("button")];
    btns.forEach((b) => b.addEventListener("click", () => {
      btns.forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
      onChange(b.getAttribute(attr), b);
    }));
  };

  // tooltip
  const tip = document.getElementById("tip");
  ES.tip = {
    show(html, x, y) {
      tip.innerHTML = html;
      tip.classList.add("show");
      const r = tip.getBoundingClientRect();
      let left = x + 14, top = y + 14;
      if (left + r.width > window.innerWidth - 8) left = x - r.width - 14;
      if (top + r.height > window.innerHeight - 8) top = y - r.height - 14;
      tip.style.left = Math.max(8, left) + "px";
      tip.style.top = Math.max(8, top) + "px";
    },
    hide() { tip.classList.remove("show"); },
  };
  window.addEventListener("scroll", () => ES.tip.hide(), { passive: true });

  // theme
  const tbtn = document.getElementById("theme-toggle");
  function isDark() {
    const t = document.documentElement.getAttribute("data-theme");
    if (t) return t === "dark";
    return window.matchMedia("(prefers-color-scheme: dark)").matches;
  }
  function paintToggle() { tbtn.innerHTML = ES.icon(isDark() ? "i-sun" : "i-moon"); }
  tbtn.addEventListener("click", () => {
    const next = isDark() ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    try { localStorage.setItem("es-theme", next); } catch (e) {}
    paintToggle();
    document.dispatchEvent(new CustomEvent("es-theme"));
  });
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { paintToggle(); document.dispatchEvent(new CustomEvent("es-theme")); });
  paintToggle();

  // nav: border on scroll, active section
  const nav = document.getElementById("nav");
  const links = [...document.querySelectorAll(".nav-links a")];
  const secs = links.map((a) => document.querySelector(a.getAttribute("href"))).filter(Boolean);
  function onScroll() {
    nav.classList.toggle("scrolled", window.scrollY > 8);
    let cur = null;
    for (const s of secs) if (s.getBoundingClientRect().top < 120) cur = s;
    links.forEach((a) => a.classList.toggle("active", cur && a.getAttribute("href") === "#" + cur.id));
  }
  window.addEventListener("scroll", onScroll, { passive: true });
  onScroll();

  // reveal on scroll
  const io = new IntersectionObserver((ents) => {
    ents.forEach((e) => { if (e.isIntersecting) { e.target.classList.add("in"); io.unobserve(e.target); } });
  }, { rootMargin: "0px 0px -8% 0px" });
  document.querySelectorAll(".reveal").forEach((el) => io.observe(el));

  // count-up stats
  const cio = new IntersectionObserver((ents) => {
    ents.forEach((e) => {
      if (!e.isIntersecting) return;
      cio.unobserve(e.target);
      const el = e.target, span = el.querySelector("span");
      const target = parseFloat(el.dataset.count), dec = +el.dataset.dec || 0, pre = el.dataset.prefix || "";
      if (reduce) return;
      const t0 = performance.now(), dur = 1300;
      (function step(now) {
        const p = Math.min(1, (now - t0) / dur), k = 1 - Math.pow(1 - p, 3);
        span.textContent = pre + (target * k).toFixed(dec);
        if (p < 1) requestAnimationFrame(step);
      })(t0);
    });
  }, { threshold: 0.6 });
  document.querySelectorAll(".stat .num").forEach((el) => cio.observe(el));

  // hero loop: no autoplay with reduced motion
  const hv = document.getElementById("hero-video"), hp = document.getElementById("hero-play");
  function heroIcon() {
    hp.innerHTML = ES.icon(hv.paused ? "i-play" : "i-pause");
    hp.setAttribute("aria-label", hv.paused ? "Play the background video" : "Pause the background video");
  }
  if (!reduce) hv.play().catch(() => {}).finally(heroIcon);
  else heroIcon();
  hp.addEventListener("click", () => { hv.paused ? hv.play() : hv.pause(); });
  hv.addEventListener("play", heroIcon);
  hv.addEventListener("pause", heroIcon);

  // lightbox for figures
  const lb = document.getElementById("lightbox"), lbImg = lb.querySelector("img");
  document.querySelectorAll(".fig img").forEach((img) => {
    img.addEventListener("click", () => { lbImg.src = img.currentSrc || img.src; lbImg.alt = img.alt; lb.classList.add("open"); lb.querySelector(".close").focus(); });
  });
  lb.addEventListener("click", () => lb.classList.remove("open"));
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") lb.classList.remove("open"); });

  // bibtex
  const cb = document.getElementById("copy-bib");
  cb.addEventListener("click", async () => {
    const txt = document.getElementById("bib-text").textContent;
    try { await navigator.clipboard.writeText(txt); }
    catch (e) {
      const r = document.createRange(); r.selectNodeContents(document.getElementById("bib-text"));
      const s = window.getSelection(); s.removeAllRanges(); s.addRange(r); document.execCommand("copy"); s.removeAllRanges();
    }
    cb.querySelector("span").textContent = "Copied";
    setTimeout(() => (cb.querySelector("span").textContent = "Copy"), 1600);
  });

  // qualitative tabs
  const qt = [...document.querySelectorAll("#qual-tabs button")];
  qt.forEach((b) => b.addEventListener("click", () => {
    qt.forEach((x) => {
      x.setAttribute("aria-pressed", String(x === b));
      document.getElementById(x.getAttribute("aria-controls")).hidden = x !== b;
    });
  }));

  // full video chapters
  const fv = document.getElementById("full-video"), ch = document.getElementById("chapters");
  const chapters = [...(window.DEMO_CHAPTERS || [])];
  (window.DEMOS || []).forEach((d) => chapters.push({ title: d.title, at: d.start, scene: true }));
  chapters.sort((a, b) => a.at - b.at);
  chapters.forEach((c) => {
    const b = ES.h("button", { type: "button" }, `<span>${ES.fmt(c.at)}</span>${ES.esc(c.title)}`);
    if (!c.scene) b.style.fontWeight = "600";
    b.addEventListener("click", () => {
      const go = () => { fv.currentTime = c.at + 0.05; fv.play().catch(() => {}); };
      if (fv.readyState < 1) { fv.preload = "auto"; fv.load(); fv.addEventListener("loadedmetadata", go, { once: true }); }
      else go();
    });
    ch.appendChild(b);
  });
})();
