/* Présidentielle 2027 — dashboard. Plain SVG, no dependency. */
(function () {
  "use strict";

  const NS = "http://www.w3.org/2000/svg";
  const MONTHS = ["janv.", "févr.", "mars", "avr.", "mai", "juin", "juil.", "août", "sept.", "oct.", "nov.", "déc."];
  const SERIES = [
    { key: "p", label: "Prévision combinée", var: "--series-1" },
    { key: "model", label: "Modèle (sondages + alt data)", var: "--series-2" },
    { key: "market", label: "Marchés prédictifs", var: "--series-3" },
  ];
  let DATA = null;
  const byName = {};

  // ---------------------------------------------------------------- helpers
  const $ = (id) => document.getElementById(id);
  const css = (v) => getComputedStyle(document.querySelector(".viz-root")).getPropertyValue(v).trim();

  function el(tag, attrs, parent) {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs || {}) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }
  function h(tag, attrs, parent, text) {
    const e = document.createElement(tag);
    for (const k in attrs || {}) e.setAttribute(k, attrs[k]);
    if (text != null) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
  }
  function txt(parent, x, y, s, attrs) {
    const t = el("text", Object.assign({ x, y }, attrs || {}), parent);
    t.textContent = s;
    return t;
  }
  function pct(p, digits) {
    if (p == null || isNaN(p)) return "–";
    if (p > 0 && p < 0.005) return "< 1 %";
    if (p > 0.995 && p < 1) return "> 99 %";
    return (100 * p).toFixed(digits || 0).replace(".", ",") + " %";
  }
  function pts(v, d) {
    if (v == null || isNaN(v)) return "–";
    return v.toFixed(d == null ? 1 : d).replace(".", ",");
  }
  function d2s(s) {
    const d = new Date(s + "T00:00:00");
    return d.getDate() + " " + MONTHS[d.getMonth()] + " " + d.getFullYear();
  }
  function d2short(d) { return d.getDate() === 1 ? MONTHS[d.getMonth()] : d.getDate() + " " + MONTHS[d.getMonth()]; }
  function shortName(n) {
    const w = n.split(" ");
    if (w.length >= 3 && ["Le", "de", "La", "Du"].includes(w[w.length - 2])) return w.slice(-2).join(" ");
    return w[w.length - 1];
  }
  function parseD(s) { return new Date(s + "T00:00:00"); }
  function isoLocal(t) {
    const d = new Date(t);
    return d.getFullYear() + "-" + String(d.getMonth() + 1).padStart(2, "0") + "-" + String(d.getDate()).padStart(2, "0");
  }
  function m2s(s) { const d = parseD(s); return MONTHS[d.getMonth()] + " " + d.getFullYear(); }
  function width(node) { return Math.max(280, Math.floor(node.getBoundingClientRect().width)); }
  function niceMax(v) {
    const steps = [0.05, 0.1, 0.2, 0.25, 0.5, 1, 2, 5, 10, 20, 25, 40, 50, 60, 80, 100];
    for (const s of steps) if (v <= s) return s;
    return Math.ceil(v / 10) * 10;
  }
  function ticks(max, n) {
    const raw = max / (n || 4);
    const mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw) || raw;
    const out = [];
    for (let v = 0; v <= max + 1e-9; v += step) out.push(+v.toFixed(10));
    return out;
  }
  function swatch(parent, color) {
    const s = h("span", { class: "swatch" }, parent);
    s.style.background = color;
    return s;
  }
  function roundedBar(parent, x, y, w, hgt, fill, r) {
    // square at the baseline (left), rounded data-end (right)
    r = Math.min(r == null ? 4 : r, hgt / 2, Math.max(w, 0));
    if (w <= 0.5) return null;
    const d = `M${x},${y}H${x + w - r}A${r},${r} 0 0 1 ${x + w},${y + r}V${y + hgt - r}A${r},${r} 0 0 1 ${x + w - r},${y + hgt}H${x}Z`;
    return el("path", { d, fill, class: "bar" }, parent);
  }

  // ---------------------------------------------------------------- tooltip
  const tip = () => $("tip");
  function showTip(evt, title, rows) {
    const t = tip();
    t.replaceChildren();
    if (title) h("div", { class: "t-title" }, t, title);
    for (const r of rows) {
      const row = h("div", { class: "t-row" }, t);
      if (r.color) { const i = h("i", {}, row); i.style.background = r.color; }
      h("b", {}, row, r.value);
      h("span", {}, row, r.label || "");
    }
    t.hidden = false;
    const x = evt.clientX != null ? evt.clientX : evt.target.getBoundingClientRect().right;
    const y = evt.clientY != null ? evt.clientY : evt.target.getBoundingClientRect().top;
    const bw = t.offsetWidth, bh = t.offsetHeight;
    t.style.left = Math.min(window.innerWidth - bw - 8, x + 14) + "px";
    t.style.top = Math.max(8, Math.min(window.innerHeight - bh - 8, y - bh / 2)) + "px";
  }
  function hideTip() { tip().hidden = true; }
  function bindTip(node, fn) {
    node.setAttribute("tabindex", "0");
    node.addEventListener("pointermove", (e) => { const c = fn(e); showTip(e, c.title, c.rows); });
    node.addEventListener("focus", (e) => { const c = fn(e); showTip(e, c.title, c.rows); });
    node.addEventListener("pointerleave", hideTip);
    node.addEventListener("blur", hideTip);
  }

  // ---------------------------------------------------------------- tables
  function table(container, head, rows) {
    container.replaceChildren();
    const wrap = h("div", { class: "table-wrap" }, container);
    const t = h("table", { class: "data" }, wrap);
    const tr = h("tr", {}, h("thead", {}, t));
    head.forEach((c) => h("th", {}, tr, c));
    const tb = h("tbody", {}, t);
    rows.forEach((r) => { const row = h("tr", {}, tb); r.forEach((c) => h("td", {}, row, c)); });
  }
  function legend(container, items, kind) {
    container.replaceChildren();
    for (const it of items) {
      const k = h("span", { class: "key" }, container);
      const i = h("i", { class: kind === "line" ? "line" : "" }, k);
      i.style.background = css(it.var);
      h("span", {}, k, it.label);
    }
  }

  // ---------------------------------------------------------------- charts
  /** Ranked rows, each with up to 3 thin bars (combined, model, market). */
  function groupedBars(container, rows, opt) {
    container.replaceChildren();
    const W = width(container);
    const labelW = Math.min(190, W * 0.34), valueW = 48;
    const barH = 7, gap = 2, rowPad = 12;
    const n = opt.series.length;
    const rowH = n * barH + (n - 1) * gap + rowPad;
    const top = 18, H = top + rows.length * rowH + 4;
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": opt.aria }, container);
    const plotW = W - labelW - valueW;
    const max = opt.max || niceMax(Math.max(...rows.flatMap((r) => opt.series.map((s) => r[s.key] || 0))));
    const x = (v) => labelW + (v / max) * plotW;
    for (const t of ticks(max, 4)) {
      el("line", { x1: x(t), x2: x(t), y1: top - 4, y2: H - 4, class: "grid" }, svg);
      txt(svg, x(t), 11, pct(t), { "text-anchor": "middle" });
    }
    el("line", { x1: labelW, x2: labelW, y1: top - 4, y2: H - 4, class: "axis" }, svg);
    rows.forEach((r, i) => {
      const y0 = top + i * rowH + rowPad / 2;
      const g = el("g", { class: "row" }, svg);
      const cy = y0 + (n * barH + (n - 1) * gap) / 2;
      el("circle", { cx: 6, cy, r: 5, fill: r.color, stroke: css("--surface-1"), "stroke-width": 2 }, g);
      txt(g, 16, cy + 4, r.name, { class: "t-primary" });
      opt.series.forEach((s, k) => {
        const v = r[s.key];
        const y = y0 + k * (barH + gap);
        if (v != null) roundedBar(g, labelW, y, x(v) - labelW, barH, css(s.var), 3.5);
        if (k === 0 || opt.labelAll) {
          txt(g, Math.min(x(v || 0) + 6, W - valueW + 6), y + barH - 0.5, pct(v), { class: k === 0 ? "t-strong" : "" });
        }
      });
      const hit = el("rect", { x: 0, y: y0 - rowPad / 2, width: W, height: rowH, class: "hit" }, g);
      bindTip(hit, () => ({ title: r.name + (r.party ? " · " + r.party : ""),
        rows: opt.series.map((s) => ({ color: css(s.var), value: pct(r[s.key], 1), label: s.label }))
          .concat(opt.extra ? opt.extra(r) : []) }));
    });
  }

  /** Interval (q05-q95 thin, q25-q75 thick, median dot) per candidate. */
  function intervals(container, rows) {
    container.replaceChildren();
    const W = width(container);
    const labelW = Math.min(190, W * 0.34), valueW = 92, rowH = 26, top = 18;
    const H = top + rows.length * rowH + 6;
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Intervalles de score au premier tour" }, container);
    const max = niceMax(Math.max(...rows.map((r) => r.share.q95)));
    const plotW = W - labelW - valueW;
    const x = (v) => labelW + (v / max) * plotW;
    for (const t of ticks(max, 5)) {
      el("line", { x1: x(t), x2: x(t), y1: top - 4, y2: H - 4, class: "grid" }, svg);
      txt(svg, x(t), 11, t + " %", { "text-anchor": "middle" });
    }
    const c1 = css("--series-1"), surf = css("--surface-1");
    rows.forEach((r, i) => {
      const cy = top + i * rowH + rowH / 2;
      const g = el("g", { class: "row" }, svg);
      el("circle", { cx: 6, cy, r: 5, fill: r.color, stroke: surf, "stroke-width": 2 }, g);
      txt(g, 16, cy + 4, r.name, { class: "t-primary" });
      if (r.p_run < 0.95) txt(g, labelW - 8, cy + 4, pct(r.p_run), { "text-anchor": "end", "font-size": 11 });
      const s = r.share;
      el("line", { x1: x(s.q05), x2: x(s.q95), y1: cy, y2: cy, stroke: c1, "stroke-width": 2, "stroke-linecap": "round", opacity: 0.55 }, g);
      el("rect", { x: x(s.q25), y: cy - 4, width: Math.max(x(s.q75) - x(s.q25), 1), height: 8, rx: 4, fill: c1, opacity: 0.35 }, g);
      if (r.expected_share != null) {
        const ex = x(r.expected_share);
        el("path", { d: `M${ex},${cy - 6}L${ex + 5},${cy}L${ex},${cy + 6}L${ex - 5},${cy}Z`, fill: "none", stroke: css("--text-primary"), "stroke-width": 1.5 }, g);
      }
      el("circle", { cx: x(s.q50), cy, r: 5, fill: c1, stroke: surf, "stroke-width": 2 }, g);
      txt(g, W - valueW + 8, cy + 4, `${pts(s.q50, 0)} % (${pts(s.q05, 0)}–${pts(s.q95, 0)})`, { class: "t-primary" });
      const hit = el("rect", { x: 0, y: cy - rowH / 2, width: W, height: rowH, class: "hit" }, g);
      bindTip(hit, () => ({ title: r.name + " · si candidat (" + pct(r.p_run) + " de chances)", rows: [
        { value: pts(s.q50) + " %", label: "médiane simulée au 1er tour" },
        { value: pts(s.q25, 0) + "–" + pts(s.q75, 0) + " %", label: "50 % des simulations" },
        { value: pts(s.q05, 0) + "–" + pts(s.q95, 0) + " %", label: "90 % des simulations" },
        { value: pts(r.expected_share) + " %", label: "moyenne des sondages, champ le plus probable" },
      ] }));
    });
  }

  /** Duel rows: chance of the duel, then a meter of the first-named candidate's chance to win it. */
  function duels(container, pairs) {
    container.replaceChildren();
    const W = width(container);
    const rowH = 58, top = 2;
    const H = top + pairs.length * rowH;
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Duels de second tour" }, container);
    const c1 = css("--series-1"), track = css("--wash-1"), surf = css("--surface-1");
    pairs.forEach((p, i) => {
      // favourite first
      const aw = p.p_a_wins >= 0.5;
      const A = aw ? p.a : p.b, B = aw ? p.b : p.a, pa = aw ? p.p_a_wins : 1 - p.p_a_wins;
      const y = top + i * rowH;
      const g = el("g", { class: "row" }, svg);
      txt(g, 0, y + 14, `${A} – ${B}`, { class: "t-primary" });
      txt(g, W, y + 14, pct(p.prob) + " de chances", { "text-anchor": "end", class: "t-strong" });
      const by = y + 22, bh = 8;
      el("rect", { x: 0, y: by, width: W, height: bh, rx: 4, fill: track }, g);
      if (pa * W > 1) roundedBar(g, 0, by, pa * W, bh, c1, 4);
      el("line", { x1: W / 2, x2: W / 2, y1: by - 3, y2: by + bh + 3, stroke: surf, "stroke-width": 2 }, g);
      txt(g, 0, by + bh + 15, `${shortName(A)} gagne ${pct(pa)}${p.polled ? "" : " · duel jamais sondé"}`, { "font-size": 11.5 });
      const hit = el("rect", { x: 0, y, width: W, height: rowH, class: "hit" }, g);
      bindTip(hit, () => ({ title: `${A} – ${B}` + (p.polled ? "" : " · jamais sondé"), rows: [
        { value: pct(p.prob, 1), label: "chance que ce duel ait lieu" },
        { color: c1, value: pct(pa), label: A + " gagne" },
        { value: pct(1 - pa), label: B + " gagne" },
      ] }));
    });
  }

  /** Small-multiple line panels sharing an x-axis. */
  function smallLines(container, panels, opt) {
    container.replaceChildren();
    const cw = width(container);
    const cols = Math.max(1, Math.floor((cw + 18) / (opt.minW || 250)));
    const W = Math.floor((cw - (cols - 1) * 18) / cols), H = opt.height || 150;
    const m = { l: 34, r: 10, t: 8, b: 22 };
    const [x0, x1] = opt.xDomain.map((d) => d.getTime());
    for (const p of panels) {
      const box = h("div", { class: "sm-panel" }, container);
      const h3 = h("h3", {}, box);
      if (p.color) swatch(h3, p.color);
      h("span", {}, h3, p.title);
      if (p.note) h("p", { class: "sm-note" }, box, p.note);
      const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": p.title }, box);
      const yMax = p.yMax || opt.yMax;
      const yMin = p.yMin != null ? p.yMin : (opt.yMin || 0);
      const X = (t) => m.l + ((t - x0) / (x1 - x0)) * (W - m.l - m.r);
      const Y = (v) => H - m.b - ((v - yMin) / (yMax - yMin)) * (H - m.t - m.b);
      const tks = p.yTicks || opt.yTicks || ticks(yMax - yMin, 3).map((t) => t + yMin);
      for (const t of tks) {
        if (t < yMin || t > yMax) continue;
        el("line", { x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t), class: "grid" }, svg);
        txt(svg, m.l - 6, Y(t) + 4, opt.yFmt ? opt.yFmt(t) : String(t), { "text-anchor": "end", "font-size": 11 });
      }
      el("line", { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, class: "axis" }, svg);
      const xt = opt.xTicks || [];
      let lastX = -1e9;
      for (const d of xt) {
        const xx = X(d.getTime());
        if (xx < m.l + 8 || xx > W - m.r - 8 || xx - lastX < 46) continue;
        lastX = xx;
        txt(svg, xx, H - 6, opt.xFmt ? opt.xFmt(d) : d2short(d), { "text-anchor": "middle", "font-size": 11 });
      }
      if (p.band) {
        const up = p.band.map((b) => `${X(b.t)},${Y(Math.min(b.hi, yMax))}`).join("L");
        const lo = p.band.slice().reverse().map((b) => `${X(b.t)},${Y(Math.max(b.lo, yMin))}`).join("L");
        if (p.band.length) el("path", { d: `M${up}L${lo}Z`, fill: css("--wash-1") }, svg);
      }
      if (p.dots) for (const d of p.dots) {
        el("circle", { cx: X(d.t), cy: Y(Math.min(d.v, yMax)), r: 2.2, fill: css("--dot-muted") }, svg);
      }
      for (const s of p.series) {
        if (!s.points.length) continue;
        const d = "M" + s.points.map((q) => `${X(q.t).toFixed(1)},${Y(q.v).toFixed(1)}`).join("L");
        el("path", { d, fill: "none", stroke: css(s.var), "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }, svg);
        const last = s.points[s.points.length - 1];
        el("circle", { cx: X(last.t), cy: Y(last.v), r: 4, fill: css(s.var), stroke: css("--surface-1"), "stroke-width": 2 }, svg);
      }
      // crosshair + tooltip
      const cross = el("line", { y1: m.t, y2: H - m.b, class: "axis", visibility: "hidden" }, svg);
      const hit = el("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, class: "hit" }, svg);
      const allT = Array.from(new Set(p.series.flatMap((s) => s.points.map((q) => q.t)))).sort((a, b) => a - b);
      bindTip(hit, (e) => {
        const r = svg.getBoundingClientRect();
        const px = e.clientX != null ? (e.clientX - r.left) * (W / r.width) : W - m.r;
        const t = x0 + ((px - m.l) / (W - m.l - m.r)) * (x1 - x0);
        let best = allT[0];
        for (const q of allT) if (Math.abs(q - t) < Math.abs(best - t)) best = q;
        cross.setAttribute("x1", X(best)); cross.setAttribute("x2", X(best)); cross.setAttribute("visibility", "visible");
        const rows = p.series.map((s) => {
          const q = s.points.find((z) => z.t === best);
          return { color: css(s.var), value: q ? opt.vFmt(q.v) : "–", label: s.label };
        });
        if (p.band) { const b = p.band.find((z) => z.t === best); if (b) rows.push({ value: opt.vFmt(b.lo) + "–" + opt.vFmt(b.hi), label: "intervalle à 95 %" }); }
        return { title: p.title + " · " + (opt.monthly ? m2s(isoLocal(best)) : d2s(isoLocal(best))), rows };
      });
      hit.addEventListener("pointerleave", () => cross.setAttribute("visibility", "hidden"));
    }
  }

  /** Square-ish heat matrix with values inside cells. */
  function heat(container, rowsL, colsL, value, opt) {
    container.replaceChildren();
    const W = width(container);
    const labelW = opt.labelW || Math.min(150, W * 0.3), top = opt.top || 70;
    const cw = Math.max(opt.minCell || 14, (W - labelW) / colsL.length);
    const ch = opt.cellH || Math.min(34, Math.max(18, cw * 0.8));
    const H = top + rowsL.length * ch + 4;
    const svg = el("svg", { viewBox: `0 0 ${labelW + cw * colsL.length} ${H}`, role: "img", "aria-label": opt.aria }, container);
    colsL.forEach((c, j) => {
      if (opt.colLabel === false) return;
      const lab = opt.colFmt ? opt.colFmt(c, j) : c;
      if (lab == null) return;
      const t = txt(svg, labelW + j * cw + cw / 2, top - 8, lab, { "font-size": 11, transform: `rotate(-40 ${labelW + j * cw + cw / 2} ${top - 8})` });
      t.setAttribute("text-anchor", "start");
    });
    rowsL.forEach((r, i) => {
      txt(svg, labelW - 8, top + i * ch + ch / 2 + 4, opt.rowFmt ? opt.rowFmt(r) : r, { "text-anchor": "end", class: "t-primary", "font-size": 12 });
      colsL.forEach((c, j) => {
        const v = value(r, c);
        if (v == null) return;
        const fill = opt.color(v);
        const cell = el("rect", { x: labelW + j * cw + 1, y: top + i * ch + 1, width: cw - 2, height: ch - 2, rx: 3, fill, class: "cell" }, svg);
        if (opt.showValue && cw > 30) {
          const lum = luminance(fill);
          txt(svg, labelW + j * cw + cw / 2, top + i * ch + ch / 2 + 4, opt.fmt(v), {
            "text-anchor": "middle", "font-size": 11, style: `fill:${lum > 0.45 ? "#0b0b0b" : "#ffffff"}`, "pointer-events": "none" });
        }
        bindTip(cell, () => opt.tip(r, c, v));
      });
    });
  }
  function hexToRgb(hx) {
    const m = hx.replace("#", "").match(/.{2}/g);
    return m ? m.map((x) => parseInt(x, 16) / 255) : [0.5, 0.5, 0.5];
  }
  function luminance(col) {
    const rgb = col.startsWith("rgb") ? col.match(/[\d.]+/g).slice(0, 3).map((v) => v / 255) : hexToRgb(col);
    const lin = rgb.map((c) => (c <= 0.03928 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4)));
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2];
  }
  function mix(a, b, t) {
    const A = hexToRgb(a), B = hexToRgb(b);
    const c = A.map((v, i) => Math.round(255 * (v + (B[i] - v) * t)));
    return `rgb(${c[0]},${c[1]},${c[2]})`;
  }
  /** Diverging scale: -1 .. 0 .. +1 -> neg .. mid .. pos */
  function diverging(v) {
    const t = Math.max(-1, Math.min(1, v));
    return t >= 0 ? mix(css("--div-mid"), css("--div-pos"), t) : mix(css("--div-mid"), css("--div-neg"), -t);
  }

  // ---------------------------------------------------------------- sections
  function renderHero() {
    const c = DATA.candidates[0];
    $("hero-value").textContent = pct(c.p_win);
    $("hero-name").textContent = c.name + " (" + c.party + ")";
    $("hero-swatch").style.background = c.color;
    $("hero-sub").textContent = `Modèle ${pct(c.p_win_model)} · marchés ${pct(c.p_win_market)} · qualification au 2nd tour ${pct(c.p_qualify)}`;
    const k = $("kpis"); k.replaceChildren();
    const top = DATA.pairs[0];
    const second = DATA.candidates[1];
    const items = [
      ["Jours avant le 1er tour", String(DATA.meta.days_to_vote), d2s(DATA.meta.first_round)],
      ["Challenger principal", shortName(second.name), pct(second.p_win) + " de chances de victoire"],
      ["Duel le plus probable", top ? `${shortName(top.a)} – ${shortName(top.b)}` : "–", top ? pct(top.prob) + " des simulations" : ""],
      ["Sondages analysés", String(DATA.meta.n_polls), `${DATA.meta.n_scenarios} scénarios en 8 mois · dernier le ${d2s(DATA.meta.last_poll)}`],
    ];
    for (const [l, v, n] of items) {
      const d = h("div", { class: "kpi" }, k);
      h("p", { class: "k-label" }, d, l); h("p", { class: "k-value" }, d, v); h("p", { class: "k-note" }, d, n);
    }
  }

  function candRows(filterFn, limit) {
    return DATA.candidates.filter(filterFn).slice(0, limit);
  }

  function renderWin() {
    const rows = candRows((c) => (c.p_win || 0) >= 0.004 || (c.p_win_market || 0) >= 0.01, 12)
      .map((c) => Object.assign({}, c, { p: c.p_win, model: c.p_win_model, market: c.p_win_market }));
    legend($("legend-win"), SERIES);
    groupedBars($("chart-win"), rows, { series: SERIES, aria: "Probabilité de victoire par candidat", labelAll: false,
      extra: (r) => [{ value: pct(r.p_run), label: "chance d'être candidat (" + r.p_run_source + ")" },
                     { value: pct(r.p_win_if_qualified), label: "chance de gagner si qualifié (modèle)" }] });
    table($("table-win"), ["Candidat", "Combinée", "Modèle", "Marchés", "Candidature"],
      rows.map((r) => [r.name, pct(r.p, 1), pct(r.model, 1), pct(r.market, 1), pct(r.p_run)]));
  }

  function renderQual() {
    const rows = DATA.candidates.filter((c) => c.p_qualify != null && ((c.p_qualify || 0) >= 0.01 || (c.p_qualify_market || 0) >= 0.03))
      .sort((a, b) => b.p_qualify - a.p_qualify).slice(0, 10)
      .map((c) => Object.assign({}, c, { p: c.p_qualify, model: c.p_qualify_model, market: c.p_qualify_market }));
    legend($("legend-qual"), SERIES);
    groupedBars($("chart-qual"), rows, { series: SERIES, max: 1, aria: "Probabilité de qualification au second tour",
      extra: (r) => [{ value: pct(r.p_first), label: "chance d'arriver en tête au 1er tour (modèle)" }] });
    table($("table-qual"), ["Candidat", "Combinée", "Modèle", "Marchés", "En tête au 1er tour"],
      rows.map((r) => [r.name, pct(r.p, 1), pct(r.model, 1), pct(r.market, 1), pct(r.p_first, 1)]));
  }

  function renderPairs() {
    const pairs = DATA.pairs.slice(0, 7);
    duels($("chart-pairs"), pairs);
    table($("table-pairs"), ["Duel", "Probabilité du duel", "Victoire du 1er nommé"],
      pairs.map((p) => [`${p.a} – ${p.b}`, pct(p.prob, 1), pct(p.p_a_wins, 1)]));
  }

  function renderShare() {
    const rows = DATA.candidates.filter((c) => c.share && DATA.main.includes(c.name) && (c.p_run || 0) >= 0.1)
      .sort((a, b) => b.share.q50 - a.share.q50);
    intervals($("chart-share"), rows);
    table($("table-share"), ["Candidat", "Médiane", "50 %", "90 %", "Sondages (champ probable)", "Candidature"],
      rows.map((r) => [r.name, pts(r.share.q50) + " %", `${pts(r.share.q25, 0)}–${pts(r.share.q75, 0)} %`,
        `${pts(r.share.q05, 0)}–${pts(r.share.q95, 0)} %`, r.expected_share != null ? pts(r.expected_share) + " %" : "–", pct(r.p_run)]));
  }

  function monthTicks(a, b) {
    const out = []; const d = new Date(a.getFullYear(), a.getMonth() + 1, 1);
    while (d <= b) { out.push(new Date(d)); d.setMonth(d.getMonth() + 1); }
    return out;
  }

  function renderHistory() {
    const hist = DATA.history;
    if (!hist.length) return;
    const names = DATA.candidates.filter((c) => DATA.main.includes(c.name)).slice(0, 6).map((c) => c.name);
    const dates = Array.from(new Set(hist.map((r) => r.date))).sort();
    const x0 = parseD(dates[0]), x1 = parseD(dates[dates.length - 1]);
    const panels = names.map((n) => {
      const rows = hist.filter((r) => r.candidate === n).sort((a, b) => (a.date < b.date ? -1 : 1));
      const s = (k) => rows.filter((r) => r[k] != null).map((r) => ({ t: parseD(r.date).getTime(), v: 100 * r[k] }));
      const series = [
        { label: SERIES[0].label, var: SERIES[0].var, points: s("p_win_ensemble") },
        { label: SERIES[1].label, var: SERIES[1].var, points: s("p_win") },
        { label: SERIES[2].label, var: SERIES[2].var, points: s("p_win_market") },
      ];
      const mx = Math.max(10, ...series.flatMap((z) => z.points.map((q) => q.v)));
      return { title: n, color: byName[n] && byName[n].color, series, yMax: mx > 50 ? 100 : niceMax(mx) };
    });
    legend($("legend-hist"), SERIES, "line");
    smallLines($("chart-hist"), panels, { xDomain: [x0, x1], xTicks: monthTicks(x0, x1), vFmt: (v) => pts(v, 0) + " %", yFmt: (t) => t + " %", height: 150 });
    const last = dates.slice(-30);
    table($("table-hist"), ["Date", "Candidat", "Combinée", "Modèle", "Marchés"],
      hist.filter((r) => last.includes(r.date) && names.includes(r.candidate)).sort((a, b) => (a.date < b.date ? 1 : -1))
        .map((r) => [d2s(r.date), r.candidate, pct(r.p_win_ensemble, 1), pct(r.p_win, 1), pct(r.p_win_market, 1)]));
  }

  function renderPolls() {
    const names = DATA.candidates.filter((c) => DATA.main.includes(c.name) && c.n_poll_obs >= 4 && (c.p_run || 0) >= 0.05)
      .sort((a, b) => (b.poll_level || 0) - (a.poll_level || 0)).slice(0, 12).map((c) => c.name);
    const tr = DATA.trend, po = DATA.polls;
    const allD = tr.map((r) => r.date).concat(po.map((r) => r.end_date)).sort();
    const x0 = parseD(allD[0]), x1 = parseD(allD[allD.length - 1]);
    const panels = names.map((n) => {
      const t = tr.filter((r) => r.candidate === n);
      const p = po.filter((r) => r.candidate === n);
      const line = t.map((r) => ({ t: parseD(r.date).getTime(), v: r.share }));
      const band = t.map((r) => ({ t: parseD(r.date).getTime(), lo: Math.max(0, r.share - 1.96 * r.se), hi: r.share + 1.96 * r.se }));
      const dots = p.map((r) => ({ t: parseD(r.end_date).getTime(), v: r.share }));
      const mx = Math.max(4, ...dots.map((d) => d.v), ...band.map((b) => b.hi));
      const c = byName[n];
      return { title: n, color: c && c.color, series: [{ label: "moyenne des sondages", var: "--series-1", points: line }],
        band, dots, yMax: niceMax(mx * 1.05), note: c ? `${pts(c.poll_level)} % aujourd'hui (±${pts(1.96 * c.poll_se)}) · ${c.n_poll_obs} mesures` : "" };
    });
    smallLines($("chart-polls"), panels, { xDomain: [x0, x1], xTicks: monthTicks(x0, x1), vFmt: (v) => pts(v) + " %", yFmt: (t) => t + " %", height: 140 });
    table($("table-polls"), ["Fin du terrain", "Institut", "Candidat", "Score", "Scénario"],
      po.slice().sort((a, b) => (a.end_date < b.end_date ? 1 : -1)).slice(0, 400)
        .map((r) => [d2s(r.end_date), r.pollster, r.candidate, pts(r.share) + " %", r.scenario_id]));
  }

  function renderH2H() {
    const f = DATA.finalists.filter((n) => byName[n] && (byName[n].p_qualify_model || 0) >= 0.01);
    const val = {};
    DATA.h2h.forEach((r) => { val[r.a + "|" + r.b] = r.p; });
    const short = (n) => shortName(n);
    const grp = (n) => (byName[n] && byName[n].party === "RN" ? "RN" : n);
    heat($("chart-h2h"), f, f, (r, c) => (r === c || grp(r) === grp(c) ? null : val[r + "|" + c]), {
      aria: "Matrice des duels", top: 64, showValue: true, fmt: (v) => pct(v), rowFmt: short, colFmt: short,
      color: (v) => diverging((v - 0.5) * 2),
      tip: (r, c, v) => ({ title: `${r} contre ${c}`, rows: [{ value: pct(v, 1), label: `${short(r)} gagne` }, { value: pct(1 - v, 1), label: `${short(c)} gagne` }] }),
    });
    const lg = $("legend-h2h"); lg.replaceChildren();
    h("span", {}, lg, "La colonne gagne");
    const ramp = h("span", { class: "ramp" }, lg);
    ramp.style.background = `linear-gradient(90deg, ${css("--div-neg")}, ${css("--div-mid")}, ${css("--div-pos")})`;
    h("span", {}, lg, "La ligne gagne");
    table($("table-h2h"), ["Ligne", "Colonne", "La ligne gagne"], DATA.h2h.map((r) => [r.a, r.b, pct(r.p, 1)]));
  }

  function renderHouse() {
    const hs = DATA.house;
    if (!hs.length) return;
    const cands = Array.from(new Set(hs.map((r) => r.candidate)));
    const recent = (c) => c.last_poll && (parseD(DATA.meta.asof) - parseD(c.last_poll)) / 864e5 <= 30;
    const order = DATA.candidates.filter((c) => cands.includes(c.name) && recent(c))
      .sort((a, b) => (b.poll_level || 0) - (a.poll_level || 0)).map((c) => c.name).slice(0, 7);
    const pollsters = Array.from(new Set(hs.map((r) => r.pollster))).sort();
    const v = {};
    hs.forEach((r) => { v[r.pollster + "|" + r.candidate] = r; });
    const short = shortName;
    heat($("chart-house"), pollsters, order, (p, c) => (v[p + "|" + c] ? v[p + "|" + c].effect : null), {
      aria: "Effets d'instituts", top: 64, showValue: true, fmt: (x) => (x > 0 ? "+" : "") + pts(x), colFmt: short,
      color: (x) => diverging(x / 3),
      tip: (p, c, x) => ({ title: `${p} · ${c}`, rows: [{ value: (x > 0 ? "+" : "") + pts(x) + " pt", label: "écart à la moyenne des instituts" },
        { value: String(v[p + "|" + c].n), label: "mesures" }] }),
    });
    table($("table-house"), ["Institut", "Candidat", "Effet (points)", "Mesures"], hs.map((r) => [r.pollster, r.candidate, pts(r.effect), String(r.n)]));
  }

  function renderAlt() {
    const m = DATA.meta.altdata_model || {};
    const k = $("alt-model"); k.replaceChildren();
    const coef = m.coef || {}, sd = m.coef_sd || {};
    const items = [
      ["Effet d'un pic d'attention", coef.surge != null ? (coef.surge >= 0 ? "+" : "") + pts(coef.surge, 2) + " pt" : "en attente",
        coef.surge != null ? `sur 14 jours, par écart-type (±${pts(sd.surge, 2)})` : "historique insuffisant"],
      ["Effet de la tonalité presse", coef.tone != null ? (coef.tone >= 0 ? "+" : "") + pts(coef.tone, 2) + " pt" : "en attente",
        coef.tone != null ? `par point de tonalité GDELT (±${pts(sd.tone, 2)})` : "historique insuffisant"],
      ["Pouvoir prédictif hors échantillon", m.oos_rmse_gain != null ? (m.oos_rmse_gain >= 0 ? "+" : "") + pts(m.oos_rmse_gain, 1) + " %" : "en attente",
        "réduction de l'erreur vs « pas de changement »"],
      ["Sources actives", String(Object.values(DATA.meta.altdata_status || {}).filter((x) => x > 0).length) + " / 7",
        Object.entries(DATA.meta.altdata_status || {}).filter(([, x]) => x > 0).map(([s]) => s).join(", ") || "aucune pour l'instant"],
    ];
    for (const [l, v, n] of items) {
      const d = h("div", { class: "kpi" }, k);
      h("p", { class: "k-label" }, d, l); h("p", { class: "k-value" }, d, v); h("p", { class: "k-note" }, d, n);
    }
    const s = DATA.surge.filter((r) => r.surge != null);
    const c = $("chart-surge");
    if (!s.length) {
      c.replaceChildren(); h("p", { class: "sub" }, c, "Les séries d'attention se remplissent à chaque collecte quotidienne (90 jours d'historique nécessaires pour la référence).");
      return;
    }
    const names = DATA.main.filter((n) => s.some((r) => r.candidate === n)).slice(0, 10);
    const dates = Array.from(new Set(s.map((r) => r.date))).sort().slice(-90);
    const v = {};
    s.forEach((r) => { v[r.candidate + "|" + r.date] = r.surge; });
    heat(c, names, dates, (n, d) => v[n + "|" + d], {
      aria: "Pic d'attention par candidat et par jour", top: 30, cellH: 22, minCell: 3, showValue: false, labelW: 150,
      colFmt: (d, j) => (parseD(d).getDate() === 1 ? MONTHS[parseD(d).getMonth()] : null),
      color: (z) => diverging(z / 2.5),
      tip: (n, d, z) => ({ title: `${n} · ${d2s(d)}`, rows: [{ value: (z >= 0 ? "+" : "") + pts(z, 2), label: "écarts-types vs ses 90 jours précédents" }] }),
    });
    const lg = $("legend-surge"); lg.replaceChildren();
    h("span", {}, lg, "Moins d'attention que d'habitude");
    const ramp = h("span", { class: "ramp" }, lg);
    ramp.style.background = `linear-gradient(90deg, ${css("--div-neg")}, ${css("--div-mid")}, ${css("--div-pos")})`;
    h("span", {}, lg, "Plus que d'habitude");
    table($("table-surge"), ["Date", "Candidat", "Pic d'attention (σ)", "Tonalité relative"],
      DATA.surge.filter((r) => dates.slice(-14).includes(r.date)).sort((a, b) => (a.date < b.date ? 1 : -1))
        .map((r) => [d2s(r.date), r.candidate, pts(r.surge, 2), pts(r.tone, 2)]));
  }

  function renderEcon() {
    const e = DATA.economy;
    const c = $("chart-econ");
    if (!e.length) { c.replaceChildren(); h("p", { class: "sub" }, c, "Séries Eurostat chargées à la prochaine collecte."); return; }
    const labels = { unemployment: "Taux de chômage (%)", inflation: "Inflation IPCH sur un an (%)", consumer_confidence: "Confiance des ménages (solde)" };
    const ds = e.map((r) => r.date).sort();
    const x0 = parseD(ds[0]), x1 = parseD(ds[ds.length - 1]);
    const yearTicks = []; for (let y = x0.getFullYear() + 1; y <= x1.getFullYear(); y++) yearTicks.push(new Date(y, 0, 1));
    const panels = Object.keys(labels).filter((k) => e.some((r) => r.series === k)).map((k) => {
      const pts_ = e.filter((r) => r.series === k).map((r) => ({ t: parseD(r.date).getTime(), v: r.value }));
      const lo = Math.min(...pts_.map((p) => p.v)), hi = Math.max(...pts_.map((p) => p.v));
      const pad = (hi - lo) * 0.1 || 1;
      const last = pts_[pts_.length - 1];
      return { title: labels[k], note: `Dernier point : ${pts(last.v)} (${m2s(isoLocal(last.t))})`,
        series: [{ label: labels[k], var: "--series-1", points: pts_ }], yMin: Math.floor(lo - pad), yMax: Math.ceil(hi + pad) };
    });
    smallLines(c, panels, { xDomain: [x0, x1], xTicks: yearTicks, xFmt: (d) => String(d.getFullYear()), vFmt: (v) => pts(v), height: 110, minW: 300, monthly: true });
    table($("table-econ"), ["Mois", "Série", "Valeur"], e.slice().sort((a, b) => (a.date < b.date ? 1 : -1)).slice(0, 60)
      .map((r) => [r.date.slice(0, 7), labels[r.series] || r.series, pts(r.value)]));
  }

  function renderEvents() {
    const ol = $("events"); ol.replaceChildren();
    for (const ev of DATA.events.slice(0, 40)) {
      const li = h("li", {}, ol);
      h("time", { datetime: ev.date }, li, d2s(ev.date));
      h("span", {}, li, ev.text);
    }
  }

  function renderAccuracy() {
    const acc = DATA.accuracy || {};
    const sc = acc.scores || {}, bs = acc.backtest_summary || {}, bt = acc.backtest || [];
    const k = $("acc-kpis"); k.replaceChildren();
    const kpi = (l, v, n) => { const d = h("div", { class: "kpi" }, k);
      h("p", { class: "k-label" }, d, l); h("p", { class: "k-value" }, d, v); h("p", { class: "k-note" }, d, n); };
    kpi("Prévisions archivées", (sc.n_days || 0) + (sc.n_days > 1 ? " jours" : " jour"),
      sc.first_date ? "depuis le " + d2s(sc.first_date) + " · jamais réécrites" : "à partir du prochain passage");
    if (sc.winner && sc.winner.combined) {
      const w = sc.winner;
      kpi("Score de Brier du vainqueur", pts(w.combined.brier_mean, 3).replace(".", ","),
        `combinée · modèle ${pts(w.model ? w.model.brier_mean : null, 3)} · marchés ${pts(w.market ? w.market.brier_mean : null, 3)} · hasard ${pts(w.uniform_brier_mean, 3)} (plus bas = mieux)`);
    } else {
      kpi("Notation", sc.status === "first_round" ? "1er tour noté" : "En attente",
        sc.status === "first_round" ? "vainqueur noté le 2 mai 2027" : "qualification le 18 avril, vainqueur le 2 mai 2027");
    }
    for (const y of ["2022", "2017"]) {
      const b = bs[y];
      if (!b) continue;
      kpi(`Rejoué sur ${y}`, `${shortName(b.winner)} : ${pct(b.p_winner_mean)}`,
        `chance moyenne donnée au futur vainqueur · Brier ${pts(b.brier_mean, 2)} contre ${pts(b.uniform_brier_mean, 2)} au hasard`);
    }
    const panels = [];
    const c = $("chart-acc");
    if (sc.winner && sc.winner.daily && sc.winner.daily.length) {
      const daily = sc.winner.daily;
      const ser = SERIES.map((s2, i) => ({ label: s2.label, var: s2.var,
        points: daily.filter((r) => r["brier_" + ["combined", "model", "market"][i]] != null)
          .map((r) => ({ t: parseD(r.date).getTime(), v: r["brier_" + ["combined", "model", "market"][i]] })) }));
      const ds = daily.map((r) => r.date).sort();
      panels.push({ title: "Score de Brier quotidien (vainqueur, plus bas = mieux)", series: ser, yMax: 1, yMin: 0,
        yTicks: [0, 0.25, 0.5, 0.75, 1], x: [parseD(ds[0]), parseD(ds[ds.length - 1])], fmt: (v) => pts(v, 3) });
    }
    c.replaceChildren();
    if (panels.length) {
      legend($("legend-acc"), SERIES, "line");
      const p = panels[0];
      const box = h("div", {}, c);
      smallLines(box, [p], { xDomain: p.x, xTicks: monthTicks(p.x[0], p.x[1]), vFmt: p.fmt, yFmt: (t) => pts(t, 2), height: 160, minW: 5000 });
    } else {
      $("legend-acc").replaceChildren();
    }
    const yrs = Array.from(new Set(bt.map((r) => r.year))).sort();
    const btPanels = yrs.map((y) => {
      const rows = bt.filter((r) => r.year === y).sort((a, b) => (a.asof < b.asof ? -1 : 1));
      const win = (bs[String(y)] || {}).winner || "";
      return { title: `${y} · chance de victoire donnée à ${win.includes(" ") ? win : "Emmanuel " + win}`, note: "vainqueur réel ; rejoué semaine par semaine",
        series: [{ label: "modèle rejoué", var: "--series-1", points: rows.map((r) => ({ t: parseD(r.asof).getTime(), v: 100 * r.p_winner })) }],
        yMax: 100, yTicks: [0, 25, 50, 75, 100], x: [parseD(rows[0].asof), parseD(rows[rows.length - 1].asof)] };
    });
    for (const p of btPanels) {
      const box = h("div", {}, c);
      smallLines(box, [p], { xDomain: p.x, xTicks: monthTicks(p.x[0], p.x[1]), vFmt: (v) => pts(v, 0) + " %", yFmt: (t) => t + " %", height: 140, minW: 5000 });
    }
    table($("table-acc"), ["Élection", "Date", "Jours avant le vote", "Chance donnée au vainqueur", "Brier", "Brier au hasard"],
      bt.slice().sort((a, b) => (a.asof < b.asof ? 1 : -1)).map((r) => [String(r.year), d2s(r.asof), String(r.T), pct(r.p_winner), pts(r.brier, 3), pts(r.brier_uniform, 3)]));
  }

  // ---------------------------------------------------------------- combined-probability time series
  const EVO = { hidden: new Set(), scale: "lin", slots: null };

  function renderEvolution() {
    const hist = (DATA.history || []).filter((r) => r.p_win_ensemble != null);
    const c = $("chart-evo");
    if (!hist.length) { c.replaceChildren(); return; }
    const dates = Array.from(new Set(hist.map((r) => r.date))).sort();
    const lastD = dates[dates.length - 1];
    // the 8 most likely candidates today keep the same colour for the whole session
    if (!EVO.slots) {
      const today = hist.filter((r) => r.date === lastD).sort((a, b) => b.p_win_ensemble - a.p_win_ensemble).slice(0, 8);
      EVO.slots = today.map((r, i) => ({ name: r.candidate, var: "--cat-" + (i + 1) }));
    }
    const slots = EVO.slots;
    const firstLive = (hist.find((r) => r.kind === "live") || {}).date;

    // toggles = legend
    const chips = $("chips-evo"); chips.replaceChildren();
    for (const sl of slots) {
      const b = h("button", { class: "chip", type: "button", "aria-pressed": String(!EVO.hidden.has(sl.name)) }, chips);
      const i = h("i", {}, b); i.style.background = css(sl.var);
      h("span", {}, b, sl.name);
      b.addEventListener("click", () => {
        if (EVO.hidden.has(sl.name)) EVO.hidden.delete(sl.name);
        else if (slots.length - EVO.hidden.size > 1) EVO.hidden.add(sl.name);
        renderEvolution();
      });
    }

    const series = slots.filter((sl) => !EVO.hidden.has(sl.name)).map((sl) => ({
      name: sl.name, var: sl.var,
      points: hist.filter((r) => r.candidate === sl.name).sort((a, b) => (a.date < b.date ? -1 : 1))
        .map((r) => ({ t: parseD(r.date).getTime(), v: r.p_win_ensemble })),
    }));

    c.replaceChildren();
    const W = width(c), H = 380;
    const m = { l: 46, r: 150, t: 12, b: 26 };
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Probabilité de victoire combinée dans le temps" }, c);
    const x0 = parseD(dates[0]).getTime(), x1 = parseD(lastD).getTime();
    const X = (t) => m.l + ((t - x0) / Math.max(x1 - x0, 1)) * (W - m.l - m.r);
    const vmax = Math.max(0.05, ...series.flatMap((s2) => s2.points.map((p2) => p2.v)));
    const log = EVO.scale === "log";
    const lo = 0.002, hi = log ? Math.min(1, vmax * 1.3) : Math.min(1, niceMax(vmax * 100) / 100);
    const Y = log
      ? (v) => { const a = Math.log(lo), b = Math.log(hi); return H - m.b - ((Math.log(Math.max(v, lo)) - a) / (b - a)) * (H - m.t - m.b); }
      : (v) => H - m.b - (v / hi) * (H - m.t - m.b);
    const yt = log ? [0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1].filter((t) => t <= hi * 1.001)
                   : ticks(hi * 100, 5).map((t) => t / 100);
    for (const t of yt) {
      el("line", { x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t), class: "grid" }, svg);
      txt(svg, m.l - 6, Y(t) + 4, t === 0 ? "0 %" : pts(100 * t, t < 0.01 ? 1 : 0) + " %", { "text-anchor": "end", "font-size": 11 });
    }
    el("line", { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, class: "axis" }, svg);
    let lastX = -1e9;
    for (const d of monthTicks(parseD(dates[0]), parseD(lastD))) {
      const xx = X(d.getTime());
      if (xx - lastX < 46 || xx > W - m.r - 10) continue;
      lastX = xx;
      txt(svg, xx, H - 8, d2short(d), { "text-anchor": "middle", "font-size": 11 });
    }
    if (firstLive && firstLive > dates[0]) {
      const xl = X(parseD(firstLive).getTime());
      el("line", { x1: xl, x2: xl, y1: m.t, y2: H - m.b, stroke: css("--axis"), "stroke-dasharray": "3 3" }, svg);
      txt(svg, xl - 6, m.t + 10, "← recalculé", { "text-anchor": "end", "font-size": 11 });
      if (W - m.r - xl > 50) txt(svg, xl + 6, m.t + 10, "publié →", { "font-size": 11 });
    }
    const surf = css("--surface-1");
    for (const s2 of series) {
      if (!s2.points.length) continue;
      const d = "M" + s2.points.map((q) => `${X(q.t).toFixed(1)},${Y(q.v).toFixed(1)}`).join("L");
      el("path", { d, fill: "none", stroke: css(s2.var), "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }, svg);
    }
    // direct labels at the line ends, nudged apart
    const ends = series.filter((s2) => s2.points.length).map((s2) => {
      const q = s2.points[s2.points.length - 1];
      return { s: s2, x: X(q.t), y: Y(q.v), v: q.v };
    }).sort((a, b) => a.y - b.y);
    const gap = 14;
    for (let i = 1; i < ends.length; i++) ends[i].ly = Math.max(ends[i].y, (ends[i - 1].ly != null ? ends[i - 1].ly : ends[i - 1].y) + gap);
    if (ends.length) ends[0].ly = ends[0].y;
    const over = ends.length ? ends[ends.length - 1].ly - (H - m.b) : 0;
    if (over > 0) ends.forEach((e) => { e.ly -= over; });
    for (const e of ends) {
      el("circle", { cx: e.x, cy: e.y, r: 4, fill: css(e.s.var), stroke: surf, "stroke-width": 2 }, svg);
      txt(svg, e.x + 10, e.ly + 4, `${shortName(e.s.name)} ${pct(e.v)}`, { class: "t-primary", "font-size": 12 });
    }
    // crosshair + tooltip
    const cross = el("line", { y1: m.t, y2: H - m.b, class: "axis", visibility: "hidden" }, svg);
    const hit = el("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, class: "hit" }, svg);
    const allT = dates.map((d) => parseD(d).getTime());
    bindTip(hit, (e) => {
      const r = svg.getBoundingClientRect();
      const px = e.clientX != null ? (e.clientX - r.left) * (W / r.width) : W - m.r;
      const t = x0 + ((px - m.l) / (W - m.l - m.r)) * (x1 - x0);
      let best = allT[0];
      for (const q of allT) if (Math.abs(q - t) < Math.abs(best - t)) best = q;
      cross.setAttribute("x1", X(best)); cross.setAttribute("x2", X(best)); cross.setAttribute("visibility", "visible");
      const rows = series.map((s2) => ({ s: s2, q: s2.points.find((z) => z.t === best) }))
        .filter((o) => o.q).sort((a, b) => b.q.v - a.q.v)
        .map((o) => ({ color: css(o.s.var), value: pct(o.q.v, 1), label: o.s.name }));
      const iso = isoLocal(best);
      return { title: d2s(iso) + (firstLive && iso >= firstLive ? " · publié" : " · recalculé"), rows };
    });
    hit.addEventListener("pointerleave", () => cross.setAttribute("visibility", "hidden"));

    const names = slots.map((sl) => sl.name);
    const byDate = {};
    hist.filter((r) => names.includes(r.candidate)).forEach((r) => { (byDate[r.date] = byDate[r.date] || {})[r.candidate] = r.p_win_ensemble; });
    table($("table-evo"), ["Date"].concat(names.map(shortName)),
      Object.keys(byDate).sort().reverse().map((d) => [d2s(d)].concat(names.map((n) => pct(byDate[d][n], 1)))));
  }

  function renderMeta() {
    $("d-first").textContent = d2s(DATA.meta.first_round);
    $("d-second").textContent = d2s(DATA.meta.second_round);
    $("foot-update").textContent = `Dernière mise à jour : ${DATA.meta.updated} · ${DATA.meta.n_sims.toLocaleString("fr-FR")} simulations · données au ${d2s(DATA.meta.asof)}.`;
    const repo = "https://github.com/Charleslez114/French-elections-2027";
    const l = $("links"); l.replaceChildren();
    const add = (href, label) => { const a = h("a", { href }, l, label); l.appendChild(document.createTextNode(" · ")); return a; };
    add(repo + "/blob/main/METHODOLOGY.md", "Méthodologie complète");
    add(repo, "Code source");
    add("data/forecast.json", "Données du tableau de bord (JSON)");
    add(repo + "/blob/main/data/forecasts/history.csv", "Historique des prévisions (CSV)");
    if (l.lastChild) l.removeChild(l.lastChild);
  }

  function renderAll() {
    if (!DATA) return;
    renderMeta(); renderHero(); renderWin(); renderQual(); renderPairs(); renderShare();
    renderHistory(); renderPolls(); renderH2H(); renderHouse(); renderAlt(); renderEcon(); renderEvents();
    renderAccuracy(); renderEvolution();
  }

  // ---------------------------------------------------------------- theme
  function applyTheme(v) {
    if (v === "auto") document.documentElement.removeAttribute("data-theme");
    else document.documentElement.setAttribute("data-theme", v);
    try { localStorage.setItem("fe27-theme", v); } catch (e) { /* storage unavailable */ }
    renderAll();
  }
  let saved = "auto";
  try { saved = localStorage.getItem("fe27-theme") || "auto"; } catch (e) { /* ignore */ }
  $("theme").value = saved;
  if (saved !== "auto") document.documentElement.setAttribute("data-theme", saved);
  $("theme").addEventListener("change", (e) => applyTheme(e.target.value));
  $("scale-evo").addEventListener("change", (e) => { EVO.scale = e.target.value; renderEvolution(); });
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", renderAll);
  let rt = null;
  window.addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(renderAll, 150); });

  fetch("data/forecast.json", { cache: "no-cache" })
    .then((r) => r.json())
    .then((d) => {
      DATA = d;
      d.candidates.forEach((c) => { byName[c.name] = c; });
      renderAll();
    })
    .catch((err) => {
      const p = document.createElement("p");
      p.textContent = "Impossible de charger les données : " + err;
      document.querySelector(".page").prepend(p);
    });
})();
