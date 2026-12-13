// The interactive page for cue_plot.py: inlined into the HTML it writes.
//
// The top half is pure logic (no DOM), exported for tests/cue_plot.test.js. The
// bottom half, initPage, wires it to the page: a zoomable main chart, an overview
// strip with a draggable window, a draggable threshold line, a peak list, series
// toggles, a hover readout, and the view and threshold kept in the URL hash.
"use strict";

const CuePlot = (() => {
  // ------------------------------------------------------------ pure logic

  const TICK_STEPS = [0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200];

  // base64 bytes (score * 255, written by cue_plot.encode_scores) to 0..1 floats.
  function decodeScores(b64) {
    const bin = atob(b64);
    const out = new Float32Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i) / 255;
    return out;
  }

  // One value per pixel for the view t0..t1: the max of the buckets the pixel
  // covers, so a peak one bucket wide is never lost. NaN past the data's end.
  function reduceMax(ys, bucketS, t0, t1, width) {
    const out = new Float32Array(width);
    const n = ys.length;
    const dt = (t1 - t0) / width;
    for (let p = 0; p < width; p++) {
      const a = t0 + p * dt;
      let i0 = Math.floor(a / bucketS);
      let i1 = Math.max(i0, Math.ceil((a + dt) / bucketS) - 1);
      if (i0 >= n || i1 < 0) {
        out[p] = NaN;
        continue;
      }
      i0 = Math.max(i0, 0);
      i1 = Math.min(i1, n - 1);
      let m = ys[i0];
      for (let i = i0 + 1; i <= i1; i++) if (ys[i] > m) m = ys[i];
      out[p] = m;
    }
    return out;
  }

  // Peaks scoring thresh or more, strongest first within each spacingS window
  // (a rhythmic bumper also scores well a beat either side), returned in time order.
  function findPeaks(ys, bucketS, thresh, spacingS) {
    const n = ys.length;
    const cands = [];
    for (let i = 0; i < n; i++) {
      const v = ys[i];
      if (v < thresh) continue;
      if (i > 0 && ys[i - 1] > v) continue;
      if (i < n - 1 && ys[i + 1] > v) continue;
      cands.push(i);
    }
    cands.sort((a, b) => ys[b] - ys[a] || a - b);
    const gap = spacingS / bucketS;
    const kept = [];
    for (const i of cands) if (kept.every((k) => Math.abs(k - i) >= gap)) kept.push(i);
    kept.sort((a, b) => a - b);
    return kept.map((i) => ({ i, t: i * bucketS, score: ys[i] }));
  }

  // The best score below thresh that is not part of a peak (within spacingS of
  // one): how much margin the threshold has over chance matches.
  function bestBelow(ys, bucketS, thresh, peaks, spacingS) {
    const gap = spacingS / bucketS;
    const idx = peaks.map((p) => p.i);
    let best = 0;
    let j = 0;
    for (let i = 0; i < ys.length; i++) {
      const v = ys[i];
      if (v >= thresh || v <= best) continue;
      while (j < idx.length && idx[j] <= i - gap) j++;
      if (j < idx.length && idx[j] < i + gap) continue;
      best = v;
    }
    return best;
  }

  function niceStep(span, maxTicks) {
    return TICK_STEPS.find((s) => span / s <= maxTicks) ?? TICK_STEPS[TICK_STEPS.length - 1];
  }

  // m:ss (or h:mm:ss), with as many decimals as step needs.
  function fmtTime(t, step) {
    const d = step >= 1 ? 0 : Math.min(3, Math.ceil(-Math.log10(step) - 1e-9));
    const scale = 10 ** d;
    let units = Math.round(Math.max(t, 0) * scale);
    const h = Math.floor(units / (3600 * scale));
    units -= h * 3600 * scale;
    const m = Math.floor(units / (60 * scale));
    units -= m * 60 * scale;
    const s = (units / scale).toFixed(d).padStart(d ? 3 + d : 2, "0");
    return h ? `${h}:${String(m).padStart(2, "0")}:${s}` : `${m}:${s}`;
  }

  // Ordered, inside 0..duration, and at least minSpan wide (or the whole episode).
  function normaliseView(a, b, duration, minSpan) {
    let t0 = Math.min(a, b);
    let t1 = Math.max(a, b);
    const ms = Math.min(minSpan, duration);
    if (t1 - t0 < ms) {
      const c = (t0 + t1) / 2;
      t0 = c - ms / 2;
      t1 = c + ms / 2;
    }
    if (t1 - t0 >= duration) return { t0: 0, t1: duration };
    if (t0 < 0) {
      t1 -= t0;
      t0 = 0;
    }
    if (t1 > duration) {
      t0 -= t1 - duration;
      t1 = duration;
    }
    return { t0, t1 };
  }

  // Scale the view's span by factor, keeping the anchor time where it was on screen.
  function zoomAround(view, anchor, factor, duration, minSpan) {
    const span = view.t1 - view.t0;
    const ns = Math.min(duration, Math.max(minSpan, span * factor));
    const r = (anchor - view.t0) / span;
    const t0 = anchor - r * ns;
    return normaliseView(t0, t0 + ns, duration, minSpan);
  }

  function panBy(view, dt, duration) {
    return normaliseView(view.t0 + dt, view.t1 + dt, duration, view.t1 - view.t0);
  }

  function formatHash(view, thresh) {
    return `#t=${view.t0.toFixed(2)}-${view.t1.toFixed(2)}&th=${thresh.toFixed(3)}`;
  }

  function parseHash(hash) {
    const out = { view: null, thresh: null };
    for (const part of hash.replace(/^#/, "").split("&")) {
      const [k, v] = part.split("=");
      if (k === "t") {
        const m = /^(\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)$/.exec(v || "");
        if (m && Number(m[2]) > Number(m[1])) out.view = { t0: Number(m[1]), t1: Number(m[2]) };
      } else if (k === "th") {
        const th = Number(v);
        if (v && Number.isFinite(th) && th >= 0 && th <= 1) out.thresh = th;
      }
    }
    return out;
  }

  const api = {
    decodeScores, reduceMax, findPeaks, bestBelow, niceStep, fmtTime,
    normaliseView, zoomAround, panBy, formatHash, parseHash,
  };

  // ------------------------------------------------------------ the page

  function initPage() {
    const data = JSON.parse(document.getElementById("cue-data").textContent);
    const B = data.bucket_s;
    const D = data.duration;
    const MIN_SPAN = Math.min(D, Math.max(1, 20 * B));
    const series = data.series.map((s) => ({
      label: s.label, colour: s.colour, spacing: s.spacing_s,
      ys: decodeScores(s.scores), visible: true, peaks: [], best: 0, px: null,
    }));

    const st = {
      view: { t0: 0, t1: D },
      thresh: data.thresh,
      history: [],
      hover: null, // {x, y} in main-canvas css pixels
      select: null, // {x0, x1}
      mode: null, // "select" | "thresh"
      highlight: null, // {s, t}
      lastWheelRecord: -Infinity, // performance.now() starts at page load
    };
    const fromHash = parseHash(location.hash);
    if (fromHash.view) st.view = normaliseView(fromHash.view.t0, fromHash.view.t1, D, MIN_SPAN);
    if (fromHash.thresh !== null) st.thresh = fromHash.thresh;

    const $ = (id) => document.getElementById(id);
    const main = $("main");
    const over = $("overview");
    const tip = $("tooltip");
    const M = { l: 52, r: 14, t: 16, b: 26 }; // main chart margins
    const O = { l: 52, r: 14, t: 4, b: 18 }; // overview margins
    let mainBox = { w: 0, h: 0 };
    let overBox = { w: 0, h: 0 };

    // -------------------------------------------------------- geometry

    function fit(canvas, cssH) {
      const w = canvas.parentElement.clientWidth;
      const dpr = window.devicePixelRatio || 1;
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(cssH * dpr);
      canvas.style.width = `${w}px`;
      canvas.style.height = `${cssH}px`;
      canvas.getContext("2d").setTransform(dpr, 0, 0, dpr, 0, 0);
      return { w, h: cssH };
    }
    const pw = () => Math.max(1, mainBox.w - M.l - M.r);
    const ph = () => mainBox.h - M.t - M.b;
    const span = () => st.view.t1 - st.view.t0;
    const xOf = (t) => M.l + ((t - st.view.t0) / span()) * pw();
    const tOf = (x) => st.view.t0 + ((Math.min(Math.max(x, M.l), M.l + pw()) - M.l) / pw()) * span();
    const yOf = (s) => M.t + (1 - s) * ph();
    const opw = () => Math.max(1, overBox.w - O.l - O.r);
    const oxOf = (t) => O.l + (t / D) * opw();
    const otOf = (x) => ((Math.min(Math.max(x, O.l), O.l + opw()) - O.l) / opw()) * D;
    const local = (canvas, e) => {
      const r = canvas.getBoundingClientRect();
      return { x: e.clientX - r.left, y: e.clientY - r.top };
    };
    const inPlot = (p) => p.x >= M.l && p.x <= M.l + pw() && p.y >= M.t && p.y <= M.t + ph();
    const nearThresh = (p) => inPlot(p) && Math.abs(p.y - yOf(st.thresh)) <= 5;

    // -------------------------------------------------------- state changes

    const sameView = (a, b) => Math.abs(a.t0 - b.t0) < 1e-6 && Math.abs(a.t1 - b.t1) < 1e-6;
    function setView(v, record = true) {
      if (sameView(v, st.view)) return;
      if (record) {
        st.history.push(st.view);
        if (st.history.length > 200) st.history.shift();
      }
      st.view = v;
      redraw();
    }
    const back = () => st.history.length && ((st.view = st.history.pop()), redraw());
    const reset = () => setView({ t0: 0, t1: D });
    const zoomTo = (t, half) => setView(normaliseView(t - half, t + half, D, MIN_SPAN));

    function setThresh(th) {
      st.thresh = Math.min(1, Math.max(0, Math.round(th * 200) / 200));
      recomputePeaks();
      redraw();
    }
    function recomputePeaks() {
      for (const s of series) {
        s.peaks = findPeaks(s.ys, B, st.thresh, s.spacing);
        s.best = bestBelow(s.ys, B, st.thresh, s.peaks, s.spacing);
      }
      peaksDirty = true;
    }

    let frame = 0;
    let peaksDirty = true;
    function redraw() {
      if (!frame) frame = requestAnimationFrame(drawAll);
    }
    function drawAll() {
      frame = 0;
      drawMain();
      drawOverview();
      if (peaksDirty) renderPeaks();
      renderInfo();
      renderTooltip();
      const h = formatHash(st.view, st.thresh);
      if (location.hash !== h) {
        try {
          history.replaceState(null, "", h);
        } catch (e) {
          // some browsers refuse replaceState on file:// URLs; the hash is a nicety
        }
      }
    }

    // -------------------------------------------------------- drawing

    function drawMain() {
      const ctx = main.getContext("2d");
      const { w, h } = mainBox;
      const W = pw();
      const H = ph();
      ctx.clearRect(0, 0, w, h);
      ctx.fillStyle = "#fff";
      ctx.fillRect(0, 0, w, h);
      ctx.font = "12px sans-serif";
      ctx.lineWidth = 1;

      // grid and axes
      ctx.fillStyle = "#444";
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      for (let i = 0; i <= 5; i++) {
        const y = yOf(i / 5);
        ctx.strokeStyle = "#e4e4e4";
        line(ctx, M.l, y, M.l + W, y);
        ctx.fillText((i / 5).toFixed(1), M.l - 6, y);
      }
      const step = niceStep(span(), Math.max(2, W / 90));
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      for (let t = Math.ceil(st.view.t0 / step) * step; t <= st.view.t1 + 1e-9; t += step) {
        const x = xOf(t);
        ctx.strokeStyle = "#efefef";
        line(ctx, x, M.t, x, M.t + H);
        ctx.fillText(fmtTime(t, step), x, M.t + H + 6);
      }
      ctx.strokeStyle = "#999";
      ctx.strokeRect(M.l + 0.5, M.t + 0.5, W, H);

      // series, clipped to the plot
      ctx.save();
      ctx.beginPath();
      ctx.rect(M.l, M.t, W, H);
      ctx.clip();
      const cols = Math.round(W);
      for (const s of series) {
        s.px = s.visible ? reduceMax(s.ys, B, st.view.t0, st.view.t1, cols) : null;
        if (!s.px) continue;
        ctx.strokeStyle = s.colour;
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        let pen = false;
        for (let p = 0; p < cols; p++) {
          const v = s.px[p];
          if (Number.isNaN(v)) {
            pen = false;
            continue;
          }
          const x = M.l + p + 0.5;
          const y = yOf(v);
          if (pen) ctx.lineTo(x, y);
          else ctx.moveTo(x, y);
          pen = true;
        }
        ctx.stroke();
      }
      ctx.restore();

      // threshold line
      const ty = yOf(st.thresh);
      ctx.save();
      ctx.strokeStyle = "#c00";
      ctx.lineWidth = st.mode === "thresh" ? 2 : 1.2;
      ctx.setLineDash([6, 4]);
      line(ctx, M.l, ty, M.l + W, ty);
      ctx.restore();
      ctx.fillStyle = "#c00";
      ctx.textAlign = "right";
      ctx.textBaseline = "bottom";
      ctx.fillText(`thresh ${st.thresh.toFixed(3)}`, M.l + W - 4, ty - 3);

      drawPeakLabels(ctx);

      // drag-select band
      if (st.select) {
        const a = Math.min(st.select.x0, st.select.x1);
        const b = Math.max(st.select.x0, st.select.x1);
        ctx.fillStyle = "rgba(0, 114, 178, 0.12)";
        ctx.fillRect(a, M.t, b - a, H);
        ctx.strokeStyle = "rgba(0, 114, 178, 0.6)";
        ctx.strokeRect(a + 0.5, M.t + 0.5, b - a, H);
      }

      // crosshair
      if (st.hover && inPlot(st.hover) && !st.select) {
        ctx.strokeStyle = "rgba(0, 0, 0, 0.35)";
        line(ctx, st.hover.x + 0.5, M.t, st.hover.x + 0.5, M.t + H);
      }
    }

    function drawPeakLabels(ctx) {
      const step = span() < 120 ? 0.05 : 1;
      const placed = [];
      const items = [];
      series.forEach((s, si) => {
        if (!s.visible) return;
        for (const p of s.peaks) {
          if (p.t < st.view.t0 || p.t > st.view.t1) continue;
          items.push({ s, si, p, x: xOf(p.t), y: yOf(p.score) });
        }
      });
      items.sort((a, b) => a.x - b.x);
      ctx.font = "11px sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "bottom";
      for (const it of items) {
        ctx.fillStyle = it.s.colour;
        ctx.beginPath();
        ctx.arc(it.x, it.y, 3, 0, 2 * Math.PI);
        ctx.fill();
        const text = `${fmtTime(it.p.t, step)} ${it.p.score.toFixed(2)}`;
        const tw = ctx.measureText(text).width + 4;
        let ly = it.y - 5;
        const hit = (y) => placed.some((r) => Math.abs(r.x - it.x) < (r.w + tw) / 2 && Math.abs(r.y - y) < 12);
        while (hit(ly) && ly > M.t + 12) ly -= 12;
        placed.push({ x: it.x, y: ly, w: tw });
        ctx.lineWidth = 3;
        ctx.strokeStyle = "rgba(255, 255, 255, 0.85)";
        ctx.strokeText(text, it.x, ly);
        ctx.fillText(text, it.x, ly);
        const hl = st.highlight;
        if (hl && hl.s === it.si && Math.abs(hl.t - it.p.t) < 1e-6) {
          ctx.strokeStyle = "#000";
          ctx.lineWidth = 1.5;
          ctx.beginPath();
          ctx.arc(it.x, it.y, 7, 0, 2 * Math.PI);
          ctx.stroke();
        }
      }
    }

    function drawOverview() {
      const ctx = over.getContext("2d");
      const { w, h } = overBox;
      const W = opw();
      const H = h - O.t - O.b;
      ctx.clearRect(0, 0, w, h);
      ctx.fillStyle = "#fafafa";
      ctx.fillRect(0, 0, w, h);
      ctx.font = "11px sans-serif";
      ctx.fillStyle = "#666";
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      const step = niceStep(D, Math.max(2, W / 90));
      for (let t = 0; t <= D + 1e-9; t += step) ctx.fillText(fmtTime(t, step), oxOf(t), O.t + H + 3);
      const cols = Math.round(W);
      for (const s of series) {
        if (!s.visible) continue;
        if (!s.overview) s.overview = reduceMax(s.ys, B, 0, D, cols);
        if (s.overview.length !== cols) s.overview = reduceMax(s.ys, B, 0, D, cols);
        ctx.strokeStyle = s.colour;
        ctx.globalAlpha = 0.8;
        ctx.lineWidth = 1;
        ctx.beginPath();
        for (let p = 0; p < cols; p++) {
          const v = s.overview[p];
          if (Number.isNaN(v)) continue;
          const x = O.l + p + 0.5;
          const y = O.t + (1 - v) * H;
          if (p) ctx.lineTo(x, y);
          else ctx.moveTo(x, y);
        }
        ctx.stroke();
        ctx.globalAlpha = 1;
      }
      // threshold, faint
      ctx.save();
      ctx.strokeStyle = "rgba(204, 0, 0, 0.5)";
      ctx.setLineDash([4, 3]);
      line(ctx, O.l, O.t + (1 - st.thresh) * H, O.l + W, O.t + (1 - st.thresh) * H);
      ctx.restore();
      // the window: shade outside it, outline it, give it handles
      const a = oxOf(st.view.t0);
      const b = oxOf(st.view.t1);
      ctx.fillStyle = "rgba(0, 0, 0, 0.10)";
      ctx.fillRect(O.l, O.t, a - O.l, H);
      ctx.fillRect(b, O.t, O.l + W - b, H);
      ctx.strokeStyle = "#333";
      ctx.lineWidth = 1.5;
      ctx.strokeRect(a, O.t + 0.5, Math.max(1, b - a), H - 1);
      ctx.fillStyle = "#333";
      ctx.fillRect(a - 2, O.t + H / 2 - 8, 4, 16);
      ctx.fillRect(b - 2, O.t + H / 2 - 8, 4, 16);
    }

    function line(ctx, x0, y0, x1, y1) {
      ctx.beginPath();
      ctx.moveTo(x0, y0);
      ctx.lineTo(x1, y1);
      ctx.stroke();
    }

    // -------------------------------------------------------- side panels

    function el(tag, props = {}, ...kids) {
      const e = document.createElement(tag);
      Object.assign(e, props);
      for (const k of kids) e.append(k);
      return e;
    }
    const swatch = (colour) => el("span", { className: "swatch", style: `background:${colour}` });

    function renderPeaks() {
      peaksDirty = false;
      const box = $("peaks");
      box.replaceChildren();
      series.forEach((s, si) => {
        const head = el("div", { className: "peak-head" }, swatch(s.colour), el("span", { textContent: s.label }));
        const stats = el("div", {
          className: "peak-stats",
          textContent: `${s.peaks.length} at or above ${st.thresh.toFixed(3)}; best below ${s.best.toFixed(2)}`,
        });
        const list = el("div", { className: "peak-list" });
        for (const p of s.peaks) {
          const b = el("button", { type: "button", textContent: `${fmtTime(p.t, 1)}  ${p.score.toFixed(2)}` });
          b.addEventListener("click", () => {
            st.highlight = { s: si, t: p.t };
            if (!s.visible) setVisible(si, true);
            zoomTo(p.t, 20);
            redraw();
          });
          b.addEventListener("mouseenter", () => {
            st.highlight = { s: si, t: p.t };
            redraw();
          });
          list.append(b);
        }
        box.append(el("section", { className: s.visible ? "" : "hidden" }, head, stats, list));
      });
    }

    function renderInfo() {
      const step = span() < 120 ? 0.05 : 1;
      $("viewinfo").textContent =
        `${fmtTime(st.view.t0, step)} – ${fmtTime(st.view.t1, step)}  (${fmtTime(span(), step)} of ${fmtTime(D, 1)})`;
      $("back").disabled = !st.history.length;
    }

    function renderTooltip() {
      const p = st.hover;
      if (!p || !inPlot(p) || st.select || st.mode === "thresh") {
        tip.hidden = true;
        return;
      }
      const col = Math.min(Math.round(pw()) - 1, Math.max(0, Math.floor(p.x - M.l)));
      const rows = series
        .map((s) => ({ s, v: s.px ? s.px[col] : NaN }))
        .filter((r) => !Number.isNaN(r.v))
        .sort((a, b) => b.v - a.v);
      const step = span() < 120 ? 0.05 : 1;
      tip.replaceChildren(el("div", { className: "tip-time", textContent: fmtTime(tOf(p.x), step) }));
      for (const r of rows) {
        tip.append(el("div", { className: "tip-row" }, swatch(r.s.colour),
          el("span", { textContent: r.s.label }), el("b", { textContent: r.v.toFixed(2) })));
      }
      tip.hidden = false;
      const rect = main.getBoundingClientRect();
      const tw = tip.offsetWidth;
      let left = rect.left + window.scrollX + p.x + 14;
      if (p.x + 14 + tw > mainBox.w) left -= tw + 28;
      tip.style.left = `${left}px`;
      tip.style.top = `${rect.top + window.scrollY + p.y + 14}px`;
    }

    function setVisible(si, on) {
      series[si].visible = on;
      $("toggles").querySelectorAll("input")[si].checked = on;
      peaksDirty = true;
      redraw();
    }

    function buildToggles() {
      const box = $("toggles");
      series.forEach((s, si) => {
        const box1 = el("input", { type: "checkbox", checked: true });
        const label = el("label", { title: "alt-click to show only this one" }, box1, swatch(s.colour),
          el("span", { textContent: s.label }));
        box1.addEventListener("change", () => setVisible(si, box1.checked));
        label.addEventListener("click", (e) => {
          if (!e.altKey) return;
          e.preventDefault();
          series.forEach((_, j) => setVisible(j, j === si));
        });
        box.append(label);
      });
    }

    // -------------------------------------------------------- input

    main.addEventListener("pointerdown", (e) => {
      const p = local(main, e);
      if (!inPlot(p)) return;
      main.setPointerCapture(e.pointerId);
      if (nearThresh(p)) {
        st.mode = "thresh";
      } else {
        st.mode = "select";
        st.select = { x0: p.x, x1: p.x };
      }
      redraw();
    });
    main.addEventListener("pointermove", (e) => {
      const p = local(main, e);
      st.hover = p;
      if (st.mode === "thresh") {
        setThresh(1 - (p.y - M.t) / ph());
      } else if (st.mode === "select") {
        st.select.x1 = Math.min(Math.max(p.x, M.l), M.l + pw());
      }
      main.style.cursor = st.mode === "thresh" || (!st.mode && nearThresh(p)) ? "ns-resize" : "crosshair";
      redraw();
    });
    main.addEventListener("pointerup", () => {
      if (st.mode === "select" && Math.abs(st.select.x1 - st.select.x0) > 4) {
        const a = tOf(st.select.x0);
        const b = tOf(st.select.x1);
        st.select = null;
        setView(normaliseView(a, b, D, MIN_SPAN));
      }
      st.select = null;
      st.mode = null;
      redraw();
    });
    main.addEventListener("pointerleave", () => {
      if (!st.mode) st.hover = null;
      redraw();
    });
    main.addEventListener("dblclick", reset);
    main.addEventListener("wheel", (e) => {
      e.preventDefault();
      const p = local(main, e);
      const unit = e.deltaMode === 1 ? 32 : e.deltaMode === 2 ? mainBox.h : 1;
      const dx = e.deltaX * unit;
      const dy = e.deltaY * unit;
      const now = performance.now();
      const record = now - st.lastWheelRecord > 600; // one history entry per burst of wheel
      st.lastWheelRecord = now;
      if (e.shiftKey || Math.abs(dx) > Math.abs(dy)) {
        setView(panBy(st.view, ((e.shiftKey ? dy || dx : dx) / pw()) * span(), D), record);
      } else {
        setView(zoomAround(st.view, tOf(p.x), Math.exp(dy * 0.0015), D, MIN_SPAN), record);
      }
    }, { passive: false });

    let overDrag = null; // {mode, offset, start}
    over.addEventListener("pointerdown", (e) => {
      const { x } = local(over, e);
      const a = oxOf(st.view.t0);
      const b = oxOf(st.view.t1);
      const start = st.view;
      over.setPointerCapture(e.pointerId);
      if (Math.abs(x - a) <= 6) overDrag = { mode: "left", start };
      else if (Math.abs(x - b) <= 6) overDrag = { mode: "right", start };
      else if (x > a && x < b) overDrag = { mode: "pan", offset: otOf(x) - st.view.t0, start };
      else {
        const half = span() / 2;
        st.view = normaliseView(otOf(x) - half, otOf(x) + half, D, span());
        overDrag = { mode: "pan", offset: half, start };
        redraw();
      }
    });
    over.addEventListener("pointermove", (e) => {
      const { x } = local(over, e);
      const t = otOf(x);
      if (!overDrag) {
        const a = oxOf(st.view.t0);
        const b = oxOf(st.view.t1);
        over.style.cursor = Math.abs(x - a) <= 6 || Math.abs(x - b) <= 6 ? "ew-resize"
          : x > a && x < b ? "grab" : "pointer";
        return;
      }
      if (overDrag.mode === "left") st.view = normaliseView(Math.min(t, st.view.t1 - MIN_SPAN), st.view.t1, D, MIN_SPAN);
      else if (overDrag.mode === "right") st.view = normaliseView(st.view.t0, Math.max(t, st.view.t0 + MIN_SPAN), D, MIN_SPAN);
      else st.view = normaliseView(t - overDrag.offset, t - overDrag.offset + span(), D, span());
      redraw();
    });
    over.addEventListener("pointerup", () => {
      if (overDrag && !sameView(overDrag.start, st.view)) st.history.push(overDrag.start);
      overDrag = null;
      redraw();
    });

    document.addEventListener("keydown", (e) => {
      if (e.ctrlKey || e.metaKey) return;
      const k = e.key;
      const c = (st.view.t0 + st.view.t1) / 2;
      if (k === "ArrowLeft" || k === "ArrowRight") {
        e.preventDefault();
        const dir = k === "ArrowLeft" ? -1 : 1;
        setView(panBy(st.view, dir * span() * (e.shiftKey ? 1 : 0.2), D));
      } else if (k === "+" || k === "=") setView(zoomAround(st.view, c, 0.5, D, MIN_SPAN));
      else if (k === "-" || k === "_") setView(zoomAround(st.view, c, 2, D, MIN_SPAN));
      else if (k === "0") reset();
      else if (k === "Backspace" || k === "b") {
        e.preventDefault();
        back();
      } else if (k === "t") setThresh(data.thresh);
      else if (k === "Escape") {
        st.select = null;
        st.mode = null;
        st.highlight = null;
        redraw();
      }
    });

    $("back").addEventListener("click", back);
    $("reset").addEventListener("click", reset);
    $("thresh-reset").addEventListener("click", () => setThresh(data.thresh));
    $("all").addEventListener("click", () => series.forEach((_, i) => setVisible(i, true)));
    $("none").addEventListener("click", () => series.forEach((_, i) => setVisible(i, false)));

    function layout() {
      mainBox = fit(main, Math.max(320, Math.min(560, window.innerHeight - 330)));
      overBox = fit(over, 84);
      for (const s of series) s.overview = null;
      redraw();
    }
    window.addEventListener("resize", layout);

    buildToggles();
    recomputePeaks();
    layout();
  }

  if (typeof document !== "undefined" && document.getElementById("cue-data")) {
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", initPage);
    else initPage();
  }
  return api;
})();

if (typeof module !== "undefined" && module.exports) module.exports = CuePlot;
