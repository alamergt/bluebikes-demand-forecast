/* Interactive versions of the page's charts (D37). Data: data/charts.json (made by src/chart_data.py).
   Each chart replaces its static image only after it has been drawn; if anything fails, the image stays. */
(function () {
  "use strict";
  var NS = "http://www.w3.org/2000/svg";
  var COL = {
    "LightGBM": "#075CB5", "Neural network": "#5E9FE6", "Poisson regression": "#8FBAEC",
    "Baseline: station × hour × weekday average": "#4A4A4A", "Baseline: last-4-weeks average": "#8C8C8C",
    "Baseline: same hour last week": "#C4C4C4"
  };
  var ORDER = ["LightGBM", "Neural network", "Poisson regression", "Baseline: station × hour × weekday average",
               "Baseline: last-4-weeks average", "Baseline: same hour last week"];
  var NAVY = "#102238", MUTED = "#526173", GRID = "#E3E8EE", AMBER = "#C77700";
  var isBase = function (m) { return m.indexOf("Baseline") === 0; };

  // ---------- helpers ----------
  var tip = document.createElement("div");
  tip.className = "chart-tip"; tip.setAttribute("role", "status"); tip.hidden = true;
  document.body.appendChild(tip);
  function showTip(evt, html) {
    tip.innerHTML = html; tip.hidden = false;
    var x = evt.clientX + 14, y = evt.clientY + 14, w = tip.offsetWidth, h = tip.offsetHeight;
    if (x + w > window.innerWidth - 8) x = evt.clientX - w - 14;
    if (y + h > window.innerHeight - 8) y = evt.clientY - h - 14;
    tip.style.left = x + "px"; tip.style.top = y + "px";
  }
  function hideTip() { tip.hidden = true; }
  function svg(w, h, label) {
    var s = document.createElementNS(NS, "svg");
    s.setAttribute("viewBox", "0 0 " + w + " " + h); s.setAttribute("class", "ichart");
    s.setAttribute("role", "img"); s.setAttribute("aria-label", label);
    return s;
  }
  function add(parent, tag, attrs, text) {
    var e = document.createElementNS(NS, tag);
    for (var k in attrs) e.setAttribute(k, attrs[k]);
    if (text !== undefined) e.textContent = text;
    parent.appendChild(e); return e;
  }
  function scale(d0, d1, r0, r1) { return function (v) { return r0 + (v - d0) / (d1 - d0) * (r1 - r0); }; }
  function ticks(lo, hi, n) {
    var step = Math.pow(10, Math.floor(Math.log10((hi - lo) / n))), err = (hi - lo) / n / step;
    step *= err >= 5 ? 10 : err >= 2 ? 5 : err >= 1.5 ? 2 : 1;
    var out = [];
    for (var v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10));
    return out;
  }
  function legend(items, dashed) {
    var d = document.createElement("div"); d.className = "ichart-legend";
    d.innerHTML = items.map(function (m) {
      var dash = dashed && dashed(m);
      return '<span><i style="' + (dash ? "border-top:2px dashed " + COL[m] + ";background:none;height:0" : "background:" + COL[m]) + '"></i>' + m + "</span>";
    }).join("");
    return d;
  }
  function fmt(v, k) { return v === null || v === undefined ? "–" : (+v).toFixed(k === undefined ? 3 : k); }
  function pct(v) { return (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(v).toFixed(1) + "%"; }
  // vertical crosshair for line charts: xs = x positions, html(i) = tooltip text
  function crosshair(s, xs, top, bottom, html) {
    var line = add(s, "line", { y1: top, y2: bottom, stroke: NAVY, "stroke-width": 1, "stroke-dasharray": "3 3", visibility: "hidden" });
    var hit = add(s, "rect", { x: xs[0] - 10, y: top, width: xs[xs.length - 1] - xs[0] + 20, height: bottom - top, fill: "transparent" });
    function move(evt) {
      var pt = s.createSVGPoint(); pt.x = evt.clientX; pt.y = evt.clientY;
      var p = pt.matrixTransform(s.getScreenCTM().inverse()), best = 0;
      for (var i = 1; i < xs.length; i++) if (Math.abs(xs[i] - p.x) < Math.abs(xs[best] - p.x)) best = i;
      line.setAttribute("x1", xs[best]); line.setAttribute("x2", xs[best]); line.setAttribute("visibility", "visible");
      showTip(evt, html(best));
    }
    hit.addEventListener("pointermove", move); hit.addEventListener("pointerdown", move);
    hit.addEventListener("pointerleave", function () { line.setAttribute("visibility", "hidden"); hideTip(); });
  }
  function yAxis(s, ys, vals, x0, x1, f) {
    vals.forEach(function (v) {
      add(s, "line", { x1: x0, x2: x1, y1: ys(v), y2: ys(v), stroke: GRID });
      add(s, "text", { x: x0 - 6, y: ys(v) + 4, "text-anchor": "end", class: "tick" }, f ? f(v) : v);
    });
  }
  function path(pts) { return pts.filter(Boolean).map(function (p, i) { return (i ? "L" : "M") + p[0].toFixed(1) + "," + p[1].toFixed(1); }).join(""); }

  // ---------- charts ----------
  var draw = {};

  draw.ci = function (data) {
    var vsOrder = ["Baseline: station × hour × weekday average", "Baseline: last-4-weeks average", "Baseline: same hour last week"];
    var vsLab = ["vs station × hour × weekday average", "vs last-4-weeks average*", "vs same hour last week"];
    var models = ["Poisson regression", "Neural network", "LightGBM"];
    var W = 760, H = 330, L = 270, R = 20, T = 14, B = 44;
    var s = svg(W, H, "Change in MAE versus each baseline with 95% confidence intervals");
    var x = scale(-30, 2, L, W - R);
    ticks(-30, 0, 6).forEach(function (v) {
      add(s, "line", { x1: x(v), x2: x(v), y1: T, y2: H - B, stroke: v === 0 ? NAVY : GRID, "stroke-width": v === 0 ? 1.5 : 1 });
      add(s, "text", { x: x(v), y: H - B + 16, "text-anchor": "middle", class: "tick" }, v === 0 ? "0" : "−" + Math.abs(v) + "%");
    });
    add(s, "text", { x: (L + W - R) / 2, y: H - 6, "text-anchor": "middle", class: "axis" }, "Change in MAE vs the baseline, with 95% CI (left = better)");
    var band = (H - T - B) / 3;
    vsOrder.forEach(function (vs, j) {
      var yc = T + band * (j + 0.5);
      var t = add(s, "text", { x: L - 12, y: yc + (j ? 4 : -4), "text-anchor": "end", class: "lab" });
      add(t, "tspan", { x: L - 12 }, vsLab[j]);
      if (!j) add(t, "tspan", { x: L - 12, dy: 16, class: "tick" }, "(strongest baseline)");
      models.forEach(function (m, i) {
        var d = data.filter(function (r) { return r.model === m && r.vs === vs; })[0]; if (!d) return;
        var y = yc + (i - 1) * band * 0.25;
        add(s, "line", { x1: x(d.lo), x2: x(d.hi), y1: y, y2: y, stroke: COL[m], "stroke-width": 4, "stroke-linecap": "round" });
        add(s, "circle", { cx: x(d.pct), cy: y, r: 6, fill: COL[m], stroke: "#fff", "stroke-width": 1.5 });
        add(s, "text", { x: x(d.lo) - 8, y: y + 4, "text-anchor": "end", class: m === "LightGBM" ? "val strong" : "val" }, pct(d.pct));
        var hit = add(s, "rect", { x: x(d.lo) - 6, y: y - 9, width: Math.max(12, x(d.hi) - x(d.lo) + 12), height: 18, fill: "transparent", tabindex: 0 });
        var html = "<b>" + m + "</b> " + vsLab[j] + "<br>MAE change " + pct(d.pct) +
          " (95% CI " + pct(d.lo) + " to " + pct(d.hi) + ")<br>MAE " + fmt(d.base_mae + d.diff) + " vs " + fmt(d.base_mae);
        hit.addEventListener("pointermove", function (e) { showTip(e, html); });
        hit.addEventListener("pointerleave", hideTip);
      });
    });
    return [s, legend(models.slice().reverse())];
  };

  draw.groups = function (data) {
    var groups = ["busy_stations", "peak", "medium_stations", "new_stations", "quiet_stations"];
    var gl = { busy_stations: "Busy stations (top 10%)", peak: "Weekday peak hours", medium_stations: "Medium stations",
               new_stations: "New stations", quiet_stations: "Quiet stations (bottom 50%)" };
    var models = ORDER.filter(function (m) { return data.some(function (r) { return r.model === m; }); });
    var W = 760, H = 470, L = 190, R = 50, T = 10, B = 40;
    var s = svg(W, H, "Mean absolute error by group for three baselines and three models");
    var max = Math.max.apply(null, data.filter(function (r) { return groups.indexOf(r.group) >= 0; }).map(function (r) { return r.mae; }));
    var x = scale(0, Math.ceil(max * 2) / 2, L, W - R);
    ticks(0, Math.ceil(max * 2) / 2, 5).forEach(function (v) {
      add(s, "line", { x1: x(v), x2: x(v), y1: T, y2: H - B, stroke: GRID });
      add(s, "text", { x: x(v), y: H - B + 16, "text-anchor": "middle", class: "tick" }, v.toFixed(1));
    });
    add(s, "text", { x: (L + W - R) / 2, y: H - 6, "text-anchor": "middle", class: "axis" }, "Mean absolute error (pickups per station-hour); lower is better");
    var band = (H - T - B) / groups.length, bh = band * 0.8 / models.length;
    groups.forEach(function (g, j) {
      var y0 = T + band * j + band * 0.1;
      add(s, "text", { x: L - 10, y: y0 + band * 0.4 + 4, "text-anchor": "end", class: "lab" }, gl[g]);
      var hm = data.filter(function (r) { return r.group === g && r.model === "Baseline: station × hour × weekday average"; })[0];
      models.forEach(function (m, i) {
        var d = data.filter(function (r) { return r.group === g && r.model === m; })[0]; if (!d) return;
        var y = y0 + i * bh;
        var rect = add(s, "rect", { x: L, y: y + 1, width: Math.max(0, x(d.mae) - L), height: bh - 2, fill: COL[m], tabindex: 0 });
        if (m === "LightGBM") add(s, "text", { x: x(d.mae) + 5, y: y + bh / 2 + 4, class: "val strong" }, d.mae.toFixed(2));
        var html = "<b>" + m + "</b><br>" + gl[g] + ": MAE " + fmt(d.mae) +
          (hm && m !== hm.model ? " (" + pct(100 * (d.mae / hm.mae - 1)) + " vs average baseline)" : "") +
          "<br>" + d.rows.toLocaleString("en-US") + " station-hours, " + fmt(d.mean, 2) + " pickups/hour on average";
        rect.addEventListener("pointermove", function (e) { showTip(e, html); });
        rect.addEventListener("pointerleave", hideTip);
      });
    });
    add(s, "line", { x1: L, x2: L, y1: T, y2: H - B, stroke: NAVY });
    return [s, legend(models)];
  };

  draw.week = function (data) {
    var p = data.points, W = 760, H = 300, L = 46, R = 12, T = 12, B = 36;
    var s = svg(W, H, "Hourly actual and predicted pickups at " + data.station + " for one week");
    var max = Math.max.apply(null, p.map(function (d) { return Math.max(d.y, d.m, d.b); }));
    var x = scale(0, p.length - 1, L, W - R), y = scale(0, Math.ceil(max / 10) * 10, H - B, T);
    yAxis(s, y, ticks(0, Math.ceil(max / 10) * 10, 5), L, W - R);
    add(s, "text", { x: 10, y: (T + H - B) / 2, transform: "rotate(-90 10 " + (T + H - B) / 2 + ")", "text-anchor": "middle", class: "axis" }, "Pickups per hour");
    p.forEach(function (d, i) {
      if (d.t.slice(11) === "00:00") add(s, "text", { x: x(i), y: H - B + 16, "text-anchor": "start", class: "tick" },
        new Date(d.t.slice(0, 10) + "T12:00:00").toLocaleDateString("en-US", { weekday: "short", month: "short", day: "numeric" }));
    });
    add(s, "path", { d: path(p.map(function (d, i) { return [x(i), y(d.b)]; })), fill: "none", stroke: "#8C8C8C", "stroke-width": 1.6, "stroke-dasharray": "5 4" });
    add(s, "path", { d: path(p.map(function (d, i) { return [x(i), y(d.y)]; })), fill: "none", stroke: NAVY, "stroke-width": 1.3 });
    add(s, "path", { d: path(p.map(function (d, i) { return [x(i), y(d.m)]; })), fill: "none", stroke: COL.LightGBM, "stroke-width": 2.4 });
    crosshair(s, p.map(function (d, i) { return x(i); }), T, H - B, function (i) {
      var d = p[i]; return "<b>" + d.t + "</b><br>Actual: " + d.y + "<br>LightGBM: " + fmt(d.m, 1) + "<br>Average baseline: " + fmt(d.b, 1);
    });
    var lg = document.createElement("div"); lg.className = "ichart-legend";
    lg.innerHTML = '<span><i style="background:' + NAVY + '"></i>Actual pickups</span><span><i style="background:' + COL.LightGBM +
      '"></i>LightGBM (predicted the night before)</span><span><i style="border-top:2px dashed #8C8C8C;background:none;height:0"></i>Baseline: station × hour × weekday average</span>';
    return [s, lg];
  };

  draw.rolling = function (data) {
    var months = Array.from(new Set(data.map(function (r) { return r.month; }))).sort();
    var models = ORDER.filter(function (m) { return data.some(function (r) { return r.model === m; }); });
    var W = 760, H = 320, L = 46, R = 14, T = 12, B = 36;
    var s = svg(W, H, "Monthly MAE from November 2025 to June 2026 for baselines and models");
    var x = scale(0, months.length - 1, L + 20, W - R - 20), y = scale(0, 1.0, H - B, T);
    yAxis(s, y, [0, 0.2, 0.4, 0.6, 0.8, 1.0], L, W - R, function (v) { return v.toFixed(1); });
    add(s, "text", { x: 12, y: (T + H - B) / 2, transform: "rotate(-90 12 " + (T + H - B) / 2 + ")", "text-anchor": "middle", class: "axis" }, "Monthly MAE");
    months.forEach(function (m, i) {
      add(s, "text", { x: x(i), y: H - B + 16, "text-anchor": "middle", class: "tick" },
        new Date(m + "-15T12:00:00").toLocaleDateString("en-US", { month: "short", year: "numeric" }));
    });
    models.slice().reverse().forEach(function (m) {
      var pts = months.map(function (mo, i) { var d = data.filter(function (r) { return r.model === m && r.month === mo; })[0]; return d ? [x(i), y(d.mae)] : null; });
      add(s, "path", { d: path(pts), fill: "none", stroke: COL[m], "stroke-width": m === "LightGBM" ? 3 : 2, "stroke-dasharray": isBase(m) ? "6 4" : "none" });
      pts.forEach(function (p) { if (p) add(s, "circle", { cx: p[0], cy: p[1], r: 3.5, fill: COL[m] }); });
    });
    crosshair(s, months.map(function (m, i) { return x(i); }), T, H - B, function (i) {
      var rows = data.filter(function (r) { return r.month === months[i]; }).sort(function (a, b) { return a.mae - b.mae; });
      return "<b>" + months[i] + "</b> (average " + fmt(rows[0].mean, 2) + " pickups per station-hour)<br>" +
        rows.map(function (r) { return '<i class="dot" style="background:' + COL[r.model] + '"></i>' + r.model + ": " + fmt(r.mae); }).join("<br>");
    });
    return [s, legend(models, isBase)];
  };

  draw.daily = function (data) {
    var W = 760, H = 320, L = 46, R = 14, T = 26, B = 36;
    var s = svg(W, H, "Daily MAE over the test period for LightGBM and the average baseline");
    var x = scale(0, data.length - 1, L, W - R), y = scale(0, 1.2, H - B, T);
    yAxis(s, y, [0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2], L, W - R, function (v) { return v.toFixed(1); });
    add(s, "text", { x: 12, y: (T + H - B) / 2, transform: "rotate(-90 12 " + (T + H - B) / 2 + ")", "text-anchor": "middle", class: "axis" }, "Daily MAE");
    data.forEach(function (d, i) {
      if (d.date.slice(8) === "01") add(s, "text", { x: x(i), y: H - B + 16, "text-anchor": "middle", class: "tick" },
        new Date(d.date + "T12:00:00").toLocaleDateString("en-US", { month: "short", year: "numeric" }));
    });
    var ev = { "2026-07-04": "July 4", "2026-09-01": "Move-in", "2026-09-27": "Storm", "2026-10-17": "Head of the Charles" };
    data.forEach(function (d, i) {
      if (ev[d.date]) {
        add(s, "line", { x1: x(i), x2: x(i), y1: T, y2: H - B, stroke: "#9AA5B1", "stroke-dasharray": "2 3" });
        add(s, "text", { x: x(i), y: T - 8, "text-anchor": "middle", class: "tick" }, ev[d.date]);
      }
    });
    add(s, "path", { d: path(data.map(function (d, i) { return [x(i), y(d.base)]; })), fill: "none", stroke: COL["Baseline: station × hour × weekday average"], "stroke-width": 2 });
    add(s, "path", { d: path(data.map(function (d, i) { return [x(i), y(d.model)]; })), fill: "none", stroke: COL.LightGBM, "stroke-width": 2.4 });
    crosshair(s, data.map(function (d, i) { return x(i); }), T, H - B, function (i) {
      var d = data[i];
      return "<b>" + new Date(d.date + "T12:00:00").toLocaleDateString("en-US", { weekday: "short", month: "short", day: "numeric" }) + "</b>" +
        (ev[d.date] ? " · " + ev[d.date] : "") + "<br>" + d.pickups.toLocaleString("en-US") + " trips" +
        "<br>LightGBM MAE " + fmt(d.model) + " · baseline " + fmt(d.base) +
        "<br>Rain: forecast " + fmt(d.fc_rain, 1) + " mm, actual " + fmt(d.obs_rain, 1) + " mm";
    });
    var lg = document.createElement("div"); lg.className = "ichart-legend";
    lg.innerHTML = '<span><i style="background:' + COL.LightGBM + '"></i>LightGBM (mean of 3 seeds)</span><span><i style="background:' +
      COL["Baseline: station × hour × weekday average"] + '"></i>Baseline: station × hour × weekday average</span>';
    return [s, lg];
  };

  draw.learning = function (data) {
    var p = data.points, W = 640, H = 290, L = 56, R = 20, T = 14, B = 40;
    var s = svg(W, H, "LightGBM validation MAE against training rows");
    var lo = 0.69, hi = 0.735;
    var x = scale(0, 4, L, W - R), y = scale(lo, hi, H - B, T);
    yAxis(s, y, [0.69, 0.70, 0.71, 0.72, 0.73], L, W - R, function (v) { return v.toFixed(2); });
    [0, 1, 2, 3, 4].forEach(function (v) { add(s, "text", { x: x(v), y: H - B + 16, "text-anchor": "middle", class: "tick" }, v + "M"); });
    add(s, "text", { x: (L + W - R) / 2, y: H - 6, "text-anchor": "middle", class: "axis" }, "Training rows (y-axis zoomed: starts at 0.69)");
    add(s, "line", { x1: L, x2: W - R, y1: y(data.baseline), y2: y(data.baseline), stroke: "#4A4A4A", "stroke-width": 1.6, "stroke-dasharray": "6 4" });
    add(s, "text", { x: W - R, y: y(data.baseline) - 6, "text-anchor": "end", class: "tick" }, "Average baseline " + fmt(data.baseline));
    add(s, "path", { d: path(p.map(function (d) { return [x(d.rows / 1e6), y(d.mae)]; })), fill: "none", stroke: COL.LightGBM, "stroke-width": 2.5 });
    p.forEach(function (d, i) {
      var c = add(s, "circle", { cx: x(d.rows / 1e6), cy: y(d.mae), r: 6, fill: COL.LightGBM, stroke: "#fff", "stroke-width": 1.5, tabindex: 0 });
      add(s, "text", { x: x(d.rows / 1e6), y: y(d.mae) - 11, "text-anchor": "middle", class: "val" }, fmt(d.mae, 4));
      var html = "<b>" + (d.rows / 1e6) + "M training rows</b><br>Validation MAE " + fmt(d.mae, 4) +
        (i ? "<br>" + pct(100 * (d.mae / p[i - 1].mae - 1)) + " vs " + (p[i - 1].rows / 1e6) + "M" : "");
      c.addEventListener("pointermove", function (e) { showTip(e, html); });
      c.addEventListener("pointerleave", hideTip);
    });
    return [s];
  };

  draw.heatmap = function (data) {
    var days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];
    var W = 760, H = 250, L = 42, R = 10, T = 8, B = 28;
    var s = svg(W, H, "Average network pickups by hour and weekday");
    var max = Math.max.apply(null, data.values.map(function (r) { return Math.max.apply(null, r); }));
    var cw = (W - L - R) / 24, ch = (H - T - B) / 7;
    var col = function (v) { var t = v / max; return "rgb(" + Math.round(244 - t * 237) + "," + Math.round(247 - t * 155) + "," + Math.round(250 - t * 69) + ")"; };
    data.values.forEach(function (row, j) {
      add(s, "text", { x: L - 6, y: T + ch * (j + 0.5) + 4, "text-anchor": "end", class: "tick" }, days[data.dow[j]]);
      row.forEach(function (v, h) {
        var r = add(s, "rect", { x: L + h * cw, y: T + j * ch, width: cw - 1, height: ch - 1, fill: col(v) });
        var html = "<b>" + days[data.dow[j]] + " " + h + ":00–" + (h + 1) + ":00</b><br>" + Math.round(v).toLocaleString("en-US") + " pickups per hour, whole network";
        r.addEventListener("pointermove", function (e) { showTip(e, html); });
        r.addEventListener("pointerleave", hideTip);
      });
    });
    for (var h = 0; h < 24; h += 3) add(s, "text", { x: L + (h + 0.5) * cw, y: H - 8, "text-anchor": "middle", class: "tick" }, h + ":00");
    var lg = document.createElement("div"); lg.className = "ichart-legend";
    lg.innerHTML = "Lighter = fewer pickups, darker = more (up to " + Math.round(max).toLocaleString("en-US") + " per hour). Hover a cell for its value.";
    return [s, lg];
  };

  // ---------- mount ----------
  var holders = document.querySelectorAll("[data-chart]");
  if (!holders.length || !window.fetch) return;
  fetch("data/charts.json").then(function (r) { if (!r.ok) throw new Error(r.status); return r.json(); }).then(function (all) {
    var key = { ci: "ci", groups: "groups", week: "week", rolling: "rolling", daily: "daily", learning: "learning", heatmap: "heatmap" };
    Array.prototype.forEach.call(holders, function (h) {
      var name = h.getAttribute("data-chart");
      try {
        var parts = draw[name](all[key[name]]);
        var box = document.createElement("div"); box.className = "ichart-box";
        parts.forEach(function (p) { box.appendChild(p); });
        var img = h.querySelector("img");
        h.insertBefore(box, img);
        if (img) img.hidden = true;
      } catch (e) { if (window.console) console.warn("chart " + name + " kept as image:", e); }
    });
  }).catch(function (e) { if (window.console) console.warn("charts kept as images:", e); });
})();
