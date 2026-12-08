/* Historical test-period forecast explorer.
   Reads saved predictions from data/explorer/ (made by src/explorer_data.py). No live forecasting. */
(function () {
  "use strict";
  var BASE = "data/explorer/";
  var BLUE = "#075CB5", NAVY = "#102238", GRAY = "#8C8C8C", AMBER = "#C77700", MID = "#C9D1DA";
  var SEQ = ["#DCE8F6", "#B3CEEE", "#80AEE3", "#4F8FD6", "#2470C4", "#075CB5", "#0A3F7E"];
  var root = document.getElementById("explorer");
  if (!root) return;
  var el = function (id) { return document.getElementById(id); };
  var dateSel = el("ex-date"), hourIn = el("ex-hour"), hourLab = el("ex-hour-label"), modeSel = el("ex-mode");
  var summary = el("ex-summary"), legend = el("ex-legend"), panel = el("ex-panel"), status = el("ex-status");

  var stations = {}, days = [], cache = {}, day = null, selected = null, map = null, layer = null, markers = {};
  var DOW = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];

  function fail(msg) { status.textContent = msg; status.hidden = false; }
  function getJSON(url) {
    return fetch(url).then(function (r) { if (!r.ok) throw new Error(url + ": " + r.status); return r.json(); });
  }
  function fmtHour(h) { return (h < 10 ? "0" : "") + h + ":00–" + (h + 1 < 10 ? "0" : "") + (h + 1) + ":00"; }
  function label(d) { var t = new Date(d + "T12:00:00"); return DOW[t.getDay()] + " " + d; }

  // value accessors for the loaded day: k = row of station in the day file, h = hour
  function val(k, h, key) { var v = day[key][k * 24 + h]; return v < 0 ? null : (key === "y" ? v : v / 10); }
  function value(k, h, mode) {
    var y = val(k, h, "y"), m = val(k, h, "m"), b = val(k, h, "b");
    if (y === null) return null;
    return { actual: y, model: m, base: b, model_err: m - y, base_err: b - y }[mode];
  }
  function seqColor(v) { var i = Math.min(SEQ.length - 1, Math.floor(v / 2.5)); return SEQ[i]; }
  function divColor(e) {
    var a = Math.abs(e);
    if (a < 0.5) return MID;
    var t = Math.min(1, a / 6);
    return e > 0 ? mix("#9DBFE8", BLUE, t) : mix("#F0C98A", AMBER, t);
  }
  function mix(c1, c2, t) {
    var p = function (c, i) { return parseInt(c.substr(i, 2), 16); };
    var out = "#";
    for (var i = 1; i < 7; i += 2) { var v = Math.round(p(c1, i) + (p(c2, i) - p(c1, i)) * t); out += (v < 16 ? "0" : "") + v.toString(16); }
    return out;
  }
  function isErr(mode) { return mode === "model_err" || mode === "base_err"; }

  function drawLegend(mode) {
    if (isErr(mode)) {
      legend.innerHTML = '<span class="sw" style="background:' + AMBER + '"></span>under-predicted (too few bikes expected) ' +
        '<span class="sw" style="background:' + MID + '"></span>within ±0.5 ' +
        '<span class="sw" style="background:' + BLUE + '"></span>over-predicted · larger dot = bigger miss';
    } else {
      var s = "";
      for (var i = 0; i < SEQ.length; i++) {
        var lo = i * 2.5, hi = (i + 1) * 2.5;
        s += '<span class="sw" style="background:' + SEQ[i] + '"></span>' + (i === SEQ.length - 1 ? lo + "+" : lo + "–" + hi) + " ";
      }
      legend.innerHTML = "Pickups per hour: " + s + "· larger dot = more";
    }
  }

  function render() {
    if (!day) return;
    var h = +hourIn.value, mode = modeSel.value;
    hourLab.textContent = fmtHour(h);
    drawLegend(mode);
    var sy = 0, sm = 0, sb = 0, em = 0, eb = 0, n = 0;
    day.s.forEach(function (id, k) {
      var y = val(k, h, "y");
      var mk = markers[id];
      if (y === null) { if (mk) mk.setStyle({ opacity: 0, fillOpacity: 0 }); return; }
      var m = val(k, h, "m"), b = val(k, h, "b");
      sy += y; sm += m; sb += b; em += Math.abs(m - y); eb += Math.abs(b - y); n++;
      var v = value(k, h, mode);
      var color = isErr(mode) ? divColor(v) : seqColor(v);
      var radius = isErr(mode) ? 3 + Math.min(10, Math.abs(v) * 1.2) : 3 + Math.min(10, Math.sqrt(v) * 1.8);
      if (!mk) return;
      mk.setStyle({ color: id === selected ? NAVY : "#ffffff", weight: id === selected ? 2.5 : 0.6,
                    fillColor: color, fillOpacity: 0.92, opacity: 1 });
      mk.setRadius(radius);
      mk.setTooltipContent("<b>" + stations[id].name + "</b><br>" + fmtHour(h) + "<br>Actual: " + y +
        "<br>LightGBM: " + m.toFixed(1) + "<br>Baseline: " + b.toFixed(1));
    });
    summary.innerHTML = "<b>" + label(dateSel.value) + ", " + fmtHour(h) + "</b>, " + n + " active stations. " +
      "Network total: actual <b>" + sy + "</b>, LightGBM <b>" + sm.toFixed(0) + "</b>, baseline <b>" + sb.toFixed(0) + "</b>. " +
      "Average error per station: LightGBM <b>" + (n ? (em / n).toFixed(2) : "–") + "</b>, baseline <b>" + (n ? (eb / n).toFixed(2) : "–") + "</b>.";
    drawPanel();
  }

  function drawPanel() {
    if (selected === null || !day) { panel.innerHTML = '<p class="meta">Click a station on the map to see its 24 hours.</p>'; return; }
    var k = day.s.indexOf(selected);
    var name = stations[selected].name;
    if (k < 0) { panel.innerHTML = "<p><b>" + name + "</b> was not active on this day.</p>"; return; }
    var Y = [], M = [], B = [];
    for (var h = 0; h < 24; h++) { Y.push(val(k, h, "y")); M.push(val(k, h, "m")); B.push(val(k, h, "b")); }
    var max = 1;
    [Y, M, B].forEach(function (a) { a.forEach(function (v) { if (v !== null && v > max) max = v; }); });
    max = Math.ceil(max * 1.1);
    var W = 560, H = 220, L = 34, R = 10, T = 12, Bm = 28, w = W - L - R, hh = H - T - Bm;
    var x = function (i) { return L + (i + 0.5) * w / 24; }, y = function (v) { return T + hh - v / max * hh; };
    var line = function (a) {
      var d = "", pen = false;
      a.forEach(function (v, i) { if (v === null) { pen = false; return; } d += (pen ? "L" : "M") + x(i).toFixed(1) + "," + y(v).toFixed(1); pen = true; });
      return d;
    };
    var step = max > 20 ? 10 : max > 8 ? 4 : 2, grid = "";
    for (var g = 0; g <= max; g += step) grid += '<line x1="' + L + '" x2="' + (W - R) + '" y1="' + y(g) + '" y2="' + y(g) + '" stroke="#E3E8EE"/>' +
      '<text x="' + (L - 6) + '" y="' + (y(g) + 4) + '" text-anchor="end">' + g + "</text>";
    var ticks = "";
    for (var t = 0; t < 24; t += 3) ticks += '<text x="' + x(t) + '" y="' + (H - 8) + '" text-anchor="middle">' + t + ":00</text>";
    var hsel = +hourIn.value;
    var sum = function (a) { return a.reduce(function (s, v) { return s + (v || 0); }, 0); };
    var mae = function (a) { var s = 0, c = 0; a.forEach(function (v, i) { if (v !== null && Y[i] !== null) { s += Math.abs(v - Y[i]); c++; } }); return c ? (s / c).toFixed(2) : "–"; };
    panel.innerHTML = "<p><b>" + name + "</b>, " + label(dateSel.value) + ". Day total: actual " + sum(Y) +
      ", LightGBM " + sum(M).toFixed(0) + ", baseline " + sum(B).toFixed(0) + ". Hourly error: LightGBM " + mae(M) + ", baseline " + mae(B) + ".</p>" +
      '<svg viewBox="0 0 ' + W + " " + H + '" class="ex-chart" role="img" aria-label="Hourly actual and predicted pickups at ' + name.replace(/"/g, "") + '">' +
      grid + ticks +
      '<rect x="' + (x(hsel) - w / 48) + '" y="' + T + '" width="' + (w / 24) + '" height="' + hh + '" fill="#F4F7FA"/>' +
      '<path d="' + line(B) + '" fill="none" stroke="' + GRAY + '" stroke-width="2" stroke-dasharray="5 4"/>' +
      '<path d="' + line(M) + '" fill="none" stroke="' + BLUE + '" stroke-width="2.5"/>' +
      '<path d="' + line(Y) + '" fill="none" stroke="' + NAVY + '" stroke-width="1.5"/>' +
      Y.map(function (v, i) { return v === null ? "" : '<circle cx="' + x(i) + '" cy="' + y(v) + '" r="2.6" fill="' + NAVY + '"><title>' + i + ":00 actual " + v + ", LightGBM " + (M[i] === null ? "–" : M[i].toFixed(1)) + ", baseline " + (B[i] === null ? "–" : B[i].toFixed(1)) + "</title></circle>"; }).join("") +
      "</svg>" +
      '<p class="ex-key"><span class="ln" style="border-color:' + NAVY + '"></span>Actual <span class="ln" style="border-color:' + BLUE + ';border-width:3px"></span>LightGBM (night before) <span class="ln dash" style="border-color:' + GRAY + '"></span>Baseline: station × hour × weekday average</p>';
  }

  function loadDay(d) {
    status.hidden = true;
    var p = cache[d] || (cache[d] = getJSON(BASE + d + ".json"));
    return p.then(function (data) { day = data; render(); })
            .catch(function (e) { delete cache[d]; fail("Could not load data for " + d + " (" + e.message + ")."); });
  }

  function initMap() {
    if (typeof L === "undefined") { fail("The map library did not load; the summary and station chart still work."); return; }
    map = L.map("ex-map", { zoomControl: true, scrollWheelZoom: false }).setView([42.36, -71.08], 12);
    var tiles = L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
      maxZoom: 18, opacity: 0.45,
      attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
    }).addTo(map);
    var tileErrors = 0;
    tiles.on("tileerror", function () { if (++tileErrors === 4) fail("Map tiles could not load; stations are shown on a blank background."); });
    layer = L.layerGroup().addTo(map);
    Object.keys(stations).forEach(function (id) {
      var s = stations[id];
      var mk = L.circleMarker([s.lat, s.lon], { radius: 4, weight: 0.6, color: "#fff", fillOpacity: 0, opacity: 0 })
        .bindTooltip("", { direction: "top" })
        .on("click", function () { selected = +id; render(); });
      mk.addTo(layer);
      markers[id] = mk;
    });
  }

  Promise.all([getJSON(BASE + "stations.json"), getJSON(BASE + "days.json")]).then(function (r) {
    r[0].forEach(function (s) { stations[s[0]] = { name: s[1], lat: s[2], lon: s[3] }; });
    days = r[1];
    dateSel.innerHTML = days.map(function (d) { return '<option value="' + d + '">' + label(d) + "</option>"; }).join("");
    dateSel.value = days.indexOf("2026-09-15") >= 0 ? "2026-09-15" : days[0];
    var mit = r[0].filter(function (s) { return s[1] === "MIT at Mass Ave / Amherst St"; })[0];
    selected = mit ? mit[0] : null;
    initMap();
    dateSel.addEventListener("change", function () { loadDay(dateSel.value); });
    hourIn.addEventListener("input", render);
    modeSel.addEventListener("change", render);
    return loadDay(dateSel.value);
  }).catch(function (e) { fail("The explorer data could not be loaded (" + e.message + "). The rest of the page is unaffected."); });
})();
