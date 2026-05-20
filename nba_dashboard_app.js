/* nba_dashboard_app.js — minutes + advanced charts */
(function () {
  "use strict";

  var THEME_KEY = "pacers-dash-theme";

  var metric = "ts_pct_game";
  var minutesChart = null;
  var advancedChart = null;

  var metrics = [
    ["ts_pct_game", "TS%", "pct", "#2563eb"],
    ["usg_pct_game", "USG%", "pct", "#7c3aed"],
    ["net_rating_game", "NET RTG", "num", "#0d9488"],
    ["plus_minus_game", "BPM", "num", "#c2410c"],
  ];

  function currentTeam() {
    try {
      if (!DATA || !DATA.teams || !DATA.teams.length) {
        return { players: [], name: "", nickname: "", abbr: "", accent_color: "#0f2748" };
      }
      var t = DATA.teams[currentTeamIdx];
      if (!t)
        return { players: [], name: "", nickname: "", abbr: "", accent_color: "#0f2748" };
      return t;
    } catch (e) {
      return { players: [], name: "", nickname: "", abbr: "", accent_color: "#0f2748" };
    }
  }

  function playerByName(team, name) {
    if (!team || !team.players || !name) return null;
    for (var i = 0; i < team.players.length; i++) {
      if (team.players[i].player === name) return team.players[i];
    }
    return null;
  }

  function hexRgb(hex) {
    if (!hex || typeof hex !== "string") return { r: 15, g: 39, b: 72 };
    var h = hex.replace(/^#/, "");
    if (h.length === 3) {
      h = h[0] + h[0] + h[1] + h[1] + h[2] + h[2];
    }
    var n = parseInt(h, 16);
    if (n !== n || h.length !== 6) return { r: 15, g: 39, b: 72 };
    return { r: (n >> 16) & 255, g: (n >> 8) & 255, b: n & 255 };
  }

  function accentRgba(hex, a) {
    var c = hexRgb(hex);
    return "rgba(" + c.r + "," + c.g + "," + c.b + "," + a + ")";
  }

  function heroLabelFromAccent(hex) {
    var rgb = hexRgb(hex);
    var rw = 255,
      gw = 255,
      bw = 255;
    var blend = 0.7;
    var r = Math.round(rgb.r + (rw - rgb.r) * blend);
    var g = Math.round(rgb.g + (gw - rgb.g) * blend);
    var b = Math.round(rgb.b + (bw - rgb.b) * blend);
    return "rgba(" + r + "," + g + "," + b + ",0.95)";
  }

  function applyTeamChrome() {
    var team = currentTeam();
    var accent =
      typeof team.accent_color === "string" && team.accent_color.trim()
        ? team.accent_color.trim()
        : "#0f2748";
    var rgb = hexRgb(accent);
    if (!rgb) rgb = { r: 15, g: 39, b: 72 };
    var root = document.documentElement;
    var isDark = root.dataset.theme === "dark";

    root.style.setProperty("--team-accent", accent);
    root.style.setProperty("--team-accent-label", heroLabelFromAccent(accent));

    function edge(mult) {
      return "rgba(" + rgb.r + "," + rgb.g + "," + rgb.b + "," + mult + ")";
    }

    root.style.setProperty("--team-accent-item-edge", isDark ? edge(0.4) : edge(0.28));
    root.style.setProperty("--team-accent-top-ring", isDark ? edge(0.5) : edge(0.35));
    root.style.setProperty("--team-accent-border-hover", isDark ? edge(0.42) : edge(0.28));

    root.style.setProperty("--toggle-active-bg", accent);
    root.style.setProperty("--toggle-active-fg", "#fff");

    root.style.setProperty("--pill-bg", isDark ? edge(0.2) : edge(0.1));
    root.style.setProperty(
      "--pill-text",
      isDark ? "rgba(186,210,255,0.95)" : accent
    );

    var hero = document.querySelector(".hero");
    if (hero) {
      hero.style.background =
        "linear-gradient(133deg,#0c1628 0%," +
        accent +
        " 48%, #060912 100%)";
    }

    var titleEl = document.getElementById("teamHeroTitle");
    var copyEl = document.getElementById("teamHeroCopy");
    var season = DATA && DATA.season ? DATA.season : "";
    var tname = team.name || "";

    if (titleEl)
      titleEl.textContent =
        tname && season ? tname + " — " + season : tname || season || "NBA dashboard";

    if (copyEl)
      copyEl.textContent = tname
        ? "Game logs, minutes, listings, and per-game advanced box metrics."
        : "Select a team to browse players and charts.";
    renderCredibilityStrip();
  }

  function renderCredibilityStrip() {
    var el = document.getElementById("modelCredibilityStrip");
    if (!el) return;
    el.innerHTML = "";
    var meta = (DATA && DATA.meta) || {};
    var em = meta.eval_metrics || null;
    if (!em) {
      el.style.display = "none";
      return;
    }
    el.style.display = "flex";

    function pill(label, value, cls) {
      var span = document.createElement("span");
      span.className = "cred-pill" + (cls ? " " + cls : "");
      span.innerHTML =
        '<span class="cred-label">' + label + '</span>' +
        '<span class="cred-value">' + value + '</span>';
      return span;
    }

    function fmt3(x) {
      return (Math.round(Number(x) * 1000) / 1000).toFixed(3);
    }

    function fmtPct(x) {
      return (Number(x) * 100).toFixed(0) + "%";
    }

    if (em.calibrated_pr_auc != null) {
      var p = pill(
        "PR-AUC",
        fmt3(em.calibrated_pr_auc),
        em.calibrated_pr_auc >= (em.prevalence || 0) ? "cred-good" : ""
      );
      p.title =
        "Positive-class ranking on held-out 25% per-team chronological tail, n=" +
        (em.test_n || "?") +
        ". Calibrated XGB.";
      el.appendChild(p);
    } else if (em.calibrated_auc != null) {
      var auc = pill("ROC-AUC", fmt3(em.calibrated_auc), em.calibrated_auc >= 0.9 ? "cred-good" : "");
      auc.title = "Fallback headline metric: held-out 25% per-team chronological tail.";
      el.appendChild(auc);
    }
    if (em.calibrated_precision_at_30pct != null) {
      var hp = pill("Precision @30%", fmtPct(em.calibrated_precision_at_30pct), "cred-good");
      hp.title = "Of rows with calibrated risk >= 30%, the share that were next-game listings.";
      el.appendChild(hp);
    }
    if (em.calibrated_brier_skill_score != null) {
      var b = pill("Brier skill", fmtPct(em.calibrated_brier_skill_score), "cred-good");
      b.title = "Improvement in Brier score versus predicting the held-out base rate for every row.";
      el.appendChild(b);
    }
  }

  function populateTeamSelect() {
    var sel = document.getElementById("teamSelect");
    if (!sel || !DATA || !DATA.teams) return;
    sel.innerHTML = "";
    for (var i = 0; i < DATA.teams.length; i++) {
      var o = document.createElement("option");
      o.value = String(i);
      o.textContent = DATA.teams[i].name;
      sel.appendChild(o);
    }
    sel.value =
      String(Math.min(Math.max(Number(currentTeamIdx) || 0, 0), DATA.teams.length - 1));
  }

  function populatePlayerSelect() {
    var sel = document.getElementById("playerSelect");
    if (!sel) return;
    sel.innerHTML = "";
    var team = currentTeam();
    if (!team.players || !team.players.length) return;
    for (var i = 0; i < team.players.length; i++) {
      var o = document.createElement("option");
      o.value = team.players[i].player;
      o.textContent = team.players[i].player;
      sel.appendChild(o);
    }
    var found =
      !!currentPlayer && playerByName(team, currentPlayer) != null ? currentPlayer : team.players[0].player;
    currentPlayer = found;
    sel.value = found;
  }

  function toggleTheme() {
    var root = document.documentElement;
    var next = root.dataset.theme === "dark" ? "light" : "dark";
    root.dataset.theme = next;
    try {
      localStorage.setItem(THEME_KEY, next);
    } catch (e) {}
    syncThemeToggle();
    applyTeamChrome();
    render();
  }

  function syncThemeToggle() {
    var btn = document.getElementById("themeToggle");
    if (!btn) return;
    btn.setAttribute("aria-pressed", document.documentElement.dataset.theme === "dark" ? "true" : "false");
  }

  function getCssVarPair(nameLight, fallback) {
    var v = getComputedStyle(document.documentElement).getPropertyValue(nameLight).trim();
    return v || fallback;
  }

  function getChartTheme() {
    return {
      tick: getCssVarPair("--chart-tick", "rgba(9,17,31,.58)"),
      grid: getCssVarPair("--chart-grid", "rgba(9,17,31,.08)"),
      legend: getCssVarPair("--chart-legend", "rgba(9,17,31,.58)"),
      lineMuted: getCssVarPair("--chart-line-muted", "rgba(9,17,31,.25)"),
      avgLine: getCssVarPair("--chart-avg-line", "rgba(9,17,31,.55)"),
      pointBorder: getCssVarPair("--chart-point-border", "rgba(9,17,31,.45)"),
      fillTop: getCssVarPair("--chart-minutes-fill-top", "rgba(253,187,48,.28)"),
      fillBot: getCssVarPair("--chart-minutes-fill-bottom", "rgba(253,187,48,0)"),
      lineArea: getCssVarPair("--chart-line-area-fill", "rgba(253,187,48,.12)"),
      riskHigh: getCssVarPair("--chart-risk-high", "#b91c1c"),
      riskMed: getCssVarPair("--chart-risk-med", "#ca8a04"),
      riskLow: getCssVarPair("--chart-risk-low", "#15803d"),
      netPos: getCssVarPair("--chart-net-pos", "rgba(37,99,235,.78)"),
      netNeg: getCssVarPair("--chart-net-neg", "rgba(220,38,38,.82)"),
      listedOutFill: getCssVarPair("--chart-listed-out-fill", "#5c1a33"),
      listedOutBorder: getCssVarPair("--chart-listed-out-border", "rgba(255,255,255,.9)"),
      listedQFill: getCssVarPair("--chart-listed-q-fill", "#a16207"),
      listedQBorder: getCssVarPair("--chart-listed-q-border", "rgba(9,17,31,.4)"),
    };
  }

  function metricDef(key) {
    for (var i = 0; i < metrics.length; i++) if (metrics[i][0] === key) return metrics[i];
    return metrics[0];
  }

  function meanFinite(xs) {
    var s = 0,
      n = 0;
    for (var i = 0; i < xs.length; i++) {
      var v = xs[i];
      if (v != null && v === v) {
        s += Number(v);
        n++;
      }
    }
    return n ? s / n : null;
  }

  function shortDate(iso) {
    if (!iso) return "";
    var p = iso.split("-");
    if (p.length < 3) return iso;
    return p[1] + "/" + p[2];
  }

  /** Full ISO date (YYYY-MM-DD) as chart category — avoids duplicate MM/DD across season years. */
  function chartCategoryDate(iso) {
    return iso || "";
  }

  function formatTooltipTitle(iso) {
    if (!iso) return "";
    var d = new Date(iso + "T12:00:00");
    if (isNaN(d.getTime())) return String(iso);
    return d.toLocaleDateString(undefined, {
      weekday: "short",
      year: "numeric",
      month: "short",
      day: "numeric",
    });
  }

  /** Copy and sort by ISO date so category index matches calendar order left → right. */
  function sortRowsChrono(rows) {
    return rows.slice().sort(function (a, b) {
      var da = String((a && a.date) || "");
      var db = String((b && b.date) || "");
      if (da < db) return -1;
      if (da > db) return 1;
      return 0;
    });
  }

  /** Chart.js scatter rejects raw `null`; NaN y yields a skipped point but keeps label alignment. */
  function scatterSlotNaN(labels, i) {
    return { x: labels[i], y: NaN };
  }

  /**
   * Index into chart.data.labels / rows for the hovered game.
   * Sparse scatter datasets (DNP, risk, listed) use dataIndex into their own arrays — not game index.
   */
  function categoryGameIndexFromTooltip(items, chart) {
    var labels = (chart && chart.data && chart.data.labels) || [];
    var datasets = (chart && chart.data && chart.data.datasets) || [];
    var n = labels.length;
    if (!n || !items || !items.length) return 0;
    var k,
      it,
      raw,
      j,
      dlen,
      lab;

    /* Sparse scatter rows carry explicit game index — Chart.js dataIndex is NOT aligned to labels. */
    for (k = 0; k < items.length; k++) {
      it = items[k];
      if (!it) continue;
      raw = it.raw;
      if (raw && typeof raw === "object" && !Array.isArray(raw)) {
        j = raw._gi;
        if (j != null && j === j && j >= 0 && j < n) return j;
      }
    }

    for (k = 0; k < items.length; k++) {
      it = items[k];
      if (!it) continue;
      raw = it.raw;
      if (raw && typeof raw === "object" && !Array.isArray(raw) && raw.x != null) {
        j = labels.indexOf(String(raw.x));
        if (j < 0 && typeof raw.x === "number" && raw.x === Math.floor(raw.x) && raw.x >= 0 && raw.x < n)
          j = raw.x;
        if (j >= 0) return j;
      }
      lab = it.label;
      if (lab != null) {
        j = labels.indexOf(String(lab));
        if (j >= 0) return j;
      }
    }
    for (k = 0; k < items.length; k++) {
      it = items[k];
      if (!it || it.datasetIndex == null || it.dataIndex == null) continue;
      dlen =
        datasets[it.datasetIndex] && datasets[it.datasetIndex].data
          ? datasets[it.datasetIndex].data.length
          : 0;
      if (dlen === n && it.dataIndex >= 0 && it.dataIndex < n) return it.dataIndex;
    }
    return 0;
  }

  /**
   * Same game-index logic as categoryGameIndexFromTooltip, but for Chart.js
   * active hover elements { datasetIndex, index } (not tooltip items).
   */
  function categoryGameIndexFromActive(active, chart) {
    if (!active || !active.length || !chart) return 0;
    var pseudo = [];
    var datasets = chart.data.datasets || [];
    var i, a, idx, ds, raw;
    for (i = 0; i < active.length; i++) {
      a = active[i];
      if (!a || a.datasetIndex == null) continue;
      idx = a.index !== undefined && a.index !== null ? a.index : a.dataIndex;
      if (idx == null) continue;
      ds = datasets[a.datasetIndex];
      raw = ds && ds.data ? ds.data[idx] : undefined;
      pseudo.push({ raw: raw, datasetIndex: a.datasetIndex, dataIndex: idx });
    }
    return categoryGameIndexFromTooltip(pseudo, chart);
  }

  var categoryTooltipPositionerRegistered = false;

  /** Tooltip default "average" Y mixes DNP (bottom) with line points — box floats off the cursor. */
  function ensureCategoryColumnTooltipPositioner() {
    if (categoryTooltipPositionerRegistered || typeof Chart === "undefined") return;
    var T = Chart.Tooltip;
    if (!T || !T.positioners) return;
    if (T.positioners.nbaCategoryColumn) {
      categoryTooltipPositionerRegistered = true;
      return;
    }
    T.positioners.nbaCategoryColumn = function (active, eventPosition) {
      var chart = this.chart;
      var ca = chart.chartArea;
      var xScale = chart.scales.x;
      if (!active || !active.length || !xScale || !ca) return false;
      var gi = categoryGameIndexFromActive(active, chart);
      var x = xScale.getPixelForValue(gi);
      if (x !== x) return false;
      var y =
        eventPosition && eventPosition.y === eventPosition.y
          ? eventPosition.y
          : ca.top + ca.height * 0.35;
      y = Math.min(Math.max(y, ca.top + 2), ca.bottom - 2);
      return { x: x, y: y };
    };
    categoryTooltipPositionerRegistered = true;
  }

  /** Smooth Y values only for under-line fill (actual minutes line stays truthful with nulls at DNP). */
  function interpolateFillGaps(series) {
    var out = series.slice();
    var n = out.length;
    var i = 0;
    while (i < n) {
      while (i < n && out[i] != null && out[i] === out[i]) i++;
      if (i >= n) break;
      var start = i;
      while (i < n && (out[i] == null || out[i] !== out[i])) i++;
      var end = i;
      var L = start > 0 ? out[start - 1] : null;
      var R = end < n ? out[end] : null;
      var k;
      if (L != null && L === L && R != null && R === R) {
        for (k = start; k < end; k++) {
          var t = (k - start + 1) / (end - start + 1);
          out[k] = L + (R - L) * t;
        }
      } else if (L != null && L === L) {
        for (k = start; k < end; k++) out[k] = L;
      } else if (R != null && R === R) {
        for (k = start; k < end; k++) out[k] = R;
      }
    }
    return out;
  }

  var crosshairState = typeof WeakMap !== "undefined" ? new WeakMap() : null;
  var crosshairPluginRegistered = false;

  /**
   * Chart.js inChartArea is strict to chartArea rect; DNP markers sit on y≈-2 with pointRadius,
   * so the cursor can sit just outside that rect while still on the marker — tooltip/crosshair flicker.
   * Treat a slightly taller band (same x range as plot) as in-chart for hover/tooltip/crosshair.
   */
  function minutesChartPointerInPlotBand(chart, evt) {
    if (!chart || !evt || typeof Chart === "undefined") return false;
    var ca = chart.chartArea;
    if (!ca || ca.width <= 0 || ca.height <= 0) return false;
    var rel =
      typeof Chart.helpers.getRelativePosition === "function"
        ? Chart.helpers.getRelativePosition(evt, chart)
        : { x: evt.x, y: evt.y };
    var yPadTop = 10;
    var yPadBot = 30;
    return (
      rel.x >= ca.left &&
      rel.x <= ca.right &&
      rel.y >= ca.top - yPadTop &&
      rel.y <= ca.bottom + yPadBot
    );
  }

  function ensureCrosshairPlugin() {
    if (crosshairPluginRegistered) return;

    var plugin = {
      id: "nbaDashCrosshair",
      afterInit: function (chart) {
        if (!crosshairState) return;
        if (!chart.canvas || chart.canvas.id !== "minutesChart") return;
        crosshairState.set(chart, { x: null });
      },
      beforeEvent: function (chart, args) {
        if (!chart.canvas || chart.canvas.id !== "minutesChart") return;
        var e = args.event;
        var t = String(e.native ? e.native.type || e.type : e.type);
        if (t.indexOf("leave") >= 0 || t.indexOf("out") >= 0) return;
        if (minutesChartPointerInPlotBand(chart, e)) args.inChartArea = true;
      },
      afterEvent: function (chart, args) {
        if (chart.canvas && chart.canvas.id !== "minutesChart") return;
        var e = args.event;
        if (!crosshairState) return;
        var st = crosshairState.get(chart);
        if (!st) return;
        var t = String(e.native ? e.native.type || e.type : e.type);
        if (
          t.indexOf("leave") >= 0 ||
          t.indexOf("out") >= 0
        ) {
          st.x = null;
          chart.draw();
          return;
        }
        if (!args.inChartArea && !minutesChartPointerInPlotBand(chart, e)) {
          st.x = null;
          chart.draw();
          return;
        }
        var xScale = chart.scales.x;
        var labels = (chart.data && chart.data.labels) || [];
        if (!xScale || !labels.length) {
          st.x = e.x;
          chart.draw();
          return;
        }
        var rel =
          typeof Chart.helpers.getRelativePosition === "function"
            ? Chart.helpers.getRelativePosition(e, chart)
            : { x: e.x, y: e.y };
        var xi = rel.x;
        var best = 0;
        /* Pass Chart.js chart event (same as tooltip/hitTest), not native — avoids x drift. */
        var modeEls =
          typeof chart.getElementsAtEventForMode === "function"
            ? chart.getElementsAtEventForMode(e, "index", { intersect: false, axis: "x" }, false)
            : null;
        if (modeEls && modeEls.length && modeEls[0].index != null) {
          var hi = modeEls[0].index;
          if (hi >= 0 && hi < labels.length) best = hi;
        } else {
          var bestDist = Infinity;
          for (var i = 0; i < labels.length; i++) {
            // Do not use getPixelForTick(i): after autoSkip, tick indices are not data indices.
            var px = xScale.getPixelForValue(i);
            if (px == null || px !== px) continue;
            var d = Math.abs(px - xi);
            if (d < bestDist) {
              bestDist = d;
              best = i;
            }
          }
        }
        var snap = xScale.getPixelForValue(best);
        st.x = snap != null && snap === snap ? snap : e.x;
        chart.draw();
      },
      afterDatasetsDraw: function (chart) {
        if (chart.canvas && chart.canvas.id !== "minutesChart") return;
        if (!crosshairState) return;
        var st = crosshairState.get(chart);
        if (!st || st.x == null) return;
        var ctx = chart.ctx;
        var top = chart.chartArea.top,
          bot = chart.chartArea.bottom;
        ctx.save();
        ctx.beginPath();
        ctx.moveTo(st.x, top);
        ctx.lineTo(st.x, bot);
        ctx.lineWidth = 1;
        ctx.strokeStyle = getChartTheme().avgLine;
        ctx.setLineDash([4, 4]);
        ctx.stroke();
        ctx.restore();
      },
    };

    Chart.register(plugin);
    crosshairPluginRegistered = true;
  }

  function destroyChart(inst) {
    if (inst) {
      try {
        inst.destroy();
      } catch (e) {}
    }
    return null;
  }

  function renderMinutes(p) {
    ensureCrosshairPlugin();
    ensureCategoryColumnTooltipPositioner();
    var ct = getChartTheme();
    var canvas = document.getElementById("minutesChart");
    if (!canvas || typeof Chart === "undefined") return;
    minutesChart = destroyChart(minutesChart);

    var rows = sortRowsChrono(p.rows || []);
    var labels = rows.map(function (r) {
      return chartCategoryDate(r.date);
    });
    var accent = currentTeam().accent_color || "#0f2748";
    var rollLine = rows.map(function (r) {
      return r.roll != null && r.roll === r.roll ? Number(r.roll) : null;
    });
    var minLine = rows.map(function (r) {
      if (!r.played || r.dnp) return null;
      return Number(r.min);
    });
    var minLineFill = interpolateFillGaps(minLine);

    /**
     * Scatter series must be dense (length === labels.length, null when no point).
     * Chart.js "index" interaction uses the nearest hit's element index for *every* dataset;
     * sparse scatter used compressed indices, so DNPs pointed at the wrong game row.
     */
    function riskPtsDense(tier) {
      var out = [];
      for (var i = 0; i < rows.length; i++) {
        var rr = rows[i];
        var t = riskTierForRow(rr);
        var yPlay = rr.played && !rr.dnp && rr.min != null ? Number(rr.min) : null;
        if (t !== tier || rr.injury_risk == null) {
          out.push(scatterSlotNaN(labels, i));
          continue;
        }
        out.push({ x: labels[i], y: yPlay != null ? yPlay : -1, _gi: i });
      }
      return out;
    }

    /** Normalize payload `listed_status` (aligned with Python `dashboard_payload.listed_status`). */
    function listedTier(ls) {
      if (!ls) return "";
      var s = String(ls).trim();
      if (!s) return "";
      if (/^\s*out\b/i.test(s)) return "out";
      if (/^\s*questionable\b/i.test(s)) return "questionable";
      if (/^\s*doubtful\b/i.test(s)) return "doubtful";
      return "";
    }

    function listedPtsDense(status, pointStyle, border, fill, size) {
      var out = [];
      for (var i = 0; i < rows.length; i++) {
        var ls = rows[i].listed_status;
        if (listedTier(ls) !== status) {
          out.push(scatterSlotNaN(labels, i));
          continue;
        }
        var rr = rows[i];
        var yPlay = rr.played && !rr.dnp && rr.min != null ? Number(rr.min) : -2;
        out.push({
          x: labels[i],
          y: yPlay,
          _gi: i,
          _ps: pointStyle,
          _bd: border,
          _fl: fill,
          _sz: size,
        });
      }
      return out;
    }

    function dnpPtsDense() {
      var out = [];
      for (var i = 0; i < rows.length; i++) {
        var rr = rows[i];
        if (rr.dnp || !rr.played) out.push({ x: labels[i], y: -2, _gi: i });
        else out.push(scatterSlotNaN(labels, i));
      }
      return out;
    }

    var listedOut = listedPtsDense("out", "triangle", ct.listedOutBorder, ct.listedOutFill, 8);
    var listedDoub = listedPtsDense("doubtful", "rectRot", ct.listedQBorder, "rgba(196,92,0,.85)", 7);
    var listedQues = listedPtsDense("questionable", "circle", ct.listedQBorder, ct.listedQFill, 7);

    minutesChart = new Chart(canvas.getContext("2d"), {
      type: "line",
      data: {
        labels: labels,
        datasets: [
          {
            type: "line",
            label: "Minutes fill",
            data: minLineFill,
            spanGaps: true,
            borderWidth: 0,
            pointRadius: 0,
            tension: 0.32,
            fill: true,
            order: 4,
            backgroundColor: function (ctx) {
              var chart = ctx.chart;
              var area = chart.chartArea;
              if (!area || !chart.ctx) return ct.lineArea;
              var ctx2 = chart.ctx;
              var g = ctx2.createLinearGradient(0, area.top, 0, area.bottom);
              var dk = document.documentElement.dataset.theme === "dark";
              g.addColorStop(0, ct.fillTop);
              g.addColorStop(0.55, accentRgba(accent, dk ? 0.2 : 0.16));
              g.addColorStop(1, ct.fillBot);
              return g;
            },
            borderColor: "transparent",
          },
          {
            type: "line",
            label: "Rolling median (10g)",
            data: rollLine,
            spanGaps: true,
            borderColor: ct.lineMuted,
            backgroundColor: "transparent",
            borderWidth: 1.75,
            pointRadius: 0,
            tension: 0.35,
            order: 3,
          },
          {
            type: "line",
            label: "Minutes",
            data: minLine,
            spanGaps: false,
            borderColor: accent,
            backgroundColor: "transparent",
            fill: false,
            borderWidth: 2.25,
            pointRadius: 0,
            tension: 0.32,
            order: 2,
          },
          {
            type: "scatter",
            label: "Injury risk — high",
            data: riskPtsDense("high"),
            pointRadius: function (ctx) {
              var r = ctx.raw;
              if (!r || typeof r !== "object" || r.y !== r.y) return 0;
              return 5;
            },
            pointHoverRadius: function (ctx) {
              var r = ctx.raw;
              if (!r || typeof r !== "object" || r.y !== r.y) return 0;
              return 6;
            },
            showLine: false,
            parsing: false,
            backgroundColor: ct.riskHigh,
            borderColor: ct.pointBorder,
            borderWidth: 1.5,
            order: 1,
          },
          {
            type: "scatter",
            label: "Injury risk — med",
            data: riskPtsDense("medium"),
            pointRadius: function (ctx) {
              var r = ctx.raw;
              if (!r || typeof r !== "object" || r.y !== r.y) return 0;
              return 5;
            },
            pointHoverRadius: function (ctx) {
              var r = ctx.raw;
              if (!r || typeof r !== "object" || r.y !== r.y) return 0;
              return 6;
            },
            showLine: false,
            parsing: false,
            backgroundColor: ct.riskMed,
            borderColor: ct.pointBorder,
            borderWidth: 1.5,
            order: 1,
          },
          {
            type: "scatter",
            label: "Injury risk — low",
            data: riskPtsDense("low"),
            pointRadius: function (ctx) {
              var r = ctx.raw;
              if (!r || typeof r !== "object" || r.y !== r.y) return 0;
              return 5;
            },
            pointHoverRadius: function (ctx) {
              var r = ctx.raw;
              if (!r || typeof r !== "object" || r.y !== r.y) return 0;
              return 6;
            },
            showLine: false,
            parsing: false,
            backgroundColor: ct.riskLow,
            borderColor: ct.pointBorder,
            borderWidth: 1.5,
            order: 1,
          },
          {
            type: "scatter",
            label: "Listed out",
            data: listedOut,
            showLine: false,
            parsing: false,
            pointRadius: function (ctx) {
              var r = ctx.raw;
              if (!r || typeof r !== "object" || r.y !== r.y) return 0;
              return r._sz || 8;
            },
            pointStyle: function (ctx) {
              var r = ctx.raw;
              if (!r || typeof r !== "object" || r.y !== r.y) return "triangle";
              return r._ps || "triangle";
            },
            borderColor: function (ctx) {
              var r = ctx.raw;
              if (!r || typeof r !== "object" || r.y !== r.y) return "transparent";
              return r._bd || ct.listedOutBorder;
            },
            backgroundColor: function (ctx) {
              var r = ctx.raw;
              if (!r || typeof r !== "object" || r.y !== r.y) return "transparent";
              return r._fl || ct.listedOutFill;
            },
            borderWidth: 1.5,
            order: 6,
          },
          {
            type: "scatter",
            label: "Listed doubtful",
            data: listedDoub,
            showLine: false,
            parsing: false,
            pointRadius: function (ctx) {
              var r = ctx.raw;
              if (!r || typeof r !== "object" || r.y !== r.y) return 0;
              return r._sz || 7;
            },
            pointStyle: function (ctx) {
              var r = ctx.raw;
              if (!r || typeof r !== "object" || r.y !== r.y) return "rectRot";
              return r._ps || "rectRot";
            },
            borderColor: function (ctx) {
              var r = ctx.raw;
              if (!r || typeof r !== "object" || r.y !== r.y) return "transparent";
              return r._bd || ct.listedQBorder;
            },
            backgroundColor: function (ctx) {
              var r = ctx.raw;
              if (!r || typeof r !== "object" || r.y !== r.y) return "transparent";
              return r._fl || "rgba(196,92,0,.85)";
            },
            borderWidth: 1.5,
            order: 6,
          },
          {
            type: "scatter",
            label: "Listed questionable",
            data: listedQues,
            showLine: false,
            parsing: false,
            pointRadius: function (ctx) {
              var r = ctx.raw;
              if (!r || typeof r !== "object" || r.y !== r.y) return 0;
              return r._sz || 7;
            },
            pointStyle: function (ctx) {
              var r = ctx.raw;
              if (!r || typeof r !== "object" || r.y !== r.y) return "circle";
              return r._ps || "circle";
            },
            borderColor: function (ctx) {
              var r = ctx.raw;
              if (!r || typeof r !== "object" || r.y !== r.y) return "transparent";
              return r._bd || ct.listedQBorder;
            },
            backgroundColor: function (ctx) {
              var r = ctx.raw;
              if (!r || typeof r !== "object" || r.y !== r.y) return "transparent";
              return r._fl || ct.listedQFill;
            },
            borderWidth: 1.5,
            order: 6,
          },
          {
            type: "scatter",
            label: "DNP",
            data: dnpPtsDense(),
            showLine: false,
            parsing: false,
            pointStyle: "cross",
            pointRadius: function (ctx) {
              var r = ctx.raw;
              if (!r || typeof r !== "object" || r.y !== r.y) return 0;
              return 6;
            },
            pointHoverRadius: function (ctx) {
              var r = ctx.raw;
              if (!r || typeof r !== "object" || r.y !== r.y) return 0;
              return 7;
            },
            backgroundColor: "transparent",
            borderColor: ct.avgLine,
            borderWidth: 2,
            order: -1,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { mode: "index", intersect: false, axis: "x" },
        hover: { mode: "index", intersect: false, axis: "x" },
        plugins: {
          legend: {
            display: true,
            position: "bottom",
            /* Tight padding + small swatch keeps the legend on two rows for ~95%
               of viewport widths even with 7 series. We also hide auxiliary fill
               and trace-only series via the filter below. */
            labels: {
              color: ct.legend,
              boxWidth: 8,
              boxHeight: 8,
              padding: 8,
              usePointStyle: true,
              pointStyleWidth: 9,
              font: { family: '"Inter",system-ui,sans-serif', size: 10 },
              filter: function (item) {
                return item && item.text !== "Minutes fill";
              },
              generateLabels: function (chart) {
                var gen = Chart.defaults.plugins.legend.labels.generateLabels;
                var items =
                  typeof gen === "function" ? gen.call(this, chart) : [];
                if (!items || !items.length) return items || [];
                for (var i = 0; i < items.length; i++) {
                  var it = items[i];
                  var ds = chart.data.datasets[it.datasetIndex];
                  var lbl = ds && ds.label != null ? String(ds.label) : "";
                  if (lbl === "Listed out") {
                    it.pointStyle = "triangle";
                    it.fillStyle = ct.listedOutFill;
                    it.strokeStyle = ct.listedOutBorder;
                    it.lineWidth = 2;
                  } else if (lbl === "Listed doubtful") {
                    it.pointStyle = "rectRot";
                    it.fillStyle = "rgba(196,92,0,.85)";
                    it.strokeStyle = ct.listedQBorder;
                    it.lineWidth = 2;
                  } else if (lbl === "Listed questionable") {
                    it.pointStyle = "circle";
                    it.fillStyle = ct.listedQFill;
                    it.strokeStyle = ct.listedQBorder;
                    it.lineWidth = 2;
                  }
                }
                return items;
              },
            },
          },
          tooltip: {
            position: "nbaCategoryColumn",
            backgroundColor:
              document.documentElement.dataset.theme === "dark"
                ? "rgba(18,26,38,.94)"
                : "rgba(15,26,52,.93)",
            titleColor: "#f1f6ff",
            bodyColor: "rgba(230,240,252,.92)",
            borderColor: "rgba(255,255,255,.12)",
            borderWidth: 1,
            padding: 11,
            displayColors: true,
            callbacks: {
              title: function (items) {
                if (!items || !items.length) return "";
                var chart = items[0].chart;
                if (!chart) return "";
                var ix = categoryGameIndexFromTooltip(items, chart);
                var r = rows[ix];
                return r && r.date ? formatTooltipTitle(r.date) : "";
              },
              label: function (ctx) {
                var lbl = ctx.dataset.label || "";
                if (lbl === "Minutes fill") return null;
                if (
                  ctx.raw &&
                  typeof ctx.raw === "object" &&
                  !Array.isArray(ctx.raw) &&
                  ctx.raw.y !== ctx.raw.y
                ) {
                  return null;
                }

                var chart = ctx.chart;
                var labels = (chart.data && chart.data.labels) || [];
                var n = labels.length;
                var ds = chart.data.datasets[ctx.datasetIndex];
                var dlen = ds && ds.data ? ds.data.length : 0;

                var ix = null;
                if (
                  ctx.raw &&
                  typeof ctx.raw === "object" &&
                  !Array.isArray(ctx.raw) &&
                  ctx.raw._gi != null
                ) {
                  var g = Number(ctx.raw._gi);
                  if (g >= 0 && g < n) ix = g;
                }
                if (ix == null && dlen === n && ctx.dataIndex >= 0 && ctx.dataIndex < n)
                  ix = ctx.dataIndex;
                if (ix == null)
                  ix = categoryGameIndexFromTooltip(
                    [
                      {
                        raw: ctx.raw,
                        datasetIndex: ctx.datasetIndex,
                        dataIndex: ctx.dataIndex,
                        label: ctx.label,
                      },
                    ],
                    chart
                  );
                var r = rows[ix] || null;

                if (lbl === "Minutes") {
                  if (!r || r.dnp || !r.played) return lbl + ": —";
                  if (r.min == null || r.min !== r.min) return lbl + ": —";
                  return lbl + ": " + Number(r.min).toFixed(1);
                }
                if (lbl === "Rolling median (10g)") {
                  if (!r || r.roll == null || r.roll !== r.roll) return lbl + ": —";
                  return lbl + ": " + Number(r.roll).toFixed(1);
                }
                if (lbl.indexOf("Injury risk") === 0) {
                  if (!r || r.injury_risk == null) return null;
                  var tier = riskTierForRow(r);
                  var want =
                    lbl.indexOf("high") >= 0
                      ? "high"
                      : lbl.indexOf("med") >= 0
                        ? "medium"
                        : "low";
                  if (tier !== want) return null;
                  return lbl + ": " + (Number(r.injury_risk) * 100).toFixed(1) + "%";
                }
                if (lbl === "Listed out") {
                  if (!r || listedTier(r.listed_status) !== "out") return null;
                  return lbl;
                }
                if (lbl === "Listed doubtful") {
                  if (!r || listedTier(r.listed_status) !== "doubtful") return null;
                  return lbl;
                }
                if (lbl === "Listed questionable") {
                  if (!r || listedTier(r.listed_status) !== "questionable") return null;
                  return lbl;
                }
                if (lbl === "DNP") return "Did not play";
                return lbl;
              },
              footer: function (items) {
                if (!items || !items.length) return "";
                var chart = items[0].chart;
                if (!chart) return "";
                var ix = categoryGameIndexFromTooltip(items, chart);
                var r = rows[ix];
                if (!r) return "";
                if (r.injury_risk == null) return "";
                var tier = riskTierForRow(r);
                var lab =
                  tier === "high"
                    ? "high"
                    : tier === "low"
                      ? "low"
                      : "elevated";
                return (
                  "Modeled " +
                  lab +
                  " next-game injury risk: " +
                  (r.injury_risk * 100).toFixed(1) +
                  "%"
                );
              },
            },
          },
        },
        scales: {
          x: {
            grid: { color: ct.grid },
            ticks: {
              color: ct.tick,
              maxRotation: 0,
              autoSkip: true,
              maxTicksLimit: 9,
              callback: function (val) {
                return val ? shortDate(String(val)) : "";
              },
            },
          },
          y: {
            min: -4,
            suggestedMax: 44,
            grid: { color: ct.grid },
            ticks: { color: ct.tick },
            title: { display: true, text: "Minutes / markers", color: ct.legend },
          },
        },
      },
    });
  }

  function renderAdvanced(p) {
    ensureCategoryColumnTooltipPositioner();
    var ct = getChartTheme();
    var accent = currentTeam().accent_color || "#0f2748";
    var darkUi = document.documentElement.dataset.theme === "dark";

    var canvas = document.getElementById("advancedChart");
    if (!canvas || typeof Chart === "undefined") return;
    advancedChart = destroyChart(advancedChart);

    var rows = sortRowsChrono(p.rows || []);
    var labels = rows.map(function (r) {
      return chartCategoryDate(r.date);
    });
    var meta = metricDef(metric);
    var ys = rows.map(function (r) {
      return r[metric];
    });

    function fmtY(v) {
      return meta[2] === "pct" && v != null && v === v
        ? Number(v).toFixed(1) + "%"
        : v != null && v === v
          ? Number(v).toFixed(1)
          : "—";
    }

    var avg = meanFinite(
      ys.map(function (x) {
        return x != null && x === x ? Number(x) : null;
      })
    );

    function dnpScatterYDense() {
      var pts = [];
      var base =
        avg != null && avg === avg
          ? avg
          : 0;
      for (var i = 0; i < rows.length; i++) {
        var rr = rows[i];
        if (!rr.played || rr.dnp) pts.push({ x: labels[i], y: base, _gi: i });
        else pts.push(scatterSlotNaN(labels, i));
      }
      return pts;
    }

    var datasets = [];

    if (metric === "net_rating_game") {
      datasets.push({
        type: "bar",
        label: meta[1],
        data: ys.map(function (v) {
          return v == null || v !== v ? null : Number(v);
        }),
        backgroundColor: ys.map(function (v) {
          if (v == null || v !== v) return "rgba(148,163,184,.08)";
          return Number(v) >= 0 ? accentRgba(accent, 0.78) : ct.netNeg;
        }),
        borderColor: ys.map(function (v) {
          if (v == null || v !== v) return "transparent";
          return Number(v) >= 0 ? accent : ct.netNeg;
        }),
        borderWidth: { top: 1, left: 0, right: 0, bottom: 0 },
        borderRadius: 6,
        order: 5,
      });
    } else {
      datasets.push({
        type: "line",
        label: meta[1],
        data: ys.map(function (v) {
          return v;
        }),
        spanGaps: true,
        borderColor: accent,
        backgroundColor: accentRgba(accent, darkUi ? 0.14 : 0.12),
        fill: true,
        tension: 0.32,
        borderWidth: 2.25,
        pointRadius: function (ctx) {
          var v = ctx.dataset.data[ctx.dataIndex];
          return v == null || v !== v ? 0 : 3;
        },
        pointBackgroundColor: accent,
        pointBorderColor: ct.pointBorder,
        pointHoverRadius: function (ctx) {
          var v = ctx.dataset.data[ctx.dataIndex];
          return v == null || v !== v ? 0 : 5;
        },
        order: 5,
      });
    }

    if (avg != null && avg === avg) {
      datasets.push({
        type: "line",
        label: "Season average",
        data: rows.map(function () {
          return avg;
        }),
        spanGaps: true,
        borderDash: [6, 5],
        borderColor: ct.avgLine,
        backgroundColor: "transparent",
        pointRadius: 0,
        borderWidth: 1.75,
        order: 2,
      });
    }

    datasets.push({
      type: "scatter",
      label: "Status · DNP",
      data: dnpScatterYDense(),
      showLine: false,
      parsing: false,
      pointRadius: function (ctx) {
        var r = ctx.raw;
        if (!r || typeof r !== "object" || r.y !== r.y) return 0;
        return 5;
      },
      pointHoverRadius: function (ctx) {
        var r = ctx.raw;
        if (!r || typeof r !== "object" || r.y !== r.y) return 0;
        return 6;
      },
      pointStyle: "rectRot",
      backgroundColor: "rgba(148,163,184,.85)",
      borderColor: ct.pointBorder,
      borderWidth: 1,
      order: 1,
    });

    var configType = metric === "net_rating_game" ? "bar" : "line";

    advancedChart = new Chart(canvas.getContext("2d"), {
      type: configType,
      data: {
        labels: labels,
        datasets: datasets,
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction:
          metric === "net_rating_game"
            ? { mode: "nearest", intersect: true }
            : { mode: "index", intersect: false },
        plugins: {
          legend: {
            display: true,
            position: "bottom",
            labels: { color: ct.legend, boxWidth: 11, font: { size: 10.5 } },
          },
          tooltip: {
            position: "nbaCategoryColumn",
            backgroundColor:
              darkUi ? "rgba(18,26,38,.94)" : "rgba(15,26,52,.93)",
            titleColor: "#f1f6ff",
            bodyColor: "rgba(230,240,252,.92)",
            borderColor: "rgba(255,255,255,.12)",
            borderWidth: 1,
            padding: 11,
            callbacks: {
              title: function (items) {
                if (!items || !items.length) return "";
                var chart = items[0].chart;
                if (!chart) return "";
                var ix = categoryGameIndexFromTooltip(items, chart);
                var rr = rows[ix];
                return rr && rr.date ? formatTooltipTitle(rr.date) : "";
              },
              label: function (ctx) {
                var lbl = ctx.dataset.label || "";
                if (lbl.indexOf("Status · DNP") === 0) {
                  if (
                    ctx.raw &&
                    typeof ctx.raw === "object" &&
                    ctx.raw.y !== ctx.raw.y
                  ) {
                    return null;
                  }
                  var gi = categoryGameIndexFromTooltip(
                    [
                      {
                        raw: ctx.raw,
                        datasetIndex: ctx.datasetIndex,
                        dataIndex: ctx.dataIndex,
                        label: ctx.label,
                      },
                    ],
                    ctx.chart
                  );
                  var rr = rows[gi];
                  var tag = rr ? (rr.dnp ? "DNP" : "inactive") : "";
                  return (
                    lbl +
                    (rr && rr.matchup ? " · " + rr.matchup : "") +
                    (tag ? " — " + tag : "")
                  );
                }
                var dst = ctx.dataset.type || (ctx.chart.data.datasets[ctx.datasetIndex] || {}).type;
                var pv = ctx.parsed;
                var v =
                  dst === "bar" && pv && typeof pv.y === "number"
                    ? pv.y
                    : pv && typeof pv.y === "number"
                      ? pv.y
                      : null;
                return lbl + ": " + fmtY(v);
              },
            },
          },
        },
        scales: {
          x: {
            grid: { drawOnChartArea: metric !== "net_rating_game" },
            ticks: {
              color: ct.tick,
              maxRotation: 0,
              autoSkip: true,
              maxTicksLimit: metric === "net_rating_game" ? 10 : undefined,
              callback: function (val) {
                return val ? shortDate(String(val)) : "";
              },
            },
          },
          y: {
            grid: { color: ct.grid },
            ticks: {
              color: ct.tick,
              callback: function (val) {
                return meta[2] === "pct" ? val + "%" : val;
              },
            },
            title: { display: true, text: meta[1], color: ct.legend },
          },
        },
      },
    });
  }

  function statusSlug(ls) {
    if (!ls) return "pill-status";
    var s = String(ls).trim();
    if (/^\s*out\b/i.test(s)) return "status-out";
    if (/^\s*doubtful\b/i.test(s)) return "status-doubtful";
    if (/^\s*questionable\b/i.test(s)) return "status-questionable";
    return "pill-status";
  }

  function riskTierFromProb(p) {
    var v = Number(p);
    if (p == null || v !== v) return "";
    if (v >= 0.3) return "high";
    if (v >= 0.15) return "medium";
    return "low";
  }

  function riskTierForRow(r) {
    if (!r) return "";
    var byProb = riskTierFromProb(r.injury_risk);
    if (byProb) return byProb;
    return r.injury_risk_tier ? String(r.injury_risk_tier).toLowerCase() : "";
  }

  var MONTH_NAMES = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
  ];

  /**
   * Format the YYYY-MM month-key as "October 2023" for sticky game-log dividers.
   * Falls back to the raw key if the date string is malformed so we never render
   * an empty header above a group.
   */
  function formatMonthHeader(monthKey) {
    if (!monthKey || monthKey.length < 7) return monthKey || "";
    var year = monthKey.slice(0, 4);
    var monthIdx = Number(monthKey.slice(5, 7)) - 1;
    if (monthIdx < 0 || monthIdx > 11) return monthKey;
    return MONTH_NAMES[monthIdx] + " " + year;
  }

  /**
   * Walk the (already newest-first) rows and pre-compute per-month counts so we
   * can render section headers like "October 2023 · 9 games" without a second
   * pass during DOM build-up.
   */
  function groupMonthCounts(rows) {
    var counts = {};
    for (var i = 0; i < rows.length; i++) {
      var d = String((rows[i] && rows[i].date) || "");
      if (d.length < 7) continue;
      var key = d.slice(0, 7);
      counts[key] = (counts[key] || 0) + 1;
    }
    return counts;
  }

  function renderList(p) {
    var head = document.getElementById("boxScoreHead");
    var listEl = document.getElementById("gameList");
    if (!head || !listEl) return;
    head.textContent =
      "Box score — opponent & results (" + ((p.rows && p.rows.length) || 0) + " games)";

    var rows = [].concat(p.rows || []).reverse();
    var monthCounts = groupMonthCounts(rows);
    var currentMonthKey = null;

    listEl.innerHTML = "";
    for (var i = 0; i < rows.length; i++) {
      var r = rows[i];
      var dateStr = String((r && r.date) || "");
      var monthKey = dateStr.length >= 7 ? dateStr.slice(0, 7) : null;
      if (monthKey && monthKey !== currentMonthKey) {
        var header = document.createElement("div");
        header.className = "game-month";
        var c = monthCounts[monthKey] || 0;
        header.innerHTML =
          '<span>' +
          formatMonthHeader(monthKey) +
          '</span><span class="game-month-count">' +
          c +
          (c === 1 ? " game" : " games") +
          "</span>";
        listEl.appendChild(header);
        currentMonthKey = monthKey;
      }
      var top = i === 0 ? " item top" : "";
      var el = document.createElement("article");
      el.className = "item" + top;

      var wl = String(r.wl || "").trim().toUpperCase();
      var wlClass = wl === "W" ? "good" : wl === "L" ? "loss" : "";
      var wlLbl = wl || "–";

      var badges = "";

      badges +=
        '<span class="pill ' +
        wlClass +
        '">' +
        wlLbl +
        "</span>";

      if (r.listed_status)
        badges +=
          '<span class="pill pill-status ' +
          statusSlug(r.listed_status) +
          '">' +
          String(r.listed_status) +
          "</span>";

      if (r.dnp || !r.played)
        badges += '<span class="pill pill-status">DNP</span>';

      if (r.injury_risk != null) {
        var tierRaw = riskTierForRow(r);
        var tierLbl =
          tierRaw === "high" ? "High" : tierRaw === "low" ? "Low" : "Elevated";
        var pctNum = Number(r.injury_risk * 100).toFixed(1);
        badges +=
          '<span class="pill pill-risk-merged risk-tier-' +
          tierRaw +
          '">' +
          tierLbl +
          ' injury risk: <span class="risk-pct">' +
          pctNum +
          '%</span> next game</span>';
      } else {
        badges +=
          '<span class="pill pill-risk-merged pill-muted">No modeled risk score</span>';
      }

      var minutesShow =
        r.dnp || !r.played ? "—" : r.min != null ? Number(r.min).toFixed(1) : "—";

      el.innerHTML =
        '<div class="head">' +
        '<div class="title">' +
        (r.matchup || "") +
        "<br/><span style=\"font-weight:500;opacity:.75;font-size:.78rem;\">" +
        (r.date || "") +
        "</span>" +
        "</div>" +
        '<div class="badges">' +
        badges +
        "</div>" +
        "</div>" +
        '<div class="mini">' +
        "<div>MINS<strong>" +
        minutesShow +
        "</strong></div>" +
        "<div>PTS<strong>" +
        fmtCell(r.pts) +
        "</strong></div>" +
        "<div>REB<strong>" +
        fmtCell(r.reb) +
        "</strong></div>" +
        "<div>AST<strong>" +
        fmtCell(r.ast) +
        "</strong></div>" +
        "</div>";

      listEl.appendChild(el);
    }
  }

  function fmtCell(x) {
    return x != null && x === x ? String(x) : "—";
  }

  /**
   * Build a compact SVG sparkline for the KPI cards.
   * Renders the last `take` played-game values of `field` from `rows` (DNPs
   * skipped). Returns an empty string when there aren't enough points so we
   * fall back to a clean card without a degenerate flat line.
   */
  function buildSparkSvg(rows, field, take) {
    if (!rows || !rows.length) return "";
    var values = [];
    for (var i = 0; i < rows.length; i++) {
      var r = rows[i];
      if (!r || r.dnp || r.played === false) continue;
      var v = r[field];
      if (v == null || v !== v) continue;
      values.push(Number(v));
    }
    if (values.length < 3) return "";
    values = values.slice(-take);

    var n = values.length;
    var w = 100;
    var h = 26;
    var pad = 1.5;
    var lo = Infinity,
      hi = -Infinity;
    for (var k = 0; k < n; k++) {
      if (values[k] < lo) lo = values[k];
      if (values[k] > hi) hi = values[k];
    }
    var range = hi - lo;
    if (range < 1e-6) {
      lo -= 0.5;
      hi += 0.5;
      range = 1;
    }
    var xs = [];
    var ys = [];
    for (var j = 0; j < n; j++) {
      var x = n === 1 ? w / 2 : (j / (n - 1)) * (w - 2 * pad) + pad;
      var y = h - pad - ((values[j] - lo) / range) * (h - 2 * pad);
      xs.push(x);
      ys.push(y);
    }
    var linePts = "";
    for (var i2 = 0; i2 < n; i2++) {
      linePts += (i2 ? " L" : "M") + xs[i2].toFixed(2) + " " + ys[i2].toFixed(2);
    }
    var areaPts =
      linePts +
      " L" +
      xs[n - 1].toFixed(2) +
      " " +
      h +
      " L" +
      xs[0].toFixed(2) +
      " " +
      h +
      " Z";
    var lastX = xs[n - 1].toFixed(2);
    var lastY = ys[n - 1].toFixed(2);
    return (
      '<svg class="card-spark" viewBox="0 0 ' +
      w +
      " " +
      h +
      '" preserveAspectRatio="none" aria-hidden="true">' +
      '<path class="spark-area" d="' +
      areaPts +
      '"></path>' +
      '<path class="spark-line" d="' +
      linePts +
      '"></path>' +
      '<circle class="spark-dot" cx="' +
      lastX +
      '" cy="' +
      lastY +
      '" r="2"></circle>' +
      "</svg>"
    );
  }

  function renderCoreCards(p) {
    var el = document.getElementById("coreCards");
    if (!el) return;

    var acc = (currentTeam().accent_color || "#002D62").trim();

    function card(meta, big, sparkSvg) {
      return (
        '<div class="card" style="border-left:3px solid ' +
        accentRgba(acc, 0.35) +
        ';"><div class="value">' +
        big +
        '</div><div class="meta">' +
        meta +
        "</div>" +
        (sparkSvg || "") +
        "</div>"
      );
    }

    var minSpark = buildSparkSvg(p.rows, "min", 10);
    var ptsSpark = buildSparkSvg(p.rows, "pts", 10);

    el.innerHTML =
      card(
        "Games played · season",
        p.games_played != null ? String(p.games_played) : "—"
      ) +
      card(
        "DNP / DNQ · season",
        p.dnp_count != null ? String(p.dnp_count) : "—"
      ) +
      card(
        "Avg minutes · when active",
        p.avg_min != null ? Number(p.avg_min).toFixed(1) : "—",
        minSpark
      ) +
      card(
        "Avg points · when active",
        p.avg_pts != null ? Number(p.avg_pts).toFixed(1) : "—",
        ptsSpark
      );
  }

  function renderAdvancedCards(p) {
    var el = document.getElementById("advancedCards");
    if (!el) return;

    var acc = (currentTeam().accent_color || "#002D62").trim();

    function advCard(label, inner) {
      return (
        '<div class="adv" style="border-left:3px solid ' +
        accentRgba(acc, 0.42) +
        ';"><div class="value">' +
        inner +
        '</div><div class="meta">' +
        label +
        "</div></div>"
      );
    }

    var sa = p.season_advanced || {};
    var fmtNum = function (x) {
      return x != null && x === x ? Number(x).toFixed(1) : "—";
    };

    el.innerHTML =
      advCard("True shooting · season", fmtNum(sa["TS%"]) + "%") +
      advCard("Usage · season", fmtNum(sa["USG%"]) + "%") +
      advCard("Net rating · season", fmtNum(sa["NET RTG"])) +
      advCard("BPM (+/-) proxy · season", fmtNum(sa["BPM"]));
  }

  function render() {
    var team = currentTeam();
    var p = playerByName(team, currentPlayer) || team.players[0];

    var nameEl = document.getElementById("playerName");
    var subEl = document.getElementById("playerSub");

    if (!p) {
      if (nameEl) nameEl.textContent = "";
      if (subEl) subEl.textContent = "";
      return;
    }

    currentPlayer = p.player;

    if (nameEl) nameEl.textContent = p.player;
    if (subEl)
      subEl.textContent =
        (team.abbr ? team.abbr.toUpperCase() + " · " : "") +
        team.name +
        " · season summary & logs";

    renderCoreCards(p);
    renderAdvancedCards(p);
    renderList(p);
    renderMinutes(p);
    renderAdvanced(p);
  }

  function buildMetricToggleButtons(container) {
    if (!container) return;
    container.innerHTML = "";
    for (var i = 0; i < metrics.length; i++) {
      var m = metrics[i];
      var b = document.createElement("button");
      b.type = "button";
      b.className = "toggle";
      b.setAttribute("data-metric-key", m[0]);
      b.textContent = m[1];
      b.addEventListener("click", function (ev) {
        var target = ev.currentTarget || ev.target;
        var mk = target.getAttribute("data-metric-key");
        metric = mk;
        syncToggleActive(container);
        render();
      });
      container.appendChild(b);
    }
    syncToggleActive(container);
  }

  function syncToggleActive(container) {
    if (!container) return;
    var kids = container.querySelectorAll(".toggle");
    for (var i = 0; i < kids.length; i++) {
      kids[i].classList.toggle(
        "active",
        kids[i].getAttribute("data-metric-key") === metric
      );
    }
  }

  function syncMetricTogglesActive() {
    syncToggleActive(document.getElementById("toggles"));
  }

  function init() {
    ensureCrosshairPlugin();

    syncThemeToggle();

    var themeBtn = document.getElementById("themeToggle");
    if (themeBtn) themeBtn.addEventListener("click", toggleTheme);

    populateTeamSelect();

    populatePlayerSelect();

    var ts = document.getElementById("teamSelect");
    if (ts) {
      ts.addEventListener("change", function () {
        currentTeamIdx = Number(ts.value);
        if (!(currentTeamIdx >= 0)) currentTeamIdx = 0;
        metric = "ts_pct_game";
        var tt = currentTeam();
        currentPlayer =
          tt.players && tt.players.length ? tt.players[0].player : null;
        populatePlayerSelect();
        syncMetricTogglesActive();
        applyTeamChrome();
        render();
      });
    }

    var ps = document.getElementById("playerSelect");
    if (ps)
      ps.addEventListener("change", function () {
        currentPlayer = ps.value || null;
        render();
      });

    buildMetricToggleButtons(document.getElementById("toggles"));

    window.addEventListener("resize", function () {
      if (minutesChart) minutesChart.resize();
      if (advancedChart) advancedChart.resize();
    });

    applyTeamChrome();
    render();
  }

  init();
})();
