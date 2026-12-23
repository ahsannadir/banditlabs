/* BanditLabs — drifting-arm experiment controller. */
(function () {
  'use strict';

  const BL = window.BL;
  const Charts = window.BLCharts;

  const el = {
    form: BL.q('#driftForm'),
    envButtons: BL.qsa('#driftEnvSeg button'),
    envHelp: BL.q('#driftEnvHelp'),
    horizonButtons: BL.qsa('#driftHorizonSeg button'),
    runs: BL.q('#driftRuns'),
    seed: BL.q('#driftSeed'),
    sigma: BL.q('#driftSigma'),
    epsilon: BL.q('#driftEpsilon'),
    alpha: BL.q('#driftAlpha'),
    run: BL.q('#driftRun'),
    runLabel: BL.q('#driftRunLabel'),
    reset: BL.q('#driftReset'),
    loading: BL.q('#driftLoading'),
    loadingText: BL.q('#driftLoadingText'),
    runMeta: BL.q('#driftRunMeta'),
    runtime: BL.q('#driftRuntime'),
    insight: BL.q('#driftInsight'),
    sampleOpt: BL.q('#driftSampleOpt'),
    constantOpt: BL.q('#driftConstantOpt'),
    deltaOpt: BL.q('#driftDeltaOpt'),
    deltaReward: BL.q('#driftDeltaReward'),
    tableBody: BL.q('#driftTableBody'),
    legendReward: BL.q('#legendDriftReward'),
    legendOptimal: BL.q('#legendDriftOptimal'),
    legendRegret: BL.q('#legendDriftRegret'),
    chartReward: BL.q('#driftChartReward'),
    chartOptimal: BL.q('#driftChartOptimal'),
    chartPath: BL.q('#driftChartPath'),
    chartRegret: BL.q('#driftChartRegret'),
    pathNote: BL.q('#driftPathNote'),
    footnote: BL.q('#driftFootnote')
  };

  const state = { env: 'normal', steps: 5000, loading: false, requestId: 0 };

  function makeLineChart(canvas, options) {
    return new Charts.LineChart(canvas, Object.assign({
      tipTitle: 'Pull',
      xTickFormat: function (v) { return BL.fmtInt(v); },
      emptyText: 'Run the drift experiment to draw this figure.'
    }, options));
  }

  const chartReward = makeLineChart(el.chartReward, {
    tipFormat: function (v) { return BL.fmt(v, 3); },
    yTickFormat: function (v) { return BL.fmt(v, 2); }
  });
  const chartOptimal = makeLineChart(el.chartOptimal, {
    tipFormat: function (v) { return BL.fmt(v, 1) + '%'; },
    yTickFormat: function (v) { return v.toFixed(0) + '%'; },
    yMin: 0,
    yMax: 100
  });
  const chartPath = makeLineChart(el.chartPath, {
    tipFormat: function (v) { return BL.fmtSigned(v, 2); },
    yTickFormat: function (v) { return BL.fmt(v, 2); },
    tipLimit: 5,
    emptyText: 'Run the experiment to see one drifting testbed.'
  });
  const chartRegret = makeLineChart(el.chartRegret, {
    tipFormat: function (v) { return BL.fmt(v, 2); },
    yTickFormat: function (v) { return BL.fmt(v, Math.abs(v) >= 100 ? 0 : 1); },
    yMin: 0
  });

  function setEnv(env) {
    state.env = env;
    el.envButtons.forEach(function (button) {
      const active = button.dataset.env === env;
      button.classList.toggle('is-active', active);
      button.setAttribute('aria-pressed', String(active));
    });
    el.envHelp.textContent = env === 'bernoulli'
      ? 'Start at 0.5. After each pull: p ← clip(p + N(0, σ²), 0.02, 0.98). Reward ~ Bernoulli(p).'
      : 'Start at 0. After each pull: q* ← q* + N(0, σ²). Reward: q* + N(0, 1).';
  }

  function setHorizon(steps) {
    state.steps = steps;
    el.horizonButtons.forEach(function (button) {
      const active = Number(button.dataset.steps) === steps;
      button.classList.toggle('is-active', active);
      button.setAttribute('aria-pressed', String(active));
    });
  }

  function setLoading(loading, text) {
    state.loading = Boolean(loading);
    BL.setLoading(el.run, loading, el.runLabel, 'Running…', 'Run drift experiment');
    el.reset.disabled = Boolean(loading);
    el.loading.hidden = !loading;
    if (text) el.loadingText.textContent = text;
  }

  function readNumber(input, lo, hi, label, integer) {
    const raw = String(input.value).trim();
    const value = Number(raw);
    const valid = raw !== '' && isFinite(value) && value >= lo && value <= hi && (!integer || Number.isInteger(value));
    if (!valid) {
      BL.toast(label + ' must be ' + (integer ? 'a whole number' : 'a number') + ' from ' + lo + ' to ' + hi + '.', 'error');
      input.focus();
      return null;
    }
    return value;
  }

  function buildConfig() {
    const runs = readNumber(el.runs, 10, 1000, 'Runs', true);
    if (runs === null) return null;
    const seed = readNumber(el.seed, 0, 4294967295, 'Seed', true);
    if (seed === null) return null;
    const alpha = readNumber(el.alpha, 0.01, 0.5, 'α', false);
    if (alpha === null) return null;
    return {
      environment: state.env,
      steps: state.steps,
      runs: runs,
      seed: seed,
      drift_std: Number(el.sigma.value),
      epsilon: Number(el.epsilon.value),
      alpha: alpha
    };
  }

  function renderResults(result) {
    const cfg = result.config;
    const results = result.results;
    const entries = results.map(function (row, index) { return { row: row, index: index }; });
    const envLabel = cfg.environment === 'bernoulli' ? 'Bernoulli rewards' : 'Normal rewards';
    el.runMeta.textContent = [
      'Seed ' + cfg.seed,
      '10 drifting arms',
      BL.fmtInt(cfg.steps) + ' pulls',
      BL.fmtInt(cfg.runs) + ' runs',
      'σ ' + cfg.drift_std.toFixed(3),
      envLabel,
      'ε ' + cfg.epsilon.toFixed(2),
      'α ' + cfg.alpha.toFixed(2)
    ].join(' · ');
    el.runtime.textContent = result.runtime_ms >= 1000
      ? (result.runtime_ms / 1000).toFixed(2) + ' s'
      : Math.round(result.runtime_ms) + ' ms';
    el.insight.textContent = result.insight;

    const tracking = result.tracking;
    el.sampleOpt.textContent = BL.fmt(tracking.sample_final_optimal, 1) + '%';
    el.constantOpt.textContent = BL.fmt(tracking.constant_final_optimal, 1) + '%';
    el.deltaOpt.textContent = BL.fmtSigned(tracking.delta_optimal, 1) + ' pts';
    el.deltaReward.textContent = BL.fmtSigned(tracking.delta_reward, 3) + ' reward / pull';

    BL.renderScoreboard(el.tableBody, results);

    const legendItems = entries.map(function (entry) { return { name: entry.row.label, style: entry.index }; });
    Charts.renderLegend(el.legendReward, legendItems);
    Charts.renderLegend(el.legendOptimal, legendItems);
    Charts.renderLegend(el.legendRegret, legendItems);

    chartReward.setData({
      x: result.x,
      series: entries.map(function (entry) {
        return { name: entry.row.label, values: entry.row.series.avg_reward, style: entry.index };
      })
    });
    chartOptimal.setData({
      x: result.x,
      series: entries.map(function (entry) {
        return { name: entry.row.label, values: entry.row.series.optimal_pct, style: entry.index };
      })
    });
    chartRegret.setData({
      x: result.regret_x,
      series: entries.map(function (entry) {
        return { name: entry.row.label, values: [0].concat(entry.row.series.regret), style: entry.index };
      })
    });

    const path = result.path;
    if (path) {
      chartPath.setData({
        x: path.x,
        series: path.arms.map(function (arm) {
          return arm.is_final_best
            ? { name: arm.label + ' · highest at end', values: arm.values, color: '#103DFF', width: 2.4, dash: [], style: 0 }
            : { name: arm.label, values: arm.values, color: '#B9B5AD', width: 1.1, dash: [], style: 0 };
        })
      });
      el.pathNote.textContent = 'Run 01 · A' + String(path.final_best_arm + 1).padStart(2, '0') + ' ends highest';
    }

    el.footnote.textContent = 'Each line is the mean across ' + BL.fmtInt(cfg.runs) + ' independent runs' +
      (cfg.environment === 'bernoulli' ? ' with drifting Bernoulli arms' : ' with normally distributed drifting arms') +
      '. True means start equal and move after every pull. Constant-step rules use α = ' + cfg.alpha.toFixed(2) +
      ' and ε-greedy uses ε = ' + cfg.epsilon.toFixed(2) + '. Average reward and optimal rate use a trailing ' +
      cfg.smoothing_window + '-pull mean; cumulative regret is averaged per run. Late-window columns cover the last ' +
      BL.fmtInt(cfg.window) + ' pulls.';
  }

  async function runExperiment() {
    if (state.loading) return;
    const config = buildConfig();
    if (!config) return;
    state.requestId += 1;
    const requestId = state.requestId;
    setLoading(true, 'Simulating ' + BL.fmtInt(config.runs) + ' runs × ' + BL.fmtInt(config.steps) +
      ' pulls across five drifting-arm rules…');
    try {
      const result = await BL.postJSON('/api/drift/run', config);
      if (requestId !== state.requestId) return;
      renderResults(result);
    } catch (error) {
      if (requestId !== state.requestId) return;
      BL.toast(error.message, 'error');
    } finally {
      if (requestId === state.requestId) setLoading(false);
    }
  }

  function resetDefaults() {
    setEnv('normal');
    setHorizon(5000);
    el.runs.value = '100';
    el.seed.value = '7';
    el.sigma.value = '0.01';
    el.epsilon.value = '0.1';
    el.alpha.value = '0.1';
    BL.qsa('input[type="range"]', el.form).forEach(BL.syncRange);
    runExperiment();
  }

  // ---------- Events ----------
  el.form.addEventListener('submit', function (event) {
    event.preventDefault();
    runExperiment();
  });

  el.reset.addEventListener('click', resetDefaults);

  el.envButtons.forEach(function (button) {
    button.addEventListener('click', function () {
      if (state.env !== button.dataset.env) setEnv(button.dataset.env);
    });
  });

  el.horizonButtons.forEach(function (button) {
    button.addEventListener('click', function () {
      setHorizon(Number(button.dataset.steps));
    });
  });

  setEnv('normal');
  setHorizon(5000);
  runExperiment();
})();
