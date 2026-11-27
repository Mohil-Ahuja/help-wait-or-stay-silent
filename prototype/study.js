/* Phase 6.3 - instrumentation for the three-condition within-subjects study.
 *
 * Each participant sees all three conditions as separate blocks. Block order is
 * assigned by a Latin-square-style rotation over the six permutations, indexed by
 * a counter kept in localStorage so consecutive sessions on the same machine
 * counterbalance automatically; the researcher can override it with ?order=N.
 *
 * Scenario order within a block is shuffled per participant with a seed derived
 * from the participant code, so it is reproducible but not confounded with
 * condition. Responses are exported as a CSV whose columns match the schema
 * expected by src/09_evaluation.py.
 */
'use strict';

const CONDITIONS = ['none', 'fixed', 'adaptive'];
const ORDERS = [
  ['none', 'fixed', 'adaptive'], ['none', 'adaptive', 'fixed'],
  ['fixed', 'none', 'adaptive'], ['fixed', 'adaptive', 'none'],
  ['adaptive', 'none', 'fixed'], ['adaptive', 'fixed', 'none'],
];
const TLX_ITEMS = [
  ['mental', 'Mental demand — how mentally demanding was it to follow?'],
  ['physical', 'Physical demand — how physically demanding was it?'],
  ['temporal', 'Temporal demand — how hurried or rushed did you feel?'],
  ['performance', 'Performance — how successful were you at judging the moments?'],
  ['effort', 'Effort — how hard did you have to work?'],
  ['frustration', 'Frustration — how irritated or annoyed were you?'],
];
const CSV_COLUMNS = ['participant_id', 'block_position', 'condition', 'scenario_id',
  'helpfulness', 'intrusiveness', 'timing_judgment', 'tlx_block_composite',
  'preference_rank', 'response_ms', 'condition_order'];

const el = (id) => document.getElementById(id);
const show = (id) => {
  document.querySelectorAll('.screen').forEach((s) => { s.hidden = true; });
  el(id).hidden = false;
  window.scrollTo(0, 0);
};

const state = {
  pid: '', order: [], blockIndex: 0, scenarioIndex: 0,
  scenarios: [], practice: false, responses: [], tlxByCondition: {},
  ratings: {}, shownAt: 0,
};

/* --------------------------------------------------------------- helpers */
function seededShuffle(arr, seed) {
  const a = arr.slice();
  let s = seed >>> 0;
  const rnd = () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; };
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(rnd() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}
const hash = (str) => {
  let h = 2166136261;
  for (let i = 0; i < str.length; i++) { h ^= str.charCodeAt(i); h = Math.imul(h, 16777619); }
  return h >>> 0;
};

function buildLikert(container) {
  const name = container.dataset.name;
  const opts = container.dataset.options
    ? container.dataset.options.split('|')
    : ['1', '2', '3', '4', '5', '6', '7'];
  container.innerHTML = opts.map((o) => {
    const id = `${name}_${o}`;
    const text = o.replace(/_/g, ' ');
    return `<input type="radio" name="${name}" id="${id}" value="${o}">`
         + `<label for="${id}">${text}</label>`;
  }).join('');
  container.addEventListener('change', (e) => {
    state.ratings[name] = e.target.value;
    el('btn-next').disabled = !(state.ratings.helpfulness
      && state.ratings.intrusiveness && state.ratings.timing_judgment);
  });
}

function clearRatings() {
  state.ratings = {};
  document.querySelectorAll('#rating-card input[type=radio]').forEach((r) => { r.checked = false; });
  el('btn-next').disabled = true;
}

/* -------------------------------------------------------------- playback */
function resetAssistant(condition) {
  el('cue').hidden = true;
  el('overlay').hidden = true;
  el('status-dot').className = 'status-dot';
  el('status-text').textContent = condition === 'none'
    ? 'Assistant inactive' : 'Worker progressing normally';
}

function fireEvent(ev, condition) {
  if (condition === 'none') return;
  const isFixed = condition === 'fixed';
  const action = isFixed ? 'cue' : ev.action;
  if (action === 'silent') {
    el('status-dot').className = 'status-dot';
    el('status-text').textContent = 'Possible difficulty — holding back';
    return;
  }
  const kind = action === 'guidance' ? 'guidance' : 'cue';
  const text = isFixed ? (state.current.fixed_cue_text || 'Check the current step.')
                       : ev.cue_text;
  el('status-dot').className = `status-dot ${kind === 'guidance' ? 'high' : 'med'}`;
  el('status-text').textContent = kind === 'guidance'
    ? 'Guidance recommended' : 'Possible difficulty — subtle cue';
  el('cue').hidden = false;
  el('cue').className = `cue ${kind}`;
  el('cue-kind').textContent = kind === 'guidance' ? 'Active guidance' : 'Subtle cue';
  el('cue-text').textContent = text;
  el('overlay').hidden = false;
  el('overlay').className = `overlay ${kind}`;
  el('overlay-kind').textContent = kind === 'guidance' ? 'Guidance' : 'Hint';
  el('overlay-text').textContent = text;
  setTimeout(() => { el('overlay').hidden = true; }, 4200);
}

function playScenario(scenario, condition) {
  state.current = scenario;
  const v = el('video');
  const fired = new Set();
  resetAssistant(condition);
  el('rating-card').hidden = true;
  el('caption').textContent = 'Watch the clip. You will rate it when it ends.';
  v.src = scenario.video_path;
  v.load();

  v.ontimeupdate = () => {
    scenario.anomaly_events.forEach((ev, i) => {
      if (!fired.has(i) && v.currentTime >= ev.clip_time_s) { fired.add(i); fireEvent(ev, condition); }
    });
  };
  v.onended = () => {
    el('rating-card').hidden = false;
    el('caption').textContent = '';
    state.shownAt = performance.now();
    el('rating-card').scrollIntoView({ behavior: 'smooth' });
  };
  v.play().catch(() => { el('caption').textContent = 'Press play to start the clip.'; });
}

/* ------------------------------------------------------------ study flow */
function currentCondition() { return state.order[state.blockIndex]; }

function advance() {
  if (state.practice) {
    state.practice = false;
    state.blockIndex = 0; state.scenarioIndex = 0;
    startBlock();
    return;
  }
  state.scenarioIndex += 1;
  if (state.scenarioIndex < state.scenarios.length) { showScenario(); return; }
  showTlx();
}

function showScenario() {
  const cond = currentCondition();
  const sc = state.scenarios[state.scenarioIndex];
  el('phase-pill').textContent = `block ${state.blockIndex + 1} of 3`;
  el('progress').textContent =
    `Block ${state.blockIndex + 1} of 3 · clip ${state.scenarioIndex + 1} of ${state.scenarios.length}`;
  clearRatings();
  show('screen-block');
  playScenario(sc, cond);
}

function startBlock() {
  state.scenarios = seededShuffle(state.allScenarios, hash(state.pid) + state.blockIndex);
  state.scenarioIndex = 0;
  showScenario();
}

function recordRating() {
  const sc = state.scenarios[state.scenarioIndex];
  state.responses.push({
    participant_id: state.pid,
    block_position: state.blockIndex + 1,
    condition: currentCondition(),
    scenario_id: sc.scenario_id,
    helpfulness: state.ratings.helpfulness,
    intrusiveness: state.ratings.intrusiveness,
    timing_judgment: state.ratings.timing_judgment,
    tlx_block_composite: '',
    preference_rank: '',
    response_ms: Math.round(performance.now() - state.shownAt),
    condition_order: state.order.join('>'),
  });
}

function showTlx() {
  el('tlx-questions').innerHTML = TLX_ITEMS.map(([k, label]) => `
    <div class="q">
      <span class="qlabel">${label}</span>
      <input type="number" id="tlx_${k}" min="0" max="100" step="5" value="50"
             style="width:110px"> <span class="progress">0–100</span>
    </div>`).join('');
  el('phase-pill').textContent = 'workload';
  show('screen-tlx');
}

function finishTlx() {
  const vals = TLX_ITEMS.map(([k]) => {
    const raw = Number(el(`tlx_${k}`).value);
    return k === 'performance' ? 100 - raw : raw;   // reverse-scored, as in RTLX
  });
  const composite = vals.reduce((a, b) => a + b, 0) / vals.length;
  const cond = currentCondition();
  state.tlxByCondition[cond] = composite;
  state.responses.filter((r) => r.condition === cond)
    .forEach((r) => { r.tlx_block_composite = composite.toFixed(1); });

  state.blockIndex += 1;
  if (state.blockIndex < state.order.length) { startBlock(); return; }
  showRanking();
}

function showRanking() {
  el('rank-rows').innerHTML = state.order.map((c, i) => `
    <div class="rank-row">
      <span style="min-width:230px">Version ${i + 1} (${
        c === 'none' ? 'no assistant' : c === 'fixed' ? 'always the same cue' : 'adaptive cues'})</span>
      <select data-cond="${c}">
        <option value="">rank…</option><option>1</option><option>2</option><option>3</option>
      </select>
    </div>`).join('');
  el('rank-rows').addEventListener('change', () => {
    const sels = [...el('rank-rows').querySelectorAll('select')];
    const vals = sels.map((s) => s.value).filter(Boolean);
    const ok = vals.length === 3 && new Set(vals).size === 3;
    el('rank-warning').textContent = vals.length === 3 && !ok ? 'Use each rank once.' : '';
    el('btn-rank').disabled = !ok;
  });
  el('phase-pill').textContent = 'preference';
  show('screen-rank');
}

function finishRanking() {
  el('rank-rows').querySelectorAll('select').forEach((s) => {
    state.responses.filter((r) => r.condition === s.dataset.cond)
      .forEach((r) => { r.preference_rank = s.value; });
  });
  el('phase-pill').textContent = 'done';
  show('screen-done');
}

function exportCsv() {
  const esc = (v) => {
    const s = String(v ?? '');
    return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  const lines = [CSV_COLUMNS.join(',')];
  state.responses.forEach((r) => lines.push(CSV_COLUMNS.map((c) => esc(r[c])).join(',')));
  const blob = new Blob([lines.join('\n')], { type: 'text/csv' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `responses_${state.pid}.csv`;
  document.body.appendChild(a); a.click(); a.remove();
  el('export-note').textContent =
    `Exported ${state.responses.length} rows. Append them to data/human_study/responses.csv.`;
}

/* ------------------------------------------------------------------ boot */
async function boot() {
  document.querySelectorAll('.likert').forEach(buildLikert);

  const index = await (await fetch('scenarios/index.json')).json();
  state.allScenarios = [];
  for (const name of index.scenarios) {
    state.allScenarios.push(await (await fetch(`scenarios/${name}`)).json());
  }

  const params = new URLSearchParams(location.search);
  let n = params.has('order') ? Number(params.get('order'))
                              : Number(localStorage.getItem('study_order_counter') || 0);
  state.order = ORDERS[((n % ORDERS.length) + ORDERS.length) % ORDERS.length];

  el('consent-box').addEventListener('change', () => {
    el('btn-consent').disabled = !(el('consent-box').checked && el('pid').value.trim());
  });
  el('pid').addEventListener('input', () => {
    el('btn-consent').disabled = !(el('consent-box').checked && el('pid').value.trim());
  });
  el('btn-consent').addEventListener('click', () => {
    state.pid = el('pid').value.trim();
    localStorage.setItem('study_order_counter', String(n + 1));
    el('phase-pill').textContent = 'practice';
    show('screen-practice');
  });
  el('btn-practice').addEventListener('click', () => {
    state.practice = true;
    state.scenarios = [state.allScenarios[0]];
    state.scenarioIndex = 0;
    el('progress').textContent = 'Practice clip (not analysed)';
    clearRatings();
    show('screen-block');
    playScenario(state.allScenarios[0], 'adaptive');
  });
  el('btn-next').addEventListener('click', () => {
    if (!state.practice) recordRating();
    advance();
  });
  el('btn-tlx').addEventListener('click', finishTlx);
  el('btn-rank').addEventListener('click', finishRanking);
  el('btn-export').addEventListener('click', exportCsv);
}

boot().catch(() => {
  el('screen-consent').insertAdjacentHTML('beforeend',
    '<div class="card"><p>Could not load the scenarios. Run '
    + '<code>python src/build_prototype.py</code>, then serve this folder over '
    + 'http (<code>python serve.py</code>) — file:// URLs block fetch.</p></div>');
});
