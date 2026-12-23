'use strict';

const TOKEN = document.querySelector('meta[name=token]').content;
const TYPES = {
  single_fact: ['Direct questions', 'One precise question, one fact.'],
  situation: ['Situations', 'Someone describes a problem and does not know the solution exists.'],
  multi_hop: ['Two facts needed', 'The answer combines two passages. Rare in small collections.'],
  comparison: ['Comparisons', 'How two things differ on one point.'],
};
const ONE = { single_fact: 'Direct question', situation: 'Situation', multi_hop: 'Two facts needed', comparison: 'Comparison' };
const REASONS = ['Too vague', 'Nobody would ask this', 'Talks about the document', 'Answer is wrong', 'Too easy'];
const TARGETS = {
  langfuse: ['Langfuse', 'Sending again updates the same items instead of adding copies.'],
  jsonl: ['JSONL file', 'The complete format. Every other destination is made from it.'],
  deepeval: ['DeepEval', 'A JSON file for add_goldens_from_json_file.'],
  ragas: ['Ragas', 'One row per question. Your application adds the response and the retrieved contexts.'],
};
const CALLS_PER_QUESTION = 8; // measured on real runs

let state = null; // what the server knows
const view = {
  filter: 'all', current: null, rejecting: false, target: 'langfuse', name: null,
  inspected: null, inspectError: '', collections: [], models: [], busy: '', error: '',
  difficulty: null, wanted: 10, exported: '',
};

// ---- helpers

function h(tag, props, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props || {})) {
    if (value === undefined || value === null || value === false) continue;
    if (key.startsWith('on')) node.addEventListener(key.slice(2), value);
    else if (key in node && key !== 'list') node[key] = value;
    else node.setAttribute(key, value === true ? '' : value);
  }
  node.append(...children.flat(3).filter((c) => c !== null && c !== undefined && c !== false && c !== ''));
  return node;
}

async function api(name, body, headers) {
  const raw = body instanceof Blob;
  const response = await fetch('/api/' + name, {
    method: 'POST',
    headers: { 'X-Token': TOKEN, ...headers },
    body: raw ? body : JSON.stringify(body || {}),
  }).catch(() => null);
  if (!response) throw new Error('The program is not running any more. Start it again in your terminal.');
  const reply = await response.json();
  if (!response.ok) throw new Error(reply.error);
  return reply;
}

let toastTimer;
function toast(text, action, run) {
  const box = document.getElementById('toast');
  box.replaceChildren(h('span', {}, text), action ? h('button', { type: 'button', onclick: () => { box.hidden = true; run(); } }, action) : '');
  box.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { box.hidden = true; }, action ? 12000 : 5000);
}

const attempt = (run) => async (...args) => {
  try { return await run(...args); } catch (error) { toast(error.message); return undefined; }
};
const plural = (n, word) => `${n.toLocaleString('en')} ${word}${n === 1 ? '' : 's'}`;
const status = (g) => g.metadata.review || 'todo';
const usable = () => state.goldens.filter((g) => status(g) !== 'rejected');
const running = () => state.job.state === 'running';
const route = () => location.hash.slice(1) || (state.goldens.length ? 'review' : 'setup');
const isLocal = (url) => /^https?:\/\/(localhost|127\.|\[::1\])/.test(url);

function where(url) {
  if (isLocal(url)) return 'This computer only';
  try { return new URL(url).host; } catch { return url || 'nowhere yet'; }
}

// ---- screens

const SCREENS = { setup: setupScreen, review: reviewScreen, export: exportScreen };

function render() {
  const name = SCREENS[route()] ? route() : 'setup';
  for (const link of document.querySelectorAll('.top nav a')) {
    if (link.hash === '#' + name) link.setAttribute('aria-current', 'step');
    else link.removeAttribute('aria-current');
  }
  document.getElementById('screen').replaceChildren(...[SCREENS[name]()].flat());
  for (const area of document.querySelectorAll('textarea.edit')) fit(area);
  document.querySelector('.pips [aria-current=true]')?.scrollIntoView({ block: 'nearest' });
}

function fit(area) {
  area.style.height = 'auto';
  area.style.height = area.scrollHeight + 'px';
}

// A part of the page is swapped only between two gestures: a swap during a click would
// swallow it, and a swap before Tab has moved would lose the focus.
const waiting = new Map();
let pressed = false;

function replace(id, node) {
  waiting.set(id, node);
  setTimeout(swap);
}

function swap() {
  if (pressed) return;
  for (const [id, node] of waiting) {
    const old = document.getElementById(id);
    if (old) swapOne(old, node);
  }
  waiting.clear();
}

function swapOne(old, node) {
  const parts = (root, tags) => [...root.querySelectorAll(tags)];
  const controls = 'input, select, textarea, button, summary';
  const at = parts(old, controls).indexOf(document.activeElement);
  const open = parts(old, 'details').map((d) => d.open);
  const details = parts(node, 'details');
  if (details.length === open.length) details.forEach((d, i) => { d.open ||= open[i]; });
  const typed = document.activeElement;
  old.replaceWith(node);
  const fresh = at < 0 ? null : parts(node, controls)[at];
  if (!fresh || fresh.tagName !== typed.tagName || fresh.type !== typed.type) return;
  if (typed.matches('textarea, input:not([type=checkbox], [type=file])') && fresh.value !== typed.value) {
    fresh.value = typed.value; // still being typed: saved when the person leaves the field
    fresh.addEventListener('blur', () => fresh.dispatchEvent(new Event('change')), { once: true });
  }
  fresh.focus({ preventScroll: true });
}

document.addEventListener('pointerdown', () => { pressed = true; }, true);
for (const end of ['pointerup', 'pointercancel']) {
  document.addEventListener(end, () => { pressed = false; setTimeout(swap); }, true);
}

function howMany(changed = () => {}) {
  return h('input', { type: 'number', min: 1, max: 2000, value: view.wanted,
    oninput: (e) => { view.wanted = Math.max(1, Math.min(2000, Math.round(Number(e.target.value)) || 1)); changed(); },
    onchange: (e) => { e.target.value = view.wanted; } });
}

// ---- 1. Set up

let saving = Promise.resolve();
function save(changes) {
  Object.assign(state.settings, changes);
  replace('plan', plan());
  saving = saving.then(() => api('settings', { settings: changes })).then((reply) => {
    state.keys = reply.keys;
    replace('plan', plan());
  }).catch((error) => toast(error.message));
  return saving;
}

function field(label, props, hint) {
  const input = props.rows ? h('textarea', props) : h('input', { type: 'text', ...props });
  return h('label', { className: 'field' }, label, input, hint ? h('span', { className: 'soft small' }, hint) : '');
}

function setupScreen() {
  return h('div', { className: 'columns' },
    h('main', { className: 'setup' },
      h('h1', {}, 'Turn your chunks into questions with proof'),
      sourceSection(), typesSection(), peopleSection()),
    plan());
}

function sourceSection() {
  const source = state.settings.source;
  const change = async (changes, look = true) => {
    view.inspected = null;
    view.inspectError = '';
    // a condition belongs to one collection or file
    const other = ['kind', 'qdrant', 'collection', 'path'].some((name) => name in changes);
    save({ source: { ...state.settings.source, ...(other ? { where: null } : {}), ...changes } });
    replace('source', sourceSection());
    if (look) await inspect();
  };
  const kinds = { qdrant: 'Qdrant', file: 'A file of chunks', sample: 'Try the sample' };
  let body;
  if (source.kind === 'qdrant') {
    body = h('div', { className: 'grid' },
      field('Qdrant address', { type: 'url', value: source.qdrant, onchange: (e) => { view.collections = []; change({ qdrant: e.target.value.trim(), collection: '' }, false); loadCollections(); } }, 'Read only. An API key is taken from QDRANT_API_KEY.'),
      h('label', { className: 'field' }, 'Collection',
        h('select', { onchange: (e) => change({ collection: e.target.value }) },
          h('option', { value: '' }, view.collections.length ? 'Choose a collection' : 'Connect first'),
          [...new Set([...view.collections, source.collection].filter(Boolean))].map((name) => h('option', { value: name, selected: name === source.collection }, name)))));
  } else if (source.kind === 'file') {
    body = h('div', { className: 'stack' },
      h('label', { className: 'field' }, 'A .json or .jsonl file, one object per chunk',
        h('input', { type: 'file', accept: '.json,.jsonl,.ndjson', onchange: attempt(async (e) => {
          const file = e.target.files[0];
          if (!file) return;
          const { path } = await api('upload', file, { 'X-Filename': encodeURIComponent(file.name) });
          await change({ path });
        }) })),
      source.path ? h('p', { className: 'soft' }, 'Using ', source.path) : '');
  } else {
    body = h('p', { className: 'soft' }, 'The documentation of ChunkFlow, in a few chunks. Enough to see what the questions look like. You still need a model.');
  }
  return h('section', { id: 'source', className: 'stack' },
    h('h2', {}, 'Where are your chunks?'),
    h('div', { className: 'row', role: 'group', 'aria-label': 'Source' },
      Object.entries(kinds).map(([kind, label]) => h('button', { type: 'button', 'aria-pressed': String(kind === source.kind), onclick: () => { change({ kind }, kind !== 'qdrant' || source.collection); if (kind === 'qdrant') loadCollections(); } }, label))),
    body, inspectedPart(change));
}

function inspectedPart(change) {
  const source = state.settings.source;
  const found = view.inspected;
  const part = h('div', { id: 'inspected', className: 'stack' });
  if (view.inspectError) part.append(h('p', { className: 'error', role: 'alert' }, view.inspectError));
  if (view.busy === 'inspect') part.append(h('p', { className: 'soft' }, 'Reading your chunks'));
  if (found) {
    const kept = found.fields.where.map(([k, v]) => (v === null ? `there is no ${k}` : `${k} = ${v}`)).join(', ');
    const parents = found.fields.parents;
    part.append(
      h('p', { className: 'soft' }, `${plural(found.count, 'chunk')} from ${plural(found.sources, 'file')}. Text is read from `, h('b', {}, found.fields.text),
        ', file name from ', h('b', {}, found.fields.source || 'nothing'), kept ? `. Only where ${kept}.` : '.'),
      parents ? h('div', { className: 'advice', role: 'status' },
        h('p', {}, h('b', {}, 'Parents and children seem to be read together.'), ' The same text would be used twice, and small children make poor questions.'),
        h('div', { className: 'row' },
          h('button', { type: 'button', onclick: () => change({ where: [parents] }) }, 'Keep only the parents'),
          h('button', { type: 'button', onclick: () => change({ all_chunks: true }) }, 'Keep everything'))) : '',
      h('details', {}, h('summary', {}, 'See one chunk'),
        h('p', { className: 'soft small' }, `${found.example.source} > ${found.example.section}`),
        h('div', { className: 'extract' }, found.example.text),
        h('p', { className: 'soft small' }, 'If code or tables are missing here, they will be missing from the answers too.')));
  }
  if (source.kind !== 'sample' && (found || view.inspectError)) {
    part.append(h('details', { open: Boolean(view.inspectError) && !found }, h('summary', {}, 'Change fields'),
      h('div', { className: 'grid' },
        ['text', 'source', 'section'].map((name) => field({ text: 'Text', source: 'File name', section: 'Section' }[name], { value: source[name + '_field'] || '', placeholder: found?.fields[name] || 'detected', onchange: (e) => change({ [name + '_field']: e.target.value.trim() }) }))),
      h('label', { className: 'check' }, h('input', { type: 'checkbox', checked: Boolean(source.all_chunks), onchange: (e) => change({ all_chunks: e.target.checked }) }),
        h('span', {}, 'Use every chunk', h('br'), h('span', { className: 'soft' }, 'By default, only the parents of a parent/child collection: they are what your retriever returns.')))));
  }
  return part;
}

async function inspect() {
  await saving;
  const source = state.settings.source;
  if ((source.kind === 'qdrant' && !source.collection) || (source.kind === 'file' && !source.path)) return;
  view.busy = 'inspect';
  view.inspectError = '';
  replace('source', sourceSection());
  try { view.inspected = await api('inspect'); } catch (error) { view.inspected = null; view.inspectError = error.message; }
  view.busy = '';
  replace('source', sourceSection());
  replace('plan', plan());
}

async function loadCollections() {
  const url = state.settings.source.qdrant;
  if (!url) return;
  try {
    view.collections = (await api('collections', { url })).collections;
    view.inspectError = view.collections.length ? '' : 'This Qdrant has no collection yet.';
  } catch (error) { view.collections = []; view.inspectError = error.message; }
  if (state.settings.source.kind === 'qdrant') replace('source', sourceSection());
}

function typesSection() {
  const toggle = (name, on) => {
    const types = Object.keys(TYPES).filter((t) => (t === name ? on : state.settings.types.includes(t)));
    save({ types });
  };
  return h('section', { className: 'stack' },
    h('h2', {}, 'Which questions do you want?'),
    h('p', { className: 'soft' }, 'The same questions test your search (recall@k, hit@k, MRR) and your answers (correctness, faithfulness, relevancy). Agent routes are not supported yet.'),
    h('div', {}, Object.entries(TYPES).map(([name, [label, text]]) => h('label', { className: 'check' },
      h('input', { type: 'checkbox', checked: state.settings.types.includes(name), onchange: (e) => toggle(name, e.target.checked) }),
      h('span', {}, h('b', {}, label), h('br'), h('span', { className: 'soft' }, text))))));
}

function peopleSection() {
  const { about, personas, language } = state.settings;
  return h('section', { id: 'people', className: 'stack' },
    h('h2', {}, 'Who asks the questions?'),
    h('p', { className: 'soft' }, 'This is what makes questions sound like your users. Describe people with a need, not "a user".'),
    h('div', { className: 'row' }, h('button', { type: 'button', disabled: view.busy === 'suggest', onclick: attempt(suggest) }, view.busy === 'suggest' ? 'Reading a few chunks' : 'Suggest from my chunks'),
      h('span', { className: 'soft small' }, 'One model call. Then edit freely.')),
    field('What the documents cover', { value: about, placeholder: 'Maintenance manuals of industrial pumps', onchange: (e) => save({ about: e.target.value.trim() }) }),
    field('People, one per line', { rows: 4, value: personas.join('\n'), placeholder: 'A technician facing a leak on site\nA planner preparing a shutdown', onchange: (e) => save({ personas: e.target.value.split('\n').map((p) => p.trim()).filter(Boolean) }) }),
    field('Language of the questions', { value: language, onchange: (e) => save({ language: e.target.value.trim() || 'English' }) }, 'The language of your users, even if the documents are in another one.'));
}

async function suggest() {
  view.busy = 'suggest';
  replace('people', peopleSection());
  try {
    await saving;
    await save(await api('suggest'));
  } finally {
    view.busy = '';
    replace('people', peopleSection());
  }
}

function modelFields(role, hint) {
  const model = state.settings[role];
  const change = (changes) => save({ [role]: { ...state.settings[role], ...changes } });
  return [
    field('Server address', { type: 'url', value: model.base_url, placeholder: role === 'judge' ? 'same as above' : '', onchange: async (e) => { await change({ base_url: e.target.value.trim() }); if (role === 'model') loadModels(); } }, hint),
    field('Model', { value: model.name, list: role === 'model' ? 'models' : null, autocomplete: 'off', placeholder: role === 'judge' ? 'same as above' : 'exact name', onchange: (e) => change({ name: e.target.value.trim() }) }),
    field('Variable holding the API key', { value: model.key_env, autocomplete: 'off', placeholder: 'none', onchange: async (e) => { await change({ key_env: e.target.value.trim() }); if (role === 'model') loadModels(); } },
      model.key_env ? (state.keys[model.key_env] ? 'Found in your environment.' : 'Not found. Start with: uv run --env-file .env golden-factory ui') : 'Its name, never the key itself.'),
  ];
}

async function loadModels() {
  const { base_url, key_env } = state.settings.model;
  view.models = [];
  if (base_url) {
    try { view.models = (await api('models', { base_url, key_env })).models; } catch { /* optional help */ }
  }
  replace('plan', plan());
}

function command() {
  const s = state.settings;
  const quote = (text) => (/^[\w./:=@-]+$/.test(text) ? text : `'${text.replaceAll("'", "'\\''")}'`);
  const source = { qdrant: `--qdrant ${quote(s.source.qdrant)} --collection ${quote(s.source.collection || '...')}`, file: `--chunks ${quote(s.source.path || '...')}` }[s.source.kind];
  if (!source) return '';
  return ['golden-factory build', source, `--about ${quote(s.about || '...')}`, ...s.personas.map((p) => `--persona ${quote(p)}`),
    `--language ${quote(s.language)} --model ${quote(s.model.name || '...')}`, isLocal(s.model.base_url) && s.model.base_url.includes(':11434/v1') ? '' : `--base-url ${quote(s.model.base_url)}`,
    s.model.key_env ? `--api-key-env ${quote(s.model.key_env)}` : '', `-n ${view.wanted}`].filter(Boolean).join(' \\\n  ');
}

function missingSettings() {
  const s = state.settings;
  if (s.source.kind !== 'sample' && !view.inspected) return 'Choose your chunks first.';
  if (!s.types.length) return 'Choose at least one kind of question.';
  if (!s.about || !s.personas.length) return 'Say who asks the questions, and about what.';
  if (!s.model.name) return 'Choose a model.';
  return '';
}

function plan() {
  const s = state.settings;
  const n = state.goldens.length;
  const missing = missingSettings();
  const servers = [...new Set([s.model.base_url, s.judge.base_url || s.model.base_url].map(where))];
  const calls = h('dd');
  const go = h('button', { type: 'button', className: 'go', disabled: Boolean(missing), onclick: attempt(() => build(view.wanted)) });
  const terminal = h('code', { className: 'code' });
  const count = () => { // updated in place, so that the number keeps the focus
    calls.textContent = `About ${(view.wanted * CALLS_PER_QUESTION).toLocaleString('en')} model calls`;
    go.textContent = `Write ${plural(view.wanted, 'question')}`;
    terminal.textContent = command();
  };
  count();
  const judgeOpen = Boolean(s.judge.name || s.judge.base_url) || document.querySelector('#plan details')?.open;
  return h('aside', { id: 'plan', className: 'plan' },
    h('h2', {}, n ? 'Add questions' : 'Start with a few questions'),
    h('p', { className: 'soft' }, 'Read them, reject what sounds wrong, then ask for more. Your decisions guide the next ones.'),
    modelFields('model', 'Ollama, vLLM or any OpenAI-compatible server.'),
    h('datalist', { id: 'models' }, view.models.map((value) => h('option', { value }))),
    h('details', { open: judgeOpen }, h('summary', {}, 'Check with another model'),
      h('div', { className: 'stack' }, h('p', { className: 'soft small' }, 'A larger model refuses more bad questions.'), modelFields('judge'))),
    h('label', { className: 'field' }, 'How many questions', howMany(count), h('span', { className: 'soft small' }, 'Ten are enough to judge the tone. You can add more at any time.')),
    h('dl', {}, h('dt', {}, 'This will take'), calls,
      h('dt', {}, 'Your chunks go to'), h('dd', {}, servers.join(' and '))),
    running()
      ? h('button', { type: 'button', className: 'go', onclick: () => { location.hash = 'review'; } }, 'See the questions being written')
      : go,
    missing && !running() ? h('p', { className: 'soft small' }, missing) : '',
    terminal.textContent ? h('details', {}, h('summary', {}, 'The same thing in a terminal'), terminal) : '');
}

// ---- 2. Review

function visible() {
  return state.goldens.filter((g) => view.filter === 'all' || status(g) === view.filter);
}

function reviewScreen() {
  const list = visible();
  const count = (name) => state.goldens.filter((g) => status(g) === name).length;
  if (!list.some((g) => g.id === view.current)) view.current = (list.find((g) => status(g) === 'todo') || list[0])?.id ?? null;
  if (!state.goldens.length) {
    return [jobBar(), h('div', { className: 'empty' },
      h('h1', {}, running() ? 'The first questions are coming' : 'No question yet'),
      h('p', { className: 'soft' }, running() ? 'Your chunks are read first, then questions appear here one by one.' : 'Say where your chunks are and who asks, then write the first ones.'),
      running() ? '' : h('button', { type: 'button', className: 'main', onclick: () => { location.hash = 'setup'; } }, 'Set up'))];
  }
  const filters = { all: ['All', state.goldens.length], todo: ['To check', count('todo')], kept: ['Kept', count('kept')], rejected: ['Rejected', count('rejected')] };
  const golden = list.find((g) => g.id === view.current);
  return [
    jobBar(),
    h('div', { className: 'bar' },
      h('div', { className: 'row', role: 'group', 'aria-label': 'Show' }, Object.entries(filters).map(([name, [label, n]]) => h('button', { type: 'button', 'aria-pressed': String(name === view.filter), onclick: () => { view.filter = name; view.current = null; view.rejecting = false; render(); } }, `${label} ${n}`))),
      h('div', { className: 'row' },
        count('rejected') ? h('button', { type: 'button', onclick: attempt(() => remove(state.goldens.filter((g) => status(g) === 'rejected').map((g) => g.id))) }, `Delete the ${count('rejected')} rejected`) : '',
        running() ? '' : [
          h('label', { className: 'row' }, h('span', {}, 'How many more?'), howMany()),
          h('button', { type: 'button', className: 'main', onclick: attempt(() => build(view.wanted)) }, 'Write them')])),
    h('div', { className: 'pips', role: 'group', 'aria-label': 'Questions' }, list.map((g) => h('button', { type: 'button', className: status(g), 'aria-current': String(g.id === view.current), 'aria-label': `Question ${state.goldens.indexOf(g) + 1}, ${{ todo: 'to check' }[status(g)] || status(g)}`, onclick: () => show(g.id) }, String(state.goldens.indexOf(g) + 1)))),
    golden ? h('main', { className: 'columns' }, questionPart(golden), proofPart(golden))
      : h('div', { className: 'empty' }, h('h2', {}, 'Nothing here'), h('p', { className: 'soft' }, view.filter === 'todo' ? 'You have read every question.' : 'No question has this status.')),
  ];
}

function jobBar() {
  const job = state.job;
  const bar = h('div', { id: 'job', className: 'bar job', role: 'status' });
  if (job.state === 'running') {
    let text = `Reading your chunks, ${job.done} of ${job.total}`;
    if (job.stage !== 'passages read') text = `${job.accepted} of ${job.asked} questions written`;
    let left = '';
    if (job.accepted > 1 && job.accepted < job.asked) {
      const minutes = Math.ceil((job.seconds / job.accepted) * (job.asked - job.accepted) / 60);
      left = `, about ${minutes} min left`;
    }
    bar.append(h('span', {}, h('b', {}, text), `. ${plural(job.calls, 'model call')}${left}.`), h('button', { type: 'button', onclick: attempt(async () => { await api('stop'); toast('Stopping after the current calls'); }) }, 'Stop'));
  } else if (job.state === 'error') {
    bar.append(h('span', { className: 'error' }, 'Stopped: ', job.message), h('button', { type: 'button', onclick: attempt(() => build(job.asked - job.accepted || job.asked)) }, 'Continue'));
  } else if (job.state === 'stopped') {
    bar.append(h('span', {}, `Stopped after ${plural(job.accepted, 'question')}. Nothing already paid for is lost.`), h('button', { type: 'button', onclick: attempt(() => build(job.asked - job.accepted || job.asked)) }, 'Continue'));
  } else if (job.state === 'done') {
    const refused = Object.entries(job.report.refused);
    bar.append(h('details', {}, h('summary', {}, `${job.accepted} of ${job.asked} questions written, from ${plural(job.report.facts, 'fact')} in ${plural(job.report.passages, 'chunk')}. What was refused?`),
      refused.length ? h('ul', {}, refused.map(([reason, n]) => h('li', {}, `${n} times: ${reason.replaceAll('_', ' ')}`))) : h('p', {}, 'Nothing.')));
  } else {
    bar.hidden = true;
  }
  return bar;
}

function questionPart(golden) {
  const who = golden.metadata.persona ? `, asked by ${golden.metadata.persona}` : '';
  const edit = (name) => attempt(async (e) => {
    const text = e.target.value;
    if (text.trim() === golden[name]) return;
    try { await decide(golden, { [name]: text }, false); toast('Saved'); } catch (error) { e.target.value = golden[name]; fit(e.target); throw error; }
  });
  const area = (name, label, className) => h('textarea', { className: `edit ${className}`, 'aria-label': label, rows: 1, value: golden[name], oninput: (e) => fit(e.target), onchange: edit(name) });
  const now = status(golden);
  return h('section', { className: 'question', 'aria-label': 'Question' },
    h('div', { className: 'soft' }, (ONE[golden.type] || golden.type) + who),
    area('question', 'Question, editable', 'q'),
    h('div', { className: 'stack' }, h('h3', {}, 'Reference answer'), area('answer', 'Reference answer, editable', 'a')),
    now === 'todo' ? '' : h('p', { className: 'status' }, now === 'kept' ? 'Kept' : `Rejected${golden.metadata.reject_reason ? ': ' + golden.metadata.reject_reason.toLowerCase() : ''}`),
    view.rejecting ? rejectPart(golden) : h('div', { className: 'decide' },
      h('button', { type: 'button', className: 'main', onclick: attempt(() => keep(golden)) }, 'Keep', h('kbd', { 'aria-hidden': 'true' }, 'K')),
      h('button', { type: 'button', className: 'reject', onclick: startReject }, 'Reject', h('kbd', { 'aria-hidden': 'true' }, 'R')),
      h('button', { type: 'button', className: 'link', onclick: attempt(() => remove([golden.id])) }, 'Delete', h('kbd', { 'aria-hidden': 'true' }, 'D'))));
}

function rejectPart(golden) {
  const reject = (reason) => attempt(async () => { view.rejecting = false; await decide(golden, { review: 'rejected', reason }); })();
  return h('div', { className: 'stack' }, h('h3', { id: 'why', tabIndex: -1 }, 'What is wrong? The next questions will avoid it.'),
    h('div', { className: 'row' }, REASONS.map((reason) => h('button', { type: 'button', onclick: () => reject(reason) }, reason)),
      h('button', { type: 'button', className: 'link', onclick: () => reject('') }, 'No reason'),
      h('button', { type: 'button', className: 'link', onclick: () => { view.rejecting = false; render(); } }, 'Cancel')));
}

function proofPart(golden) {
  const contexts = state.contexts[golden.id];
  return h('section', { className: 'proof', 'aria-label': 'Proof' },
    h('h3', {}, golden.evidence.length > 1 ? 'Proof, both passages are needed' : 'Proof'),
    golden.evidence.map((e, i) => h('article', { className: 'passage' },
      h('div', { className: 'where' }, [e.source, e.section].filter(Boolean).join(' > ')),
      h('p', {}, h('span', { className: 'around' }, around(contexts?.[i]?.before)), h('mark', {}, flow(e.quote)), h('span', { className: 'around' }, around(contexts?.[i]?.after))))),
    contexts ? '' : h('div', {}, h('button', { type: 'button', onclick: attempt(async () => {
      state.contexts = (await api('locate')).contexts;
      if (!state.contexts[golden.id]) toast('These words are not in the chunks chosen in Set up.');
      render();
    }) }, 'Show the text around')),
    h('p', { className: 'soft' }, 'Gold marks the exact words copied from your chunks. A search result is right when it contains them, so the dataset survives re-chunking and re-indexing.'));
}

// Lines cut at 80 characters in the source file are joined again, except around code.
function flow(text) {
  return text.includes('```') ? text : text.replace(/([^\n])\n[ \t]*(?=[\p{L}\d`("'[<])(?!\d+[.)]\s)/gu, '$1 ');
}

// Around the quote, links are reduced to their words and drawings are left out.
// The quote itself is untouched.
function around(text) {
  return flow((text || '').replace(/```mermaid[\s\S]*?(```|$)/g, '[diagram]')).replace(/!?\[([^\]]*)\]\([^)\s]*\)/g, '$1').replace(/\[([^\]]+)\]\[[\w.-]*\]/g, '$1');
}

function show(id) {
  view.current = id;
  view.rejecting = false;
  render();
  window.scrollTo(0, 0);
}

function step(by) {
  const list = visible();
  const at = list.findIndex((g) => g.id === view.current);
  if (list[at + by]) show(list[at + by].id);
}

function startReject() {
  view.rejecting = true;
  render();
  document.getElementById('why')?.focus({ preventScroll: true });
}

async function decide({ id }, changes, advance = true) {
  const reply = await api('review', { id, ...changes });
  const list = visible(); // before the change, or the question may leave the list
  const at = list.findIndex((g) => g.id === id);
  Object.assign(state.goldens.find((g) => g.id === id), reply.golden);
  if (!advance) return;
  const next = [...list.slice(at + 1), ...list.slice(0, at)].find((g) => status(g) === 'todo');
  show((next || list[at + 1] || list[at]).id);
}

const keep = (golden) => decide(golden, { review: 'kept' });

async function remove(ids) {
  const list = visible();
  const at = list.findIndex((g) => ids.includes(g.id));
  const next = [...list.slice(at + 1), ...list.slice(0, at).reverse()].find((g) => !ids.includes(g.id));
  const { deleted } = await api('delete', { ids });
  state.goldens = state.goldens.filter((g) => !ids.includes(g.id));
  if (ids.includes(view.current)) view.current = next?.id ?? null;
  if (!visible().length) view.filter = 'all';
  view.rejecting = false;
  view.difficulty = null;
  render();
  toast(`${plural(deleted, 'question')} deleted`, 'Undo', attempt(async () => {
    await api('restore');
    await reload();
    view.current = ids[0];
    render();
  }));
}

async function build(n) {
  await saving;
  view.difficulty = null;
  state.job = (await api('build', { n })).job;
  if (route() === 'review') render(); else location.hash = 'review';
  poll();
}

let polling = false;
async function poll() {
  if (polling) return;
  polling = true;
  try {
    while (running()) {
      await new Promise((resolve) => { setTimeout(resolve, 1000); });
      const { job, count } = await api('progress');
      const more = count !== state.goldens.length;
      state.job = job;
      if (more || job.state !== 'running') {
        const typing = document.activeElement?.matches('textarea, input');
        await reload();
        if (route() !== 'setup' && !typing) render(); else { replace('job', jobBar()); replace('plan', plan()); }
      } else replace('job', jobBar());
    }
  } catch (error) { toast(error.message); } finally { polling = false; }
}

// ---- 3. Export

function exportScreen() {
  const goldens = usable();
  const rejected = state.goldens.length - goldens.length;
  if (!goldens.length) {
    return h('div', { className: 'empty' }, h('h1', {}, 'Nothing to export yet'), h('p', { className: 'soft' }, 'Write some questions and keep the good ones.'),
      h('button', { type: 'button', className: 'main', onclick: () => { location.hash = state.goldens.length ? 'review' : 'setup'; } }, state.goldens.length ? 'Review' : 'Set up'));
  }
  const unread = goldens.filter((g) => status(g) === 'todo');
  const kinds = Object.entries(TYPES).map(([name, [label]]) => [label, goldens.filter((g) => g.type === name).length]).filter(([, n]) => n);
  return h('div', { className: 'columns' },
    h('main', { className: 'facts' },
      h('div', { className: 'stack' }, h('h1', {}, `${plural(goldens.length, 'question')}, each with its proof`),
        rejected ? h('p', { className: 'soft' }, `The ${rejected} you rejected ${rejected === 1 ? 'is' : 'are'} left out.`) : ''),
      difficultyPart(),
      h('section', {}, h('h2', {}, 'What is in it'), kinds.map(([label, n]) => h('div', { className: 'line' }, h('span', {}, label), h('b', {}, String(n)))),
        h('div', { className: 'line' }, h('span', {}, 'Files covered'), h('b', {}, String(new Set(goldens.flatMap((g) => g.evidence.map((e) => e.source))).size)))),
      h('section', { className: 'stack' }, h('h2', {}, 'How far to trust it'),
        h('p', {}, unread.length ? `You have read ${goldens.length - unread.length} of the ${goldens.length}. The others passed the automatic checks only.` : `You have read all ${goldens.length}.`),
        unread.length ? h('div', {}, h('button', { type: 'button', onclick: () => { view.filter = 'todo'; view.current = unread[Math.floor(Math.random() * unread.length)].id; location.hash = 'review'; } }, 'Read one at random')) : '')),
    givePart(goldens));
}

function difficultyPart() {
  const d = view.difficulty;
  const section = h('section', { id: 'difficulty', className: 'stack' }, h('h2', {}, 'Is it hard enough?'));
  if (!d) {
    section.append(h('p', { className: 'soft' }, 'If plain keyword search already finds everything, this dataset cannot show what your embeddings bring.'),
      h('div', {}, h('button', { type: 'button', disabled: view.busy === 'difficulty', onclick: attempt(async () => {
        view.busy = 'difficulty';
        replace('difficulty', difficultyPart());
        try { view.difficulty = await api('difficulty'); } finally { view.busy = ''; replace('difficulty', difficultyPart()); }
      }) }, view.busy === 'difficulty' ? 'Searching' : 'Try keyword search')));
    return section;
  }
  const share = Math.round((100 * d.solved) / d.total);
  let verdict = `The other ${100 - share}% are where embeddings, reranking or an agent can show a difference.`;
  if (!d.same_language) verdict = 'Your questions and your documents are in different languages, so keyword search has little to match. This says nothing about how hard the questions are.';
  else if (share > 85) verdict = 'Too easy: most systems will look good on it. Reject questions that repeat the words of the documents, and write more.';
  section.append(h('div', { className: 'line' }, h('span', {}, `Solved by keyword search, top ${d.k}`), h('b', {}, `${share}%`)),
    h('div', { className: 'meter', role: 'img', 'aria-label': `${share} percent solved by keyword search` }, h('div')),
    h('p', { className: 'soft' }, verdict),
    d.missing ? h('p', { className: 'error' }, `The proof of ${plural(d.missing, 'question')} is not in the chunks chosen in Set up. Is it the right collection?`) : '');
  section.querySelector('.meter div').style.width = share + '%'; // set by script: inline styles are blocked
  return section;
}

function givePart(goldens) {
  const [, note] = TARGETS[view.target];
  if (view.name === null) view.name = state.dataset.split(/[\\/]/).pop().replace(/\.jsonl$/, '');
  const langfuse = view.target === 'langfuse';
  const missing = langfuse ? ['LANGFUSE_PUBLIC_KEY', 'LANGFUSE_SECRET_KEY'].filter((k) => !state.keys[k]) : [];
  const preview = h('pre', { className: 'code' }, 'Loading');
  let action = `Download ${plural(goldens.length, 'item')}`;
  if (langfuse) action = `Send ${plural(goldens.length, 'item')} to Langfuse`;
  const loadPreview = attempt(async () => {
    const { item, destination } = await api('preview', { to: view.target, name: view.name });
    preview.textContent = JSON.stringify(item, null, 2);
    if (destination) destinationText.textContent = `Goes to ${destination}. `;
  });
  const destinationText = h('span');
  loadPreview();
  const file = { jsonl: '', langfuse: ` --to langfuse --name ${view.name}`, deepeval: ' --to deepeval', ragas: ' --to ragas' }[view.target];
  return h('section', { id: 'give', className: 'give', 'aria-label': 'Destination' },
    h('h2', {}, 'Where should it go?'),
    h('div', { className: 'row', role: 'group', 'aria-label': 'Destination' }, Object.entries(TARGETS).map(([name, [label]]) => h('button', { type: 'button', 'aria-pressed': String(name === view.target), onclick: () => { view.target = name; view.exported = ''; replace('give', givePart(goldens)); } }, label))),
    langfuse ? field('Dataset name in Langfuse', { value: view.name, onchange: (e) => { view.name = e.target.value.trim(); replace('give', givePart(goldens)); } }) : '',
    h('p', { className: 'soft' }, destinationText, note),
    missing.length ? h('p', { className: 'error' }, `${missing.join(' and ')} not found in your environment. Put them in a .env file and start with: uv run --env-file .env golden-factory ui`) : '',
    h('div', { className: 'stack' }, h('h3', {}, 'One item, as it will arrive'), preview),
    h('button', { type: 'button', className: 'main', disabled: Boolean(missing.length) || view.busy === 'export', onclick: attempt(async () => {
      view.busy = 'export';
      view.exported = langfuse ? 'Sending' : '';
      replace('give', givePart(goldens));
      try {
        const reply = await api('export', { to: view.target, name: view.name });
        if (reply.filename) download(reply.filename, reply.text);
        view.exported = reply.filename ? `${plural(reply.count, 'item')} downloaded` : `${plural(reply.count, 'item')} sent to Langfuse`;
      } catch (error) { view.exported = ''; throw error; } finally { view.busy = ''; replace('give', givePart(goldens)); }
    }) }, action),
    h('p', { className: 'status', role: 'status' }, view.exported),
    file ? h('details', {}, h('summary', {}, 'The same thing in a terminal'), h('code', { className: 'code' }, `golden-factory export ${state.dataset}${file}`)) : h('p', { className: 'soft small' }, `This file is already on your disk, rejected questions included: ${state.dataset}`));
}

function download(name, text) {
  const link = h('a', { href: URL.createObjectURL(new Blob([text])), download: name });
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

// ---- start

async function reload() {
  state = await api('state');
}

document.addEventListener('keydown', (e) => {
  if (!state || route() !== 'review' || e.ctrlKey || e.metaKey || e.altKey || e.target.matches('input, textarea, select')) return;
  const golden = state.goldens.find((g) => g.id === view.current);
  if (!golden) return;
  if (e.key === 'ArrowRight') step(1);
  else if (e.key === 'ArrowLeft') step(-1);
  else if (e.key === 'Escape' && view.rejecting) { view.rejecting = false; render(); } else if (e.key === 'k') attempt(() => keep(golden))();
  else if (e.key === 'r') startReject();
  else if (e.key === 'd') attempt(() => remove([golden.id]))();
});
window.addEventListener('hashchange', () => { if (state) { view.rejecting = false; document.getElementById('toast').hidden = true; render(); window.scrollTo(0, 0); } });
window.addEventListener('resize', () => { for (const area of document.querySelectorAll('textarea.edit')) fit(area); });

reload().then(() => {
  render();
  document.fonts?.ready.then(() => { for (const area of document.querySelectorAll('textarea.edit')) fit(area); });
  if (running()) poll();
  loadModels();
  if (state.settings.source.kind === 'qdrant') loadCollections().then(() => { if (!view.inspectError) inspect(); });
  else inspect();
}).catch((error) => { document.getElementById('screen').replaceChildren(h('p', { className: 'loading error' }, error.message)); });
