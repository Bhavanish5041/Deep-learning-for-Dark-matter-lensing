/* Dark Matter Lensing — evaluation section UI. Uses window.DML from pipeline.js. */
{
const D = window.DML, $ = s => document.querySelector(s), $$ = s => [...document.querySelectorAll(s)];
const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const f3 = v => Number.isFinite(v) ? v.toFixed(3) : '—', pc = v => Number.isFinite(v) ? (v * 100).toFixed(1) + '%' : '—';
const st = { fam: 'eclipse', famAuto: true, samples: [], log: null, sel: new Set(), runner: null, res: null, tau: .5, hl: null, filter: 'all', shown: 0, busy: false };

/* ---------- rail ---------- */
function rail(k, ok) {
  const order = ['upload', 'unpack', 'prep', 'infer', 'eval'], i = order.indexOf(k);
  $$('#rail li').forEach((li, j) => { li.classList.toggle('ok', j < i || (j === i && ok)); li.classList.toggle('on', j === i && !ok); });
}
const status = (t, err) => { const s = $('#status'); s.textContent = t; s.classList.toggle('err', !!err); };
const prog = v => { $('#prog').classList.toggle('on', v !== null); if (v !== null) $('#prog i').style.width = (v * 100).toFixed(1) + '%'; };

/* ---------- model list ---------- */
function renderModels() {
  $$('[data-fam]').forEach(b => b.setAttribute('aria-pressed', b.dataset.fam === st.fam));
  const ms = D.MODELS.filter(m => m.fam === st.fam);
  if (![...st.sel].some(id => ms.find(m => m.id === id))) { st.sel = new Set(ms.filter(m => m.def).map(m => m.id)); }
  $('#mlist').innerHTML = ms.map(m => `<label><input type="checkbox" value="${m.id}" ${st.sel.has(m.id) ? 'checked' : ''}><span>${esc(m.name)}${m.slow ? ' <small style="text-align:left;display:inline">· slowest</small>' : ''}</span><small>${m.mb} MB · AUC ${m.auc.toFixed(3)}</small></label>`).join('');
  $$('#mlist input').forEach(i => i.addEventListener('change', () => { i.checked ? st.sel.add(i.value) : st.sel.delete(i.value); canRun(); }));
  canRun();
}
$$('[data-fam]').forEach(b => b.addEventListener('click', () => { st.fam = b.dataset.fam; st.famAuto = false; st.sel = new Set(); renderModels(); }));
function canRun() { $('#run').disabled = st.busy || !st.samples.length || !D.MODELS.some(m => m.fam === st.fam && st.sel.has(m.id)); }

/* ---------- gathering inputs ---------- */
async function readFile(f, path) { return { path: path || f.webkitRelativePath || f.name, data: new Uint8Array(await f.arrayBuffer()) }; }
async function walkEntry(entry, prefix, out) {
  if (entry.isFile) { const f = await new Promise((r, j) => entry.file(r, j)); out.push(await readFile(f, prefix + f.name)); }
  else if (entry.isDirectory) {
    const rd = entry.createReader(); let batch;
    do { batch = await new Promise((r, j) => rd.readEntries(r, j)); for (const e of batch) await walkEntry(e, prefix + entry.name + '/', out); } while (batch.length);
  }
}
async function stage(inputs) {
  if (st.busy || !inputs.length) return;
  st.busy = true; canRun(); rail('unpack'); status('Unpacking…'); prog(null);
  try {
    const { flat, log } = await D.unpackInputs(inputs, t => status(t));
    const samples = await D.buildSamples(flat, log, t => status(t));
    if (samples.length > 3000) { log.skipped.push(['(upload)', 'only the first 3,000 cutouts are evaluated in the browser']); samples.length = 3000; }
    st.samples = samples; st.log = log;
    const rgb = samples.filter(s => s.kind === 'rgb').length;
    if (st.famAuto || true) { st.fam = rgb >= samples.length - rgb ? 'eclipse' : 'legacy'; st.sel = new Set(); renderModels(); st.famAuto = true; }
    renderStaged(); rail('prep');
    status(samples.length ? samples.length.toLocaleString() + ' cutouts ready. Choose models and run.' : 'No usable cutouts found — see the list of skipped files.', !samples.length);
  } catch (e) { status('Could not read the upload: ' + e.message, true); rail('upload'); }
  st.busy = false; canRun();
}
function renderStaged() {
  const s = st.samples, L = st.log, pos = s.filter(x => x.label === 1).length, neg = s.filter(x => x.label === 0).length;
  const rgb = s.filter(x => x.kind === 'rgb').length, big = s.filter(x => x.h > 128 || x.w > 128).length, notes = s.filter(x => x.note);
  $('#staged').classList.add('on');
  $('#staged').innerHTML = `<div class="nums"><span><b>${s.length.toLocaleString()}</b>cutouts</span><span><b>${pos}</b>lenses</span><span><b>${neg}</b>non-lenses</span><span><b>${s.length - pos - neg}</b>unlabelled</span></div>
    <div>${rgb} colour image${rgb === 1 ? '' : 's'} · ${s.length - rgb} flux cube${s.length - rgb === 1 ? '' : 's'}${L.archives.length ? ' · from ' + L.archives.map(a => esc(a.split('/').pop())).join(', ') : ''}${L.labelFiles.length ? ' · labels from ' + L.labelFiles.map(esc).join(', ') : ''}${big ? ' · ' + big + ' larger than 128 px' : ''}</div>
    ${notes.length ? `<details><summary>${notes.length} cutout${notes.length === 1 ? '' : 's'} with band notes</summary><ul>${notes.slice(0, 200).map(x => `<li>${esc(x.name)} — ${esc(x.note)}</li>`).join('')}</ul></details>` : ''}
    ${L.skipped.length ? `<details><summary>${L.skipped.length} file${L.skipped.length === 1 ? '' : 's'} skipped</summary><ul>${L.skipped.slice(0, 300).map(([p, r]) => `<li>${esc(p)} — ${esc(r)}</li>`).join('')}</ul></details>` : ''}`;
}
$('#pick').addEventListener('click', () => $('#fin').click());
$('#drop').addEventListener('keydown', e => { if ((e.key === 'Enter' || e.key === ' ') && e.target.id === 'drop') { e.preventDefault(); $('#fin').click(); } });
$('#pickdir').addEventListener('click', () => $('#din').click());
$('#fin').addEventListener('change', async e => { st.famAuto = true; const fs = [...e.target.files]; rail('upload'); await stage(await Promise.all(fs.map(f => readFile(f)))); e.target.value = ''; });
$('#din').addEventListener('change', async e => { st.famAuto = true; const fs = [...e.target.files]; rail('upload'); await stage(await Promise.all(fs.map(f => readFile(f)))); e.target.value = ''; });
const drop = $('#drop');
['dragenter', 'dragover'].forEach(t => drop.addEventListener(t, e => { e.preventDefault(); drop.classList.add('over'); }));
['dragleave', 'drop'].forEach(t => drop.addEventListener(t, e => { e.preventDefault(); if (t === 'dragleave' && drop.contains(e.relatedTarget)) return; drop.classList.remove('over'); }));
drop.addEventListener('drop', async e => {
  st.famAuto = true; rail('upload'); status('Reading dropped files…');
  const out = [], items = [...(e.dataTransfer.items || [])];
  const entries = items.map(i => i.webkitGetAsEntry && i.webkitGetAsEntry()).filter(Boolean);
  try {
    if (entries.length) for (const en of entries) await walkEntry(en, '', out);
    else for (const f of e.dataTransfer.files) out.push(await readFile(f));
    await stage(out);
  } catch (err) { status('Could not read the dropped files: ' + err.message, true); }
});
$$('[data-sample]').forEach(b => b.addEventListener('click', async () => {
  st.famAuto = true; rail('upload'); status('Downloading sample…');
  try {
    await stage([{ path: b.dataset.sample.split('/').pop(), data: await D.fetchSample(b.dataset.sample) }]);
  } catch (e) { status('Sample could not be loaded: ' + e.message, true); }
}));

/* ---------- run ---------- */
$('#cancel').addEventListener('click', () => { if (st.runner) st.runner.cancel(); st.runner = null; st.busy = false; $('#cancel').hidden = true; prog(null); status('Cancelled.'); rail('prep'); canRun(); });
$('#run').addEventListener('click', async () => {
  const ids = D.MODELS.filter(m => m.fam === st.fam && st.sel.has(m.id)).map(m => m.id);
  const S = st.samples; if (!ids.length || !S.length) return;
  st.busy = true; canRun(); $('#cancel').hidden = false;
  const t0 = performance.now();
  try {
    // 1 · weights
    rail('infer');
    const need = ids.reduce((a, id) => a + D.MODELS.find(m => m.id === id).mb, 0) * 1e6 * 4 / 3; let got = 0;
    status('Downloading model weights…'); prog(0);
    await Promise.all(ids.map(id => D.fetchModel(id, n => { got += n; prog(Math.min(1, got / need)); status('Downloading model weights… ' + Math.min(100, got / need * 100).toFixed(0) + '%'); })));
    // 2 · normalisation
    const mode = $('#resize').value, resize = mode === 'auto' ? { rgb: 'r100', flux: 'crop' } : { rgb: mode, flux: mode };
    let norm = null, normSrc = 'none';
    const needsNorm = st.fam === 'legacy' || S.some(s => s.kind === 'flux');
    if (needsNorm) {
      const txt = $('#normjson').value.trim();
      if (txt) { norm = JSON.parse(txt); if (!['medians', 'mad_sigmas', 'y_mins', 'y_maxs'].every(k => Array.isArray(norm[k]) && norm[k].length >= 3)) throw new Error('normaliser JSON needs medians, mad_sigmas, y_mins, y_maxs with 3 values each'); normSrc = 'pasted'; }
      else { status('Fitting the asinh normaliser on your cutouts…'); await new Promise(r => setTimeout(r, 30)); const pool = st.fam === 'legacy' ? S : S.filter(s => s.kind === 'flux'); norm = D.fitNormalizer(pool.length ? pool : S, resize.flux); normSrc = 'fitted'; }
    }
    const cfg = { family: st.fam, resize, norm };
    // 3 · workers
    const n = D.Runner.size(); status('Starting ' + n + ' worker' + (n > 1 ? 's' : '') + '…');
    st.runner = st.runner || new D.Runner(); await st.runner.ensure(n, ids);
    // 4 · inference
    S.forEach(s => { delete s.thumb; });
    const rot = $('#rot').checked, out = S.map(() => null); let done = 0; const ti = performance.now();
    status('Running ' + ids.length + ' model' + (ids.length > 1 ? 's' : '') + ' on ' + S.length + ' cutouts…'); prog(0);
    await st.runner.run(S.map(s => () => { const x = D.prepare(s, cfg); if (!s.thumb) s.thumb = D.thumb(x, s.kind, 160); return x; }), ids, rot, (j, logits) => {
      out[j] = logits; done++;
      const el = (performance.now() - ti) / 1000, eta = el / done * (S.length - done);
      prog(done / S.length); status(done + ' / ' + S.length + ' cutouts · ' + (eta > 1 ? 'about ' + fmtT(eta) + ' left' : 'finishing'));
    });
    if (!st.runner) return;
    // 5 · evaluate
    rail('eval');
    S.forEach((s, j) => { s.p = {}; s.pr = {}; for (const id of ids) { s.p[id] = D.sig(out[j][id][0]); s.pr[id] = out[j][id][1] === null ? null : D.sig(out[j][id][1]); } s.ens = ids.reduce((a, id) => a + s.p[id], 0) / ids.length; });
    st.res = { ids, rot, ms: performance.now() - t0, normSrc, norm, cfg, fam: st.fam };
    st.hl = null; st.filter = 'all';
    rail('eval', true); prog(null); status('Done in ' + fmtT((performance.now() - t0) / 1000) + '. Results below.');
    renderResults(); $('#results-live').scrollIntoView({ behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' });
  } catch (e) { console.error(e); status('Run failed: ' + e.message, true); prog(null); rail('prep'); }
  st.busy = false; $('#cancel').hidden = true; canRun();
});
const fmtT = s => s < 60 ? Math.round(s) + ' s' : Math.floor(s / 60) + ' min ' + Math.round(s % 60) + ' s';

/* ---------- results ---------- */
const nameOf = id => id === 'ens' ? 'Ensemble (mean)' : D.MODELS.find(m => m.id === id).name;
function allMetrics() {
  const S = st.samples, y = S.map(s => s.label), R = st.res, M = {};
  for (const id of R.ids) M[id] = D.metrics(S.map(s => s.p[id]), y, st.tau);
  if (R.ids.length > 1) M.ens = D.metrics(S.map(s => s.ens), y, st.tau);
  if (R.rot) for (const id of R.ids) M[id].rotd = S.reduce((a, s) => a + Math.abs(s.p[id] - s.pr[id]), 0) / S.length;
  return M;
}
function renderResults() {
  const R = st.res, S = st.samples, M = allMetrics(), keys = Object.keys(M), lab = M[R.ids[0]].pos && M[R.ids[0]].neg;
  if (!st.hl || !M[st.hl]) st.hl = lab ? keys.reduce((a, k) => (M[k].auc > (M[a].auc || -1) ? k : a), keys[0]) : (M.ens ? 'ens' : keys[0]);
  $('#results-live').classList.add('on');
  const famN = R.fam === 'eclipse' ? 'Euclid ECLIPSE' : 'DESI Legacy DR10';
  $('#r-sub').textContent = `${S.length.toLocaleString()} cutouts through ${R.ids.length} ${famN} model${R.ids.length > 1 ? 's' : ''}` + (lab ? `, scored against ${M[R.ids[0]].pos} labelled lenses and ${M[R.ids[0]].neg} non-lenses.` : '. No labels were found, so the page shows scores and rankings only.');
  const best = lab ? keys.filter(k => k !== 'ens').reduce((a, k) => M[k].auc > M[a].auc ? k : a, R.ids[0]) : null;
  const E = M.ens || M[R.ids[0]];
  $('#kpis').innerHTML = [
    [S.length.toLocaleString(), 'cutouts evaluated'],
    [E.nAbove.toLocaleString(), `flagged as lens at τ = ${st.tau.toFixed(2)}${M.ens ? ' (ensemble)' : ''}`],
    lab ? [f3(M[best].auc), 'best ROC-AUC · ' + esc(nameOf(best))] : [E.n90.toLocaleString(), 'score ≥ 0.90'],
    [fmtT(R.ms / 1000), 'total run time, in your browser']
  ].map(([b, s]) => `<div><b>${b}</b><span>${s}</span></div>`).join('');
  // leaderboard
  const cols = lab
    ? [['ROC-AUC', 'auc'], ['PR-AUC', 'ap'], ['Accuracy', 'acc'], ['Precision', 'prec'], ['Recall', 'rec'], ['F1', 'f1'], ['MCC', 'mcc'], ['Bayes prec.', 'bayes'], ['Brier ↓', 'brier'], ['Best-F1 τ', 'bt']]
    : [['Mean P', 'mean'], ['Median P', 'median'], ['≥ τ', 'nAbove'], ['≥ 0.90', 'n90']];
  if (R.rot) cols.push(['Rot. |ΔP| ↓', 'rotd']);
  const val = (m, k) => k === 'bt' ? (m.bestF1 ? m.bestF1.t : NaN) : m[k];
  const bestOf = {}; cols.forEach(([, k]) => { if (['nAbove', 'n90', 'mean', 'median', 'bt'].includes(k)) return; const vs = keys.map(x => val(M[x], x === 'ens' && k === 'rotd' ? null : k)).filter(Number.isFinite); if (vs.length) bestOf[k] = /brier|rotd/.test(k) ? Math.min(...vs) : Math.max(...vs); });
  const fmt = (k, v) => !Number.isFinite(v) ? '—' : ['nAbove', 'n90'].includes(k) ? v.toLocaleString() : k === 'bayes' ? (v * 100).toFixed(2) + '%' : k === 'bt' ? v.toFixed(2) : f3(v);
  $('#lbt').innerHTML = `<thead><tr><th>Model</th>${cols.map(c => `<th>${c[0]}</th>`).join('')}${lab ? '<th>TP · FP / FN · TN</th>' : ''}</tr></thead><tbody>${keys.map(k => { const m = M[k]; return `<tr class="${k === 'ens' ? 'ens' : ''} ${k === st.hl ? 'hl' : ''}"><td><button data-hl="${k}">${esc(nameOf(k))}</button></td>${cols.map(([, c]) => { const v = val(m, c); return `<td class="${Number.isFinite(v) && v === bestOf[c] && keys.length > 1 ? 'best' : ''}">${fmt(c, v)}</td>`; }).join('')}${lab ? `<td><span class="cm"><span class="ok">${m.tp}</span><span>${m.fp}</span><span>${m.fn}</span><span class="ok">${m.tn}</span></span></td>` : ''}</tr>`; }).join('')}</tbody>`;
  $$('#lbt [data-hl]').forEach(b => b.addEventListener('click', () => { st.hl = b.dataset.hl; renderResults(); }));
  const nNotes = [];
  if (R.normSrc === 'fitted') nNotes.push(`Flux cutouts were normalised with an asinh stretch fitted on ${R.norm.fitted_on} of your cutouts, because the training statistics are not stored in the checkpoints. Paste training statistics under “Flux normalisation” to reproduce the paper setup exactly.`);
  if (R.fam === 'legacy' && S.some(s => s.bandsUsed && s.bandsUsed !== 'grz')) nNotes.push('Some cutouts used bands other than g, r, z — the Legacy models were trained on grz.');
  if (R.fam === 'eclipse' && S.some(s => s.kind === 'flux')) nNotes.push('Flux cutouts were stretched to 0–1 before going through the Euclid models, which were trained on 8-bit colour JPEGs.');
  if (st.log.skipped.length) nNotes.push(st.log.skipped.length + ' file(s) were skipped while unpacking (listed above the Run button).');
  nNotes.push('Bayes precision assumes 1 real lens per 1,000 galaxies, as in the project’s field evaluation. Ensemble = mean probability of the selected models.');
  $('#lbcap').textContent = lab ? `Metrics at τ = ${st.tau.toFixed(2)}. Click a model name to highlight it in the charts and cards.` : 'Add labels (folders or labels.csv) to unlock ROC, PR, confusion matrices and calibration.';
  $('#notes').innerHTML = nNotes.map(t => `<li>${esc(t)}</li>`).join('');
  // charts
  $('#charts').style.display = '';
  const show = lab;
  $('#fROC').parentElement.style.display = show ? '' : 'none'; $('#fPR').parentElement.style.display = show ? '' : 'none';
  $('#charts').style.gridTemplateColumns = show ? '' : '1fr';
  $('#leg').innerHTML = keys.map((k, i) => `<button data-hl="${k}" aria-pressed="${k === st.hl}"><i style="border-top-style:${dash(i)}"></i>${esc(nameOf(k))}</button>`).join('');
  $$('#leg [data-hl]').forEach(b => b.addEventListener('click', () => { st.hl = b.dataset.hl; renderResults(); }));
  if (show) {
    chart($('#fROC'), keys.map((k, i) => ({ k, pts: M[k].roc, i })), { diag: true, xl: 'False-positive rate', yl: 'True-positive rate' });
    chart($('#fPR'), keys.map((k, i) => ({ k, pts: M[k].pr, i })), { base: M[keys[0]].pos / M[keys[0]].nLab, xl: 'Recall', yl: 'Precision' });
  }
  $('#histsub').textContent = 'Probabilities from ' + nameOf(st.hl) + (lab ? ' · white = lenses, grey = non-lenses' : '');
  hist($('#fH'), S.map(s => st.hl === 'ens' ? s.ens : s.p[st.hl]), S.map(s => s.label), lab);
  st.shown = 0; renderCands(true);
}
const dash = i => ['solid', 'dashed', 'dotted', 'solid', 'dashed', 'dotted'][i % 6];
function chart(el, series, o) {
  const draw = () => {
    const W = el.clientWidth, H = el.clientHeight || 280, m = { l: 38, r: 10, t: 8, b: 32 }, w = W - m.l - m.r, h = H - m.t - m.b;
    const X = v => m.l + v * w, Y = v => m.t + (1 - v) * h;
    let s = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="${esc(o.yl)} against ${esc(o.xl)}">`;
    [0, .5, 1].forEach(t => { s += `<line x1="${X(0)}" x2="${X(1)}" y1="${Y(t)}" y2="${Y(t)}" stroke="#1e1e1d"/><text x="${m.l - 8}" y="${Y(t) + 4}" fill="#6d6d6a" font-size="11" text-anchor="end">${t}</text><text x="${X(t)}" y="${H - 14}" fill="#6d6d6a" font-size="11" text-anchor="middle">${t}</text>`; });
    s += `<text x="${X(1)}" y="${H - 1}" fill="#6d6d6a" font-size="11" text-anchor="end">${esc(o.xl)}</text>`;
    if (o.diag) s += `<line x1="${X(0)}" y1="${Y(0)}" x2="${X(1)}" y2="${Y(1)}" stroke="#3a3a38" stroke-dasharray="3 4"/>`;
    if (Number.isFinite(o.base)) s += `<line x1="${X(0)}" x2="${X(1)}" y1="${Y(o.base)}" y2="${Y(o.base)}" stroke="#3a3a38" stroke-dasharray="3 4"/>`;
    const ord = series.slice().sort((a, b) => (a.k === st.hl) - (b.k === st.hl));
    for (const sr of ord) {
      const hl = sr.k === st.hl, da = { solid: '', dashed: '6 4', dotted: '1.5 3.5' }[dash(sr.i)];
      const pts = (o.diag ? sr.pts : [[0, sr.pts.length ? sr.pts[0][1] : 1], ...sr.pts]).map(p => X(p[0]).toFixed(1) + ',' + Y(p[1]).toFixed(1)).join(' ');
      s += `<polyline points="${pts}" fill="none" stroke="${hl ? '#fff' : '#6a6a67'}" stroke-width="${hl ? 2.2 : 1.2}" ${da ? `stroke-dasharray="${da}"` : ''} stroke-linejoin="round"/>`;
    }
    el.innerHTML = s + '</svg>';
  };
  if (el._ro) el._ro.disconnect(); el._draw = draw; el._ro = new ResizeObserver(draw); el._ro.observe(el); draw();
}
function hist(el, p, y, lab) {
  const B = 20, a = new Array(B).fill(0), b = new Array(B).fill(0), u = new Array(B).fill(0);
  p.forEach((v, i) => { const k = Math.min(B - 1, Math.floor(v * B)); if (y[i] === 1) a[k]++; else if (y[i] === 0) b[k]++; else u[k]++; });
  const draw = () => {
    const W = el.clientWidth, H = el.clientHeight || 280, m = { l: 34, r: 10, t: 8, b: 32 }, w = W - m.l - m.r, h = H - m.t - m.b;
    const mx = Math.max(1, ...a.map((v, i) => Math.max(v, b[i] + u[i]))), bw = w / B, Y = v => m.t + h - v / mx * h;
    let s = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="Histogram of model scores">`;
    [0, Math.round(mx / 2), mx].forEach(t => { s += `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(t)}" y2="${Y(t)}" stroke="#1e1e1d"/><text x="${m.l - 8}" y="${Y(t) + 4}" fill="#6d6d6a" font-size="11" text-anchor="end">${t}</text>`; });
    for (let i = 0; i < B; i++) {
      const x = m.l + i * bw, nb = b[i] + u[i];
      if (nb) s += `<rect x="${x + 1}" y="${Y(nb)}" width="${bw - 2}" height="${m.t + h - Y(nb)}" fill="#3d3d3b"/>`;
      if (a[i]) s += `<rect x="${x + bw * .25}" y="${Y(a[i])}" width="${bw * .5}" height="${m.t + h - Y(a[i])}" fill="#fff"/>`;
    }
    const tx = m.l + st.tau * w;
    s += `<line x1="${tx}" x2="${tx}" y1="${m.t}" y2="${m.t + h}" stroke="#fff" stroke-dasharray="2 3"/><text x="${Math.min(tx + 4, W - 40)}" y="${m.t + 12}" fill="#cfcfcc" font-size="11">τ ${st.tau.toFixed(2)}</text>`;
    [0, .5, 1].forEach(t => { s += `<text x="${m.l + t * w}" y="${H - 14}" fill="#6d6d6a" font-size="11" text-anchor="middle">${t}</text>`; });
    s += `<text x="${W - m.r}" y="${H - 1}" fill="#6d6d6a" font-size="11" text-anchor="end">Lens probability</text>`;
    el.innerHTML = s + '</svg>';
  };
  if (el._ro) el._ro.disconnect(); el._ro = new ResizeObserver(draw); el._ro.observe(el); draw();
}
function filtered() {
  const key = s => st.hl === 'ens' ? s.ens : s.p[st.hl];
  let L = st.samples.slice().sort((a, b) => key(b) - key(a));
  if (st.filter === 'flag') L = L.filter(s => key(s) >= st.tau);
  if (st.filter === 'fn') L = L.filter(s => s.label === 1 && key(s) < st.tau);
  if (st.filter === 'fp') L = L.filter(s => s.label === 0 && key(s) >= st.tau);
  return { L, key };
}
function renderCands(reset) {
  const { L, key } = filtered(), R = st.res, step = 48;
  if (reset) { st.shown = 0; $('#cands').innerHTML = ''; }
  const part = L.slice(st.shown, st.shown + step);
  $('#cands').insertAdjacentHTML('beforeend', part.map(s => {
    const p = key(s), cls = s.label === 0 && p >= st.tau ? 'fp' : s.label === 1 && p < st.tau ? 'fn' : '';
    const tag = s.label === 1 ? '<span class="tagl l1">lens</span>' : s.label === 0 ? '<span class="tagl">non-lens</span>' : '';
    const flag = cls === 'fp' ? ' · false alarm' : cls === 'fn' ? ' · missed' : '';
    return `<div class="cand ${cls}"><img src="${s.thumb}" alt="${esc(s.name)}" loading="lazy"><div class="meta"><div class="nm" title="${esc(s.path)}">${esc(s.name)}</div><div class="pp"><span>${tag}${flag}</span><b>${p.toFixed(3)}</b></div><div class="bars">${R.ids.map(id => `<span title="${esc(nameOf(id))}: ${s.p[id].toFixed(3)}"><i style="width:${(s.p[id] * 100).toFixed(1)}%"></i></span>`).join('')}</div></div></div>`;
  }).join(''));
  st.shown += part.length;
  if (!L.length) $('#cands').innerHTML = '<p style="color:var(--mute)">Nothing in this group at the current threshold.</p>';
  $('#more').hidden = st.shown >= L.length;
}
$('#more').addEventListener('click', () => renderCands(false));
$$('#cfil [data-f]').forEach(b => b.addEventListener('click', () => { st.filter = b.dataset.f; $$('#cfil [data-f]').forEach(x => x.setAttribute('aria-pressed', x === b)); renderCands(true); }));
let tauT; $('#tauR').addEventListener('input', e => { st.tau = +e.target.value; $('#tauO').textContent = st.tau.toFixed(2); clearTimeout(tauT); tauT = setTimeout(() => st.res && renderResults(), 60); });

/* ---------- export ---------- */
async function copy(btn, text) { try { await navigator.clipboard.writeText(text); btn.textContent = 'Copied'; } catch (e) { btn.textContent = 'Copy blocked — see console'; console.log(text); } setTimeout(() => btn.textContent = btn.dataset.t, 1800); }
$('#cpcsv').dataset.t = $('#cpcsv').textContent; $('#cpjson').dataset.t = $('#cpjson').textContent;
$('#cpcsv').addEventListener('click', e => {
  if (!st.res) return; const ids = st.res.ids, q = v => '"' + String(v).replace(/"/g, '""') + '"';
  const rows = [['name', 'path', 'label', 'ensemble_p', ...ids.map(i => i + '_p'), ...(st.res.rot ? ids.map(i => i + '_p_rot90') : [])].join(',')];
  st.samples.forEach(s => rows.push([q(s.name), q(s.path), s.label === null ? '' : s.label, s.ens.toFixed(6), ...ids.map(i => s.p[i].toFixed(6)), ...(st.res.rot ? ids.map(i => s.pr[i].toFixed(6)) : [])].join(',')));
  copy(e.currentTarget, rows.join('\n'));
});
$('#cpjson').addEventListener('click', e => {
  if (!st.res) return; const M = allMetrics(), o = { family: st.res.fam, threshold: st.tau, n_cutouts: st.samples.length, normaliser: st.res.normSrc === 'none' ? null : st.res.norm, models: {} };
  for (const k in M) { const m = { ...M[k] }; delete m.roc; delete m.pr; o.models[k] = m; }
  copy(e.currentTarget, JSON.stringify(o, null, 2));
});

renderModels(); rail('upload');
}
