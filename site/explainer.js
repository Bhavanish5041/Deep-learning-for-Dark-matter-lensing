/* Dark Matter Lensing — CNN explainer for the trained Euclid CompactResNet.
 * Runs the real checkpoint on the main thread (engine.js in page mode) and
 * keeps every intermediate tensor so each feature map can be inspected.
 */
{
const $ = s => document.querySelector(s), $$ = s => [...document.querySelectorAll(s)];
const MODEL = 'eclipse_compact', S = 128, SHOW = 8;
const st = { M: null, x: null, x0: null, T: null, cols: [], sel: null, hover: null, brush: false, cam: false, pick: 0, playing: false, med: [0, 0, 0] };
const sig = z => 1 / (1 + Math.exp(-z));
const fmt = v => (v >= 0 ? '+' : '−') + Math.abs(v).toFixed(3);

/* ---------------- inputs ---------------- */
const PICKS = [1, 2, 3, 4, 5, 6, 7, 8].map(i => ({ src: 'img/gc' + i + '.jpg', name: 'Euclid Grade C candidate ' + i }));
function imageToTensor(img, resizeTo) {
  // resize so the longest side is resizeTo (or keep if it already fits), then centre-pad to 128 like the training data
  let w = img.naturalWidth || img.width, h = img.naturalHeight || img.height;
  if (resizeTo || Math.max(w, h) > S) { const f = (resizeTo || 100) / Math.max(w, h); w = Math.max(1, Math.round(w * f)); h = Math.max(1, Math.round(h * f)); }
  const cv = document.createElement('canvas'); cv.width = w; cv.height = h;
  const cx = cv.getContext('2d'); cx.imageSmoothingQuality = 'high'; cx.drawImage(img, 0, 0, w, h);
  const px = cx.getImageData(0, 0, w, h).data, x = new Float32Array(3 * S * S), oy = Math.floor((S - h) / 2), ox = Math.floor((S - w) / 2);
  for (let y = 0; y < h; y++) for (let xx = 0; xx < w; xx++) for (let c = 0; c < 3; c++) x[(c * S + oy + y) * S + ox + xx] = px[(y * w + xx) * 4 + c] / 255;
  return { x, core: [oy, ox, h, w] };
}
function median(a) { const s = Float32Array.from(a).sort(); return s[s.length >> 1] || 0; }
function setInput(t) {
  st.x0 = t.x; st.x = t.x.slice(); const [oy, ox, h, w] = t.core;
  for (let c = 0; c < 3; c++) { const v = []; for (let y = 0; y < h; y++) for (let xx = 0; xx < w; xx++) v.push(t.x[(c * S + oy + y) * S + ox + xx]); st.med[c] = median(v); }
  run();
}
function loadPick(i) {
  st.pick = i; $$('#xpPicks button').forEach((b, k) => b.setAttribute('aria-pressed', k === i));
  const img = new Image(); img.onload = () => setInput(imageToTensor(img, 100)); img.src = PICKS[i].src;
}

/* ---------------- model ---------------- */
function buildColumns(g) {
  const cols = [{ kind: 'input', tid: 'in', label: 'Input', sub: 'R · G · B' }];
  let block = -1, convN = 0;
  for (const o of g.ops) {
    if (o.op === 'conv') {
      convN++;
      if (convN === 1) { cols.push({ kind: 'conv', op: o, tid: o.y, label: 'Stem conv', sub: '7×7, stride 2' }); continue; }
      if (!o.act) continue; // 1×1 shortcut projection: shown inside the block's detail
      if (!o.add) { block++; const s = Math.floor(block / 2) + 1, b = block % 2 + 1; cols.push({ kind: 'conv', op: o, tid: o.y, label: 'Stage ' + s + ' · block ' + b, sub: 'conv 1 + ReLU' }); }
      else { const s = Math.floor(block / 2) + 1, b = block % 2 + 1; cols.push({ kind: 'conv', op: o, tid: o.y, label: 'Stage ' + s + ' · block ' + b, sub: 'conv 2 + skip' }); }
    } else if (o.op === 'maxpool') cols.push({ kind: 'pool', op: o, tid: o.y, label: 'Max pool', sub: '3×3, stride 2' });
    else if (o.op === 'gap') cols.push({ kind: 'vec', op: o, tid: o.y, label: 'Average pool', sub: '128 values' });
    else if (o.op === 'fc') cols.push({ kind: 'out', op: o, tid: o.y, label: 'Output', sub: 'sigmoid' });
  }
  return cols;
}
async function ensureModel() {
  if (st.M) return;
  $('#xpLoad').textContent = 'Loading the trained model (1.9 MB)…';
  await window.DML.fetchModel(MODEL);
  const g = window.DML.GRAPH.get(MODEL), W = self.DMLEngine.half2float(new Uint16Array(window.DML.BUF.get(MODEL)));
  st.M = { g, W }; st.cols = buildColumns(g);
  st.gapIn = g.ops.find(o => o.op === 'gap').x; st.fc = g.ops.find(o => o.op === 'fc');
}
function run() {
  if (!st.M || !st.x) return;
  st.T = self.DMLEngine.forward(st.M, st.x, true);
  for (const c of st.cols) {
    const t = st.T[c.tid]; c.t = t;
    if (c.kind === 'input') c.show = [0, 1, 2];
    else if (c.kind === 'conv' || c.kind === 'pool') {
      const n = t.h * t.w, m = [];
      for (let k = 0; k < t.c; k++) { let s = 0; for (let i = 0; i < n; i++) s += t.d[k * n + i]; m.push([s / n, k]); }
      c.show = m.sort((a, b) => b[0] - a[0]).slice(0, SHOW).map(v => v[1]);
      let mx = 1e-6; for (const k of c.show) for (let i = 0; i < n; i++) if (t.d[k * n + i] > mx) mx = t.d[k * n + i];
      c.max = mx;
    }
  }
  if (!st.sel) { const ci = 1; st.sel = { ci, ch: st.cols[ci].show[0] }; }
  drawStrip(); drawInput(); drawDetail();
  if (typeof X !== 'undefined' && X.open) openExp(X.ci, X.ch);
}

/* ---------------- drawing helpers ---------------- */
function paintMap(cv, d, off, h, w, vmax, tint) {
  cv.width = w; cv.height = h;
  const cx = cv.getContext('2d'), im = cx.createImageData(w, h), tt = tint || [255, 255, 255];
  for (let i = 0; i < h * w; i++) { const v = Math.max(0, Math.min(1, d[off + i] / vmax)), g = Math.pow(v, 0.75); im.data[i * 4] = tt[0] * g; im.data[i * 4 + 1] = tt[1] * g; im.data[i * 4 + 2] = tt[2] * g; im.data[i * 4 + 3] = 255; }
  cx.putImageData(im, 0, 0);
}
function scaled(cv, src, size) { cv.width = cv.height = size; const cx = cv.getContext('2d'); cx.imageSmoothingEnabled = false; cx.drawImage(src, 0, 0, size, size); return cx; }
function diverge(cv, vals, k, size, numbers) {
  const tmp = document.createElement('canvas'); tmp.width = tmp.height = k; const tx = tmp.getContext('2d'), im = tx.createImageData(k, k);
  let mx = 1e-9; for (const v of vals) mx = Math.max(mx, Math.abs(v));
  vals.forEach((v, i) => { const a = Math.min(1, Math.abs(v) / mx); const c = v >= 0 ? [232, 232, 229] : [255, 140, 90]; im.data[i * 4] = c[0] * a; im.data[i * 4 + 1] = c[1] * a; im.data[i * 4 + 2] = c[2] * a; im.data[i * 4 + 3] = 255; });
  tx.putImageData(im, 0, 0); const cx = scaled(cv, tmp, size);
  if (numbers && k <= 3) { cx.font = '600 ' + Math.round(size / k / 3.2) + 'px "Inter Tight",sans-serif'; cx.textAlign = 'center'; cx.textBaseline = 'middle';
    vals.forEach((v, i) => { const a = Math.abs(v) / mx; cx.fillStyle = a > .55 ? '#000' : '#ddd'; cx.fillText(v.toFixed(2), ((i % k) + .5) * size / k, (Math.floor(i / k) + .5) * size / k); }); }
}
function patchCanvas(cv, vals, k, size, vmax, hi) {
  const tmp = document.createElement('canvas'); tmp.width = tmp.height = k; const tx = tmp.getContext('2d'), im = tx.createImageData(k, k);
  vals.forEach((v, i) => { const g = 255 * Math.pow(Math.max(0, Math.min(1, v / vmax)), .75); im.data[i * 4] = im.data[i * 4 + 1] = im.data[i * 4 + 2] = g; im.data[i * 4 + 3] = 255; });
  tx.putImageData(im, 0, 0); const cx = scaled(cv, tmp, size);
  if (hi !== undefined) { cx.strokeStyle = '#ff8c5a'; cx.lineWidth = 3; const c = size / k; cx.strokeRect((hi % k) * c + 1.5, Math.floor(hi / k) * c + 1.5, c - 3, c - 3); }
}
const TINT = [[255, 120, 110], [130, 235, 150], [120, 160, 255]];

/* ---------------- overview strip ---------------- */
function drawStrip() {
  const strip = $('#xpStrip'); strip.innerHTML = '';
  st.cols.forEach((c, ci) => {
    const col = document.createElement('div'); col.className = 'col' + (c.kind === 'input' ? ' inp' : ''); col.dataset.ci = ci;
    const shape = c.kind === 'input' ? '3 × 128²' : c.kind === 'vec' ? '128' : c.kind === 'out' ? '1' : c.t.c + ' × ' + c.t.h + '²';
    col.innerHTML = `<h5>${c.label}</h5><small>${c.sub}<br>${shape}</small>`;
    if (c.kind === 'input' || c.kind === 'conv' || c.kind === 'pool') {
      const n = c.t.h * c.t.w;
      c.show.forEach((ch, j) => {
        const cv = document.createElement('canvas'); cv.dataset.ch = ch; cv.title = c.kind === 'input' ? ['Red', 'Green', 'Blue'][ch] + ' channel' : 'Channel ' + ch;
        paintMap(cv, c.t.d, ch * n, c.t.h, c.t.w, c.kind === 'input' ? 1 : c.max, c.kind === 'input' ? TINT[ch] : null);
        if (st.sel.ci === ci && st.sel.ch === ch) cv.classList.add('sel');
        cv.addEventListener('click', () => select(ci, ch));
        col.appendChild(cv);
      });
      if (c.kind !== 'input') { const m = document.createElement('small'); m.textContent = 'top ' + c.show.length + ' of ' + c.t.c; col.appendChild(m); }
    } else if (c.kind === 'vec') {
      const v = c.t.d, w = st.M.W.subarray(st.fc.w, st.fc.w + st.fc.i), order = [...v.keys()].sort((a, b) => Math.abs(w[b] * v[b]) - Math.abs(w[a] * v[a])).slice(0, 40);
      let mx = 1e-6; order.forEach(k => mx = Math.max(mx, Math.abs(w[k] * v[k])));
      const box = document.createElement('div'); box.className = 'vec'; box.title = 'Largest weighted contributions';
      box.innerHTML = order.map(k => { const z = w[k] * v[k], a = Math.min(1, Math.abs(z) / mx); return `<i style="background:${z >= 0 ? `rgba(232,232,229,${a})` : `rgba(255,140,90,${a})`}"></i>`; }).join('');
      box.addEventListener('click', () => select(ci, order[0])); col.appendChild(box);
      if (st.sel.ci === ci) box.style.outline = '2px solid #fff';
    } else if (c.kind === 'out') {
      const p = sig(c.t.d[0]), o = document.createElement('div'); o.className = 'out';
      o.innerHTML = `<b>${p.toFixed(2)}</b><span>P(lens)</span>`; o.addEventListener('click', () => select(ci, 0)); col.appendChild(o);
      if (st.sel.ci === ci) o.style.outline = '2px solid #fff';
    }
    strip.appendChild(col);
  });
  requestAnimationFrame(drawLinks);
}
function drawLinks() {
  const strip = $('#xpStrip'), box = strip.getBoundingClientRect();
  const cols = $$('#xpStrip .col'); if (!cols.length) return;
  const pts = cols.map(col => [...col.querySelectorAll('canvas,.vec,.out')].map(el => { const r = el.getBoundingClientRect(); return { l: r.left - box.left, r: r.right - box.left, y: r.top - box.top + r.height / 2, sel: el.classList.contains('sel') || el.style.outline.includes('2px') }; }));
  let s = `<svg class="links" width="${strip.scrollWidth}" height="${strip.scrollHeight}">`;
  for (let i = 0; i + 1 < pts.length; i++) for (const a of pts[i]) for (const b of pts[i + 1]) {
    const hl = b.sel, mid = (a.r + b.l) / 2;
    s += `<path d="M${a.r},${a.y} C${mid},${a.y} ${mid},${b.y} ${b.l},${b.y}" fill="none" stroke="${hl ? '#ffffff' : '#2b2b29'}" stroke-opacity="${hl ? .55 : .7}" stroke-width="${hl ? 1.1 : .6}"/>`;
  }
  strip.insertAdjacentHTML('afterbegin', s + '</svg>');
}

/* ---------------- input card ---------------- */
function drawInput() {
  const cv = $('#xpImg'), cx = cv.getContext('2d'), im = cx.createImageData(S, S), n = S * S;
  for (let i = 0; i < n; i++) { for (let c = 0; c < 3; c++) im.data[i * 4 + c] = Math.min(255, st.x[c * n + i] * 255); im.data[i * 4 + 3] = 255; }
  cx.putImageData(im, 0, 0);
  const z = st.T[st.fc.y].d[0], p = sig(z);
  $('#xpP').textContent = p.toFixed(3); $('#xpPm').style.width = (p * 100).toFixed(1) + '%';
  // class activation map: cam = Σ_c w_c A_c ; its mean plus the bias equals the logit exactly
  const A = st.T[st.gapIn], w = st.M.W.subarray(st.fc.w, st.fc.w + st.fc.i), h = A.h, ww = A.w, cam = new Float32Array(h * ww);
  for (let c = 0; c < A.c; c++) for (let i = 0; i < h * ww; i++) cam[i] += w[c] * A.d[c * h * ww + i];
  let mx = 1e-6; for (const v of cam) mx = Math.max(mx, v);
  const t = document.createElement('canvas'); t.width = ww; t.height = h; const tx = t.getContext('2d'), ti = tx.createImageData(ww, h);
  for (let i = 0; i < h * ww; i++) { const a = Math.max(0, cam[i]) / mx; ti.data[i * 4] = 255; ti.data[i * 4 + 1] = 120 + 135 * a; ti.data[i * 4 + 2] = 60 + 180 * a * a; ti.data[i * 4 + 3] = 230 * Math.pow(a, 1.2); }
  tx.putImageData(ti, 0, 0);
  const cc = $('#xpCam').getContext('2d'); cc.clearRect(0, 0, S, S); cc.imageSmoothingEnabled = true; cc.drawImage(t, 0, 0, S, S);
  st.camInfo = { mean: cam.reduce((a, b) => a + b, 0) / cam.length, b: st.M.W[st.fc.b], z };
}

/* ---------------- detail panel ---------------- */
function select(ci, ch) {
  st.sel = { ci, ch }; st.hover = null; stopPlay(); drawStrip(); drawDetail();
  const k = st.cols[ci].kind; if (k === 'conv' || k === 'pool') openExp(ci, ch);
}
function argmax(d, off, n) { let b = 0, v = -Infinity; for (let i = 0; i < n; i++) if (d[off + i] > v) { v = d[off + i]; b = i; } return b; }
function drawDetail() {
  const D = $('#xpDet'), c = st.cols[st.sel.ci], ch = st.sel.ch;
  if (c.kind === 'input') {
    D.innerHTML = `<h4>Input · ${['red', 'green', 'blue'][ch]} channel</h4><p class="sub">Pixel brightness from 0 to 1. The 14-pixel black frame is the zero padding that turns a 100 × 100 Euclid cutout into the 128 × 128 the network expects.</p><div class="det"><div class="bigmap"><canvas id="dBase"></canvas></div><div class="eq">Every first-layer filter looks at all three channels at once, so colour differences — blue lensed arcs around a red elliptical galaxy — are available from the very first layer. Click a map in the <b>Stem conv</b> column to see how they are combined.</div></div>`;
    paintMap($('#dBase'), c.t.d, ch * S * S, S, S, 1, TINT[ch]); return;
  }
  if (c.kind === 'vec' || c.kind === 'out') return drawHead(D, c);
  const t = c.t, n = t.h * t.w;
  if (!st.hover) { const i = argmax(t.d, ch * n, n); st.hover = [Math.floor(i / t.w), i % t.w]; }
  const isConv = c.kind === 'conv', o = c.op;
  D.innerHTML = `<h4>${c.label} · ${isConv ? c.sub : 'max pool'} · channel ${ch}</h4>
    <p class="sub">${isConv ? `${o.k}×${o.k} kernels over ${o.ic} input channels, stride ${o.s}` : `${o.k}×${o.k} window, stride ${o.s}`} → ${t.h} × ${t.w} map. Hover the map, or press play, to move the ${isConv ? 'kernel' : 'window'}.</p>
    <div class="det"><div><div class="bigmap" id="dMap"><canvas id="dBase"></canvas><canvas id="dOver" width="256" height="256"></canvas></div>
    <div class="xtools"><button class="btn" id="dPlay">${st.playing ? 'Pause' : 'Play'}</button><span class="sub" id="dPos" style="margin:0;align-self:center"></span></div></div>
    <div><div class="rowh"><span>input map</span><span>${isConv ? 'kernel' : 'window'}</span><span>${isConv ? 'patch' : ''}</span><span>${isConv ? 'contribution' : ''}</span></div><div class="rows" id="dRows"></div>${isConv ? '<p class="sub" style="margin:8px 0 0">Kernel: <span style="color:#e8e8e5">white = positive weight</span>, <span style="color:#ff8c5a">orange = negative</span>. The orange box marks the window on each input map.</p>' : ''}<div class="eq" id="dEq"></div></div></div>`;
  paintMap($('#dBase'), t.d, ch * n, t.h, t.w, c.max);
  const map = $('#dMap');
  const pos = e => { const r = map.getBoundingClientRect(); return [Math.min(t.h - 1, Math.max(0, Math.floor((e.clientY - r.top) / r.height * t.h))), Math.min(t.w - 1, Math.max(0, Math.floor((e.clientX - r.left) / r.width * t.w)))]; };
  map.addEventListener('pointermove', e => { stopPlay(); st.hover = pos(e); drawMath(); });
  map.addEventListener('pointerdown', e => { stopPlay(); st.hover = pos(e); drawMath(); });
  $('#dPlay').addEventListener('click', () => st.playing ? stopPlay() : startPlay());
  drawMath();
}
function drawMath() {
  const c = st.cols[st.sel.ci], ch = st.sel.ch, t = c.t, o = c.op, [oy, ox] = st.hover, T = st.T;
  const inT = T[o.x], H = inT.h, Wd = inT.w, n = H * Wd, k = o.k, s = o.s, p = o.p, iy0 = oy * s - p, ix0 = ox * s - p;
  // overlay marker on the output map
  const ov = $('#dOver').getContext('2d'); ov.clearRect(0, 0, 256, 256); const cw = 256 / t.w;
  ov.strokeStyle = '#ff8c5a'; ov.lineWidth = 2; ov.strokeRect(ox * cw + 1, oy * cw + 1, Math.max(cw - 2, 2), Math.max(cw - 2, 2));
  $('#dPos').textContent = 'position (' + oy + ', ' + ox + ') = ' + t.d[ch * t.h * t.w + oy * t.w + ox].toFixed(3);
  const inCol = colFor(o.x), vmaxIn = inCol ? (inCol.kind === 'input' ? 1 : inCol.max) : maxOf(inT);
  const patch = (cc) => { const v = []; for (let ky = 0; ky < k; ky++) for (let kx = 0; kx < k; kx++) { const iy = iy0 + ky, ix = ix0 + kx; v.push(iy < 0 || ix < 0 || iy >= H || ix >= Wd ? (c.kind === 'pool' ? -Infinity : 0) : inT.d[cc * n + iy * Wd + ix]); } return v; };
  const inMap = (cv, cc) => { const tmp = document.createElement('canvas'); paintMap(tmp, inT.d, cc * n, H, Wd, vmaxIn, inCol && inCol.kind === 'input' ? TINT[cc] : null); const cx = scaled(cv, tmp, 104); const f = 104 / Wd; cx.strokeStyle = '#ff8c5a'; cx.lineWidth = 2; cx.strokeRect(ix0 * f, iy0 * f, k * f, k * f); };
  if (c.kind === 'pool') {
    const v = patch(ch), best = v.indexOf(Math.max(...v));
    $('#dRows').innerHTML = `<div class="rowx"><canvas id="r0a"></canvas><canvas id="r0b"></canvas><span></span><span class="val">same channel ${ch} of the stem</span></div>`;
    inMap($('#r0a'), ch); patchCanvas($('#r0b'), v.map(q => Number.isFinite(q) ? q : 0), k, 104, vmaxIn, best);
    $('#dEq').innerHTML = `The largest of the ${k * k} values in the window is kept: <b>max = ${Math.max(...v).toFixed(3)}</b>. Pooling has no weights to learn.`;
    return;
  }
  const W = st.M.W, ic = o.ic, contrib = [];
  for (let cc = 0; cc < ic; cc++) { let a = 0; const pv = patch(cc); for (let j = 0; j < k * k; j++) a += W[o.w + ((ch * ic + cc) * k * k) + j] * pv[j]; contrib.push([a, cc, pv]); }
  const total = contrib.reduce((a, q) => a + q[0], 0), bias = W[o.b + ch], skip = o.add ? T[o.add].d[ch * t.h * t.w + oy * t.w + ox] : 0, pre = total + bias + skip;
  const top = contrib.slice().sort((a, b) => Math.abs(b[0]) - Math.abs(a[0])).slice(0, 4), mx = Math.max(1e-6, ...top.map(q => Math.abs(q[0])));
  $('#dRows').innerHTML = top.map((q, j) => `<div class="rowx"><canvas id="r${j}a"></canvas><canvas id="r${j}b"></canvas><canvas id="r${j}c"></canvas><span class="val">${inCol && inCol.kind === 'input' ? ['red', 'green', 'blue'][q[1]] : 'channel ' + q[1]}: <b>${fmt(q[0])}</b><span class="bar"><i style="left:${q[0] >= 0 ? 50 : 50 - 50 * Math.abs(q[0]) / mx}%;width:${50 * Math.abs(q[0]) / mx}%;background:${q[0] >= 0 ? '#e8e8e5' : '#ff8c5a'}"></i></span></span></div>`).join('');
  top.forEach((q, j) => { inMap($('#r' + j + 'a'), q[1]); const kv = []; for (let i = 0; i < k * k; i++) kv.push(W[o.w + ((ch * ic + q[1]) * k * k) + i]); diverge($('#r' + j + 'b'), kv, k, 104, false); patchCanvas($('#r' + j + 'c'), q[2], k, 104, vmaxIn); });
  const out = t.d[ch * t.h * t.w + oy * t.w + ox], others = ic - top.length;
  $('#dEq').innerHTML = `Sum of kernel × patch over all <b>${ic}</b> input channels (${top.length} largest shown, ${others} more): <b>${fmt(total)}</b><br>+ bias (BatchNorm folded in): <b>${fmt(bias)}</b>${o.add ? `<br>+ skip connection (block input${T[o.add] && st.M.g.ops.find(q => q.y === o.add && q.op === 'conv') ? ' after a 1×1 projection' : ''}): <b>${fmt(skip)}</b>` : ''}<br>= <b>${fmt(pre)}</b> → ReLU keeps ${pre > 0 ? 'it' : 'zero'}: <b>${Math.max(0, pre).toFixed(3)}</b> <span style="color:var(--dim)">(stored: ${out.toFixed(3)})</span>`;
}
function drawHead(D, c) {
  const A = st.T[st.gapIn], v = st.T[st.cols.find(q => q.kind === 'vec').tid].d, w = st.M.W.subarray(st.fc.w, st.fc.w + st.fc.i), b = st.M.W[st.fc.b];
  const z = st.T[st.fc.y].d[0], order = [...v.keys()].sort((a, q) => w[q] * v[q] - w[a] * v[a]);
  const pos = order.slice(0, 6), neg = order.slice(-4).reverse(), mx = Math.max(1e-6, ...order.map(k => Math.abs(w[k] * v[k])));
  const row = k => { const zc = w[k] * v[k]; return `<div class="rowx" style="grid-template-columns:52px minmax(0,1fr)"><canvas data-k="${k}"></canvas><span class="val">channel ${k}: mean ${v[k].toFixed(3)} × weight ${w[k].toFixed(3)} = <b>${fmt(zc)}</b><span class="bar"><i style="left:${zc >= 0 ? 50 : 50 - 50 * Math.abs(zc) / mx}%;width:${50 * Math.abs(zc) / mx}%;background:${zc >= 0 ? '#e8e8e5' : '#ff8c5a'}"></i></span></span></div>`; };
  D.innerHTML = `<h4>${c.kind === 'out' ? 'Output · logit and sigmoid' : 'Average pool → weighted sum'}</h4>
    <p class="sub">Each of the 128 final 8 × 8 maps is averaged to one number, multiplied by its learned weight, and the results are summed. White channels push towards “lens”, orange ones away from it.</p>
    <div class="rows">${pos.map(row).join('')}<div class="sub" style="margin:4px 0">…</div>${neg.map(row).join('')}</div>
    <div class="eq">logit z = bias <b>${fmt(b)}</b> + Σ of all 128 contributions <b>${fmt(z - b)}</b> = <b>${fmt(z)}</b><br>P(lens) = 1 / (1 + e<sup>−z</sup>) = <b>${sig(z).toFixed(3)}</b><br><span style="color:var(--dim)">Because pooling is an average, z also equals the mean of the “Where it looks” map plus the bias — that map shows exactly which pixels supply the score.</span></div>`;
  D.querySelectorAll('canvas[data-k]').forEach(cv => { const k = +cv.dataset.k; const tmp = document.createElement('canvas'); let m = 1e-6; for (let i = 0; i < 64; i++) m = Math.max(m, A.d[k * 64 + i]); paintMap(tmp, A.d, k * 64, 8, 8, m); scaled(cv, tmp, 104); });
}
const colFor = tid => st.cols.find(c => c.tid === tid);
const maxOf = t => { let m = 1e-6; for (const v of t.d) if (v > m) m = v; return m; };
let playT = null;
function startPlay() {
  const c = st.cols[st.sel.ci], t = c.t; st.playing = true; $('#dPlay') && ($('#dPlay').textContent = 'Pause');
  let i = st.hover ? st.hover[0] * t.w + st.hover[1] : 0; const step = Math.max(1, Math.round(t.w / 16));
  const tick = () => { if (!st.playing) return; i = (i + step) % (t.h * t.w); st.hover = [Math.floor(i / t.w), i % t.w]; drawMath(); playT = setTimeout(tick, 90); };
  tick();
}
function stopPlay() { st.playing = false; clearTimeout(playT); const b = $('#dPlay'); if (b) b.textContent = 'Play'; }


/* ---------------- expanded, animated view (convolution / pooling) ---------------- */
const X = { open: false, playing: false, p: 0, N: 1, raf: 0, last: 0, tiles: [], ci: -1, ch: -1, detailT: 0 };
function imgData(d, off, h, w, map) { const im = new ImageData(w, h); for (let i = 0; i < h * w; i++) { const c = map(d[off + i]); im.data[i * 4] = c[0]; im.data[i * 4 + 1] = c[1]; im.data[i * 4 + 2] = c[2]; im.data[i * 4 + 3] = 255; } return im; }
const grayMap = (vmax, tint) => v => { const g = Math.pow(Math.max(0, Math.min(1, v / vmax)), .75), t = tint || [255, 255, 255]; return [t[0] * g, t[1] * g, t[2] * g]; };
const divMap = vmax => v => { const a = Math.min(1, Math.abs(v) / vmax); return v >= 0 ? [232 * a, 232 * a, 229 * a] : [255 * a, 140 * a, 90 * a]; };
function convSingle(inT, cc, o, ch) { // one input channel through its own kernel → intermediate map
  const W = st.M.W, k = o.k, s = o.s, p = o.p, H = inT.h, Wd = inT.w, OH = Math.floor((H + 2 * p - k) / s) + 1, OW = Math.floor((Wd + 2 * p - k) / s) + 1;
  const out = new Float32Array(OH * OW), wb = o.w + (ch * o.ic + cc) * k * k, xb = cc * H * Wd;
  for (let oy = 0; oy < OH; oy++) for (let ox = 0; ox < OW; ox++) { let a = 0; for (let ky = 0; ky < k; ky++) { const iy = oy * s - p + ky; if (iy < 0 || iy >= H) continue; for (let kx = 0; kx < k; kx++) { const ix = ox * s - p + kx; if (ix < 0 || ix >= Wd) continue; a += W[wb + ky * k + kx] * inT.d[xb + iy * Wd + ix]; } } out[oy * OW + ox] = a; }
  return out;
}
function openExp(ci, ch) {
  const c = st.cols[ci], o = c.op, T = st.T, t = c.t, inT = T[o.x], inCol = colFor(o.x), E = $('#xpExp');
  X.open = true; X.ci = ci; X.ch = ch; X.N = t.h * t.w; X.p = 0; X.tiles = []; stopExp();
  $('#xpStrip').style.display = 'none'; E.hidden = false;
  const isConv = c.kind === 'conv', tile = isConv ? 58 : 150, gap = 10, rowH = tile + gap, top = 54;
  let inputs, inter = [], rest = null, vInter = 1e-6;
  if (isConv) {
    const all = []; for (let cc = 0; cc < o.ic; cc++) { const m = convSingle(inT, cc, o, ch); let e = 0; for (const v of m) e += Math.abs(v); all.push({ cc, m, e }); }
    all.sort((a, b) => b.e - a.e); const shown = all.slice(0, Math.min(8, all.length)); inter = shown;
    if (all.length > shown.length) { const r = new Float32Array(X.N); for (const q of all.slice(shown.length)) for (let i = 0; i < X.N; i++) r[i] += q.m[i]; rest = { m: r, n: all.length - shown.length }; }
    inputs = shown.map(q => q.cc);
    for (const q of shown) for (const v of q.m) vInter = Math.max(vInter, Math.abs(v)); if (rest) for (const v of rest.m) vInter = Math.max(vInter, Math.abs(v));
  } else inputs = [ch];
  const rows = inputs.length + (rest ? 1 : 0), xIn = 6, xInt = 190, xPlus = isConv ? 430 : 330, xRelu = 520, xOut = isConv ? 610 : 450, outS = 150;
  const midY = Math.max(top + (rows * rowH - gap) / 2, top + outS / 2), H = Math.max(top + rows * rowH + 46, midY + outS / 2 + 44);
  const _unused = 0, vIn = inCol ? (inCol.kind === 'input' ? 1 : inCol.max) : 1, tintIn = inCol && inCol.kind === 'input';
  const bias = isConv ? st.M.W[o.b + ch] : 0;
  let html = `<div class="exp-bar"><h5>${isConv ? c.label + ' · ' + c.sub : 'Max pool ' + o.k + '×' + o.k + ', stride ' + o.s} · channel ${ch}</h5>
    <button class="btn" id="eBack">← All layers</button><button class="btn" id="ePlay">Play</button><button class="btn" id="eEnd">Skip to end</button>
    <span class="pos" id="ePos"></span></div><div class="exp-stage" id="eStage" style="height:${H}px;width:${xOut + outS + 20}px;margin:0 auto">`;
  html += `<div class="chead" style="left:${xIn}px;width:${tile + 60}px;text-align:left">${inCol ? inCol.label : 'Input'}<small>${inCol ? inCol.sub : ''} · ${inT.c} × ${inT.h}²</small></div>`;
  if (isConv) html += `<div class="chead" style="left:${xInt - 20}px;width:${tile + 40}px">Intermediate<small>channel ⊛ kernel</small></div>`;
  html += `<div class="chead" style="left:${xOut}px;width:${outS}px">${c.label}<small>channel ${ch} · ${t.h} × ${t.w}</small></div>`;
  inputs.forEach((cc, r) => {
    const y = top + r * rowH;
    html += `<div class="tile" data-role="in" data-i="${r}" style="left:${xIn}px;top:${y}px;width:${tile}px;height:${tile}px"><canvas></canvas><div class="win"></div></div>`;
    html += `<div class="tlab" style="left:${xIn + tile + 6}px;top:${y + tile / 2 - 7}px">${tintIn ? ['R', 'G', 'B'][cc] : 'ch ' + cc}</div>`;
    if (isConv) html += `<div class="tile" data-role="mid" data-i="${r}" style="left:${xInt}px;top:${y}px;width:${tile}px;height:${tile}px"><canvas></canvas><div class="cell"></div></div>`;
  });
  if (rest) { const y = top + inputs.length * rowH; html += `<div class="nlab" style="left:${xIn}px;top:${y + 8}px;width:${tile + 60}px;text-align:left">+ ${rest.n} more<br>input channels</div><div class="tile" data-role="rest" style="left:${xInt}px;top:${y}px;width:${tile}px;height:${tile}px"><canvas></canvas><div class="cell"></div></div>`; }
  const pr = 17;
  if (isConv) {
    html += `<div class="node" style="left:${xPlus - pr}px;top:${midY - pr}px;width:${2 * pr}px;height:${2 * pr}px">+</div>`;
    html += `<div class="nlab" style="left:${xPlus - 50}px;top:${midY - pr - 58}px;width:100px">bias<br><b style="color:#e8e8e5">${fmt(bias)}</b></div>`;
    if (o.add) html += `<div class="nlab" style="left:${xPlus - 55}px;top:${midY + pr + 12}px;width:110px">+ skip connection<br><span id="eSkip">from block input</span></div>`;
    html += `<div class="node pill" style="left:${xRelu - 26}px;top:${midY - 13}px;height:26px">ReLU</div>`;
  } else html += `<div class="node pill" style="left:${xPlus - 30}px;top:${midY - 13}px;height:26px">max ${o.k}×${o.k}</div>`;
  html += `<div class="tile" data-role="out" style="left:${xOut}px;top:${midY - outS / 2}px;width:${outS}px;height:${outS}px"><canvas></canvas><div class="cell"></div></div>`;
  const ly = top + rows * rowH + 6;
  if (isConv) html += `<div class="legend2" style="left:${xInt - 20}px;top:${ly}px;width:${tile + 40}px;background:linear-gradient(90deg,#ff8c5a,#000 50%,#e8e8e5)"></div><div class="tlab" style="left:${xInt - 20}px;top:${ly + 9}px">${(-vInter).toFixed(2)}</div><div class="tlab" style="left:${xInt + tile + 20}px;top:${ly + 9}px;transform:translateX(-100%)">${vInter.toFixed(2)}</div>`;
  html += `<div class="legend2" style="left:${xOut}px;top:${midY + outS / 2 + 10}px;width:${outS}px;background:linear-gradient(90deg,#000,#fff)"></div><div class="tlab" style="left:${xOut}px;top:${midY + outS / 2 + 19}px">0</div><div class="tlab" style="left:${xOut + outS}px;top:${midY + outS / 2 + 19}px;transform:translateX(-100%)">${c.max.toFixed(2)}</div>`;
  // connector lines
  let svg = `<svg width="${xOut + outS + 20}" height="${H}">`;
  const curve = (x1, y1, x2, y2, cls, col) => `<path class="${cls}" d="M${x1},${y1} C${(x1 + x2) / 2},${y1} ${(x1 + x2) / 2},${y2} ${x2},${y2}" fill="none" stroke="${col}" stroke-width="1.2" stroke-dasharray="4 3"/>`;
  inputs.forEach((cc, r) => { const y = top + r * rowH + tile / 2; if (isConv) { svg += `<line x1="${xIn + tile + 40}" y1="${y}" x2="${xInt}" y2="${y}" stroke="#4a4a48" stroke-dasharray="3 3"/>`; svg += curve(xInt + tile, y, xPlus - pr, midY, 'edge', '#8d8d8a'); } else svg += curve(xIn + tile + 40, y, xPlus - 30, midY, 'edge', '#8d8d8a'); });
  if (rest) svg += curve(xInt + tile, top + inputs.length * rowH + tile / 2, xPlus - pr, midY, 'edge', '#8d8d8a');
  if (isConv) { svg += `<line x1="${xPlus}" y1="${midY - pr - 18}" x2="${xPlus}" y2="${midY - pr}" stroke="#8d8d8a"/>`; if (o.add) svg += `<line x1="${xPlus}" y1="${midY + pr}" x2="${xPlus}" y2="${midY + pr + 12}" stroke="#8d8d8a"/>`; svg += `<line x1="${xPlus + pr}" y1="${midY}" x2="${xRelu - 26}" y2="${midY}" stroke="#bdbdba"/><line x1="${xRelu + 26}" y1="${midY}" x2="${xOut}" y2="${midY}" stroke="#bdbdba" marker-end=""/>`; }
  else svg += `<line x1="${xPlus + 30}" y1="${midY}" x2="${xOut}" y2="${midY}" stroke="#bdbdba"/>`;
  E.innerHTML = html + svg + '</svg></div>';
  // fill tiles
  const outIm = imgData(t.d, ch * X.N, t.h, t.w, grayMap(c.max));
  E.querySelectorAll('.tile').forEach(el => {
    const role = el.dataset.role, i = +el.dataset.i, cv = el.querySelector('canvas');
    if (role === 'in') { const cc = inputs[i]; cv.width = inT.w; cv.height = inT.h; cv.getContext('2d').putImageData(imgData(inT.d, cc * inT.h * inT.w, inT.h, inT.w, grayMap(vIn, tintIn ? TINT[cc] : null)), 0, 0); X.tiles.push({ el, role, win: el.querySelector('.win'), W: inT.w, H: inT.h }); }
    else { cv.width = t.w; cv.height = t.h; const im = role === 'out' ? outIm : imgData(role === 'rest' ? rest.m : inter[i].m, 0, t.h, t.w, divMap(vInter)); X.tiles.push({ el, role, cv, ctx: cv.getContext('2d'), im, cell: el.querySelector('.cell'), W: t.w, H: t.h }); }
  });
  X.op = o; X.t = t;
  $('#eBack').addEventListener('click', closeExp);
  $('#ePlay').addEventListener('click', () => X.playing ? stopExp() : playExp());
  $('#eEnd').addEventListener('click', () => { stopExp(); X.p = X.N; renderExp(); });
  const outTile = E.querySelector('.tile[data-role="out"]');
  outTile.addEventListener('pointermove', e => { stopExp(); const r = outTile.getBoundingClientRect(); const oy = Math.min(t.h - 1, Math.floor((e.clientY - r.top) / r.height * t.h)), ox = Math.min(t.w - 1, Math.floor((e.clientX - r.left) / r.width * t.w)); X.p = oy * t.w + ox + 1; renderExp(); });
  renderExp(); playExp();
}
function renderExp() {
  const t = X.t, o = X.op, done = Math.min(X.p, X.N), cur = Math.max(0, Math.min(X.N - 1, X.p - 1)), oy = Math.floor(cur / t.w), ox = cur % t.w;
  for (const q of X.tiles) {
    if (q.role === 'in') { const iy = oy * o.s - o.p, ix = ox * o.s - o.p; Object.assign(q.win.style, { left: ix / q.W * 100 + '%', top: iy / q.H * 100 + '%', width: o.k / q.W * 100 + '%', height: o.k / q.H * 100 + '%', display: X.p >= X.N && !X.playing ? 'none' : '' }); continue; }
    q.ctx.clearRect(0, 0, q.W, q.H);
    const rowsDone = Math.floor(done / q.W), part = done % q.W;
    if (rowsDone > 0) q.ctx.putImageData(q.im, 0, 0, 0, 0, q.W, rowsDone);
    if (part && rowsDone < q.H) q.ctx.putImageData(q.im, 0, 0, 0, rowsDone, part, 1);
    Object.assign(q.cell.style, { left: ox / q.W * 100 + '%', top: oy / q.H * 100 + '%', width: 100 / q.W + '%', height: 100 / q.H + '%', display: X.p >= X.N && !X.playing ? 'none' : '' });
  }
  const v = t.d[X.ch * X.N + cur];
  $('#ePos').textContent = X.p >= X.N && !X.playing ? 'complete · ' + X.N + ' positions' : 'position (' + oy + ', ' + ox + ') → ' + v.toFixed(3);
  if (o.add) { const s = $('#eSkip'); if (s) s.textContent = 'here ' + fmt(st.T[o.add].d[X.ch * X.N + cur]); }
  const now = performance.now();
  if (st.sel && st.sel.ci === X.ci && $('#dRows') && now - X.detailT > 140) { X.detailT = now; st.hover = [oy, ox]; drawMath(); }
}
function playExp() {
  if (X.p >= X.N) X.p = 0;
  X.playing = true; const b = $('#ePlay'); if (b) b.textContent = 'Pause';
  $$('#eStage .edge').forEach(e => e.classList.add('flow'));
  const rate = X.N / 6; X.last = performance.now();
  const tick = now => { if (!X.playing) return; const dt = Math.min(0.1, (now - X.last) / 1000); X.last = now; X.acc = (X.acc || 0) + rate * dt; const step = Math.floor(X.acc); if (step) { X.acc -= step; X.p = Math.min(X.N, X.p + step); renderExp(); } if (X.p >= X.N) { stopExp(); renderExp(); return; } X.raf = requestAnimationFrame(tick); };
  X.raf = requestAnimationFrame(tick);
}
function stopExp() { X.playing = false; cancelAnimationFrame(X.raf); const b = $('#ePlay'); if (b) b.textContent = 'Play'; $$('#eStage .edge').forEach(e => e.classList.remove('flow')); }
function closeExp() { stopExp(); X.open = false; $('#xpExp').hidden = true; $('#xpStrip').style.display = ''; requestAnimationFrame(() => { $$('#xpStrip svg.links').forEach(s => s.remove()); drawLinks(); }); }

/* ---------------- brush, CAM, upload ---------------- */
const inBox = $('#xpIn');
let painting = false, dirty = false;
function paintAt(e) {
  const r = inBox.getBoundingClientRect(), cx = (e.clientX - r.left) / r.width * S, cy = (e.clientY - r.top) / r.height * S, R = 5;
  for (let y = Math.floor(cy - R); y <= cy + R; y++) for (let x = Math.floor(cx - R); x <= cx + R; x++) {
    if (x < 0 || y < 0 || x >= S || y >= S || (x - cx) ** 2 + (y - cy) ** 2 > R * R) continue;
    for (let c = 0; c < 3; c++) st.x[c * S * S + y * S + x] = st.med[c];
  }
  dirty = true; const cv = $('#xpImg').getContext('2d'), im = cv.getImageData(0, 0, S, S);
  for (let i = 0; i < S * S; i++) for (let c = 0; c < 3; c++) im.data[i * 4 + c] = Math.min(255, st.x[c * S * S + i] * 255);
  cv.putImageData(im, 0, 0);
}
inBox.addEventListener('pointerdown', e => { if (!st.brush || !st.x) return; painting = true; inBox.setPointerCapture(e.pointerId); paintAt(e); });
inBox.addEventListener('pointermove', e => { if (painting) paintAt(e); });
const endPaint = () => { if (!painting) return; painting = false; if (dirty) { dirty = false; st.hover = null; run(); } };
inBox.addEventListener('pointerup', endPaint); inBox.addEventListener('pointercancel', endPaint);
$('#xpBrush').addEventListener('click', e => { st.brush = !st.brush; e.currentTarget.setAttribute('aria-pressed', st.brush); inBox.classList.toggle('brush', st.brush); $('#xpHint').textContent = st.brush ? 'Paint over the blue arcs, then release to rerun the network.' : 'Turn on the brush and paint over the arcs.'; });
$('#xpCamB').addEventListener('click', e => { st.cam = !st.cam; e.currentTarget.setAttribute('aria-pressed', st.cam); $('#xpCam').style.opacity = st.cam ? '1' : '0'; });
$('#xpReset').addEventListener('click', () => { if (st.x0) { st.x = st.x0.slice(); st.hover = null; run(); } });
$('#xpUp').addEventListener('click', () => $('#xpFile').click());
$('#xpFile').addEventListener('change', e => {
  const f = e.target.files[0]; if (!f) return; const url = URL.createObjectURL(f), img = new Image();
  img.onload = () => { $$('#xpPicks button').forEach(b => b.setAttribute('aria-pressed', 'false')); setInput(imageToTensor(img, Math.max(img.width, img.height) > S ? 100 : null)); URL.revokeObjectURL(url); };
  img.onerror = () => { $('#xpHint').textContent = 'That file could not be read as an image.'; };
  img.src = url; e.target.value = '';
});

/* ---------------- start when the section comes into view ---------------- */
$('#xpPicks').innerHTML = PICKS.map((p, i) => `<button aria-pressed="${i === 0}" aria-label="${p.name}"><img src="${p.src}" alt=""></button>`).join('');
$$('#xpPicks button').forEach((b, i) => b.addEventListener('click', () => loadPick(i)));
let started = false;
const startIO = new IntersectionObserver(async es => {
  if (started || !es.some(x => x.isIntersecting)) return; started = true; startIO.disconnect();
  try { await ensureModel(); loadPick(0); }
  catch (err) { $('#xpLoad').textContent = 'The model could not be loaded: ' + err.message; }
}, { rootMargin: '300px' });
startIO.observe($('#explain'));
const linkRO = new ResizeObserver(() => { if (st.T) requestAnimationFrame(() => { $$('#xpStrip svg.links').forEach(s => s.remove()); drawLinks(); }); });
linkRO.observe($('#xpWrap'));
}
