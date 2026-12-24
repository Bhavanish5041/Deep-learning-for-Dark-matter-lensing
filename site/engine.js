/* Dark Matter Lensing — in-browser inference engine (Web Worker).
 * Runs the repository's trained checkpoints, converted to a flat op graph with
 * BatchNorm folded into convolutions and D4 group filters pre-expanded.
 * Messages in:  {type:'load', id, graph, buf}   {type:'run', job, id, x, rot}
 * Messages out: {type:'loaded', id}  {type:'out', job, id, logit, rot}  {type:'error', ...}
 */
'use strict';
const MODELS = {};

/* ---------- fp16 -> fp32 ---------- */
function half2float(u16) {
  const out = new Float32Array(u16.length);
  const f = new Float32Array(1), i = new Uint32Array(f.buffer);
  for (let n = 0; n < u16.length; n++) {
    const h = u16[n], s = (h & 0x8000) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    if (e === 0) { out[n] = (s ? -1 : 1) * m * 5.960464477539063e-8; continue; }
    if (e === 31) { i[0] = s | 0x7f800000 | (m << 13); out[n] = f[0]; continue; }
    i[0] = s | ((e + 112) << 23) | (m << 13); out[n] = f[0];
  }
  return out;
}

/* ---------- ops ---------- */
function erf(x) { // Abramowitz & Stegun 7.1.26, |err| < 1.5e-7
  const s = x < 0 ? -1 : 1; x = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * x);
  const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
  return s * y;
}
const gelu = v => 0.5 * v * (1 + erf(v * 0.7071067811865476));

function conv(t, o, W) {
  const C = t.c, H = t.h, Wd = t.w, k = o.k, s = o.s, p = o.p, oc = o.oc;
  const OH = Math.floor((H + 2 * p - k) / s) + 1, OW = Math.floor((Wd + 2 * p - k) / s) + 1, N = OH * OW;
  const K = C * k * k;
  // im2col: cols[j*N + n]
  const cols = new Float32Array(K * N), x = t.d;
  for (let c = 0; c < C; c++) for (let ky = 0; ky < k; ky++) for (let kx = 0; kx < k; kx++) {
    const j = (c * k + ky) * k + kx, base = j * N, xb = c * H * Wd;
    for (let oy = 0; oy < OH; oy++) {
      const iy = oy * s - p + ky; if (iy < 0 || iy >= H) continue;
      const row = xb + iy * Wd, ob = base + oy * OW;
      for (let ox = 0; ox < OW; ox++) { const ix = ox * s - p + kx; if (ix >= 0 && ix < Wd) cols[ob + ox] = x[row + ix]; }
    }
  }
  const out = new Float32Array(oc * N), w = W.subarray(o.w, o.w + oc * K), b = W.subarray(o.b, o.b + oc);
  let m = 0;
  for (; m + 4 <= oc; m += 4) { // 4 output channels per pass: each column row read once
    const o0 = m * N, o1 = o0 + N, o2 = o1 + N, o3 = o2 + N;
    const b0 = b[m], b1 = b[m + 1], b2 = b[m + 2], b3 = b[m + 3];
    for (let n = 0; n < N; n++) { out[o0 + n] = b0; out[o1 + n] = b1; out[o2 + n] = b2; out[o3 + n] = b3; }
    const w0 = m * K, w1 = w0 + K, w2 = w1 + K, w3 = w2 + K;
    for (let j = 0; j < K; j++) {
      const a0 = w[w0 + j], a1 = w[w1 + j], a2 = w[w2 + j], a3 = w[w3 + j], cb = j * N;
      for (let n = 0; n < N; n++) { const v = cols[cb + n]; out[o0 + n] += a0 * v; out[o1 + n] += a1 * v; out[o2 + n] += a2 * v; out[o3 + n] += a3 * v; }
    }
  }
  for (; m < oc; m++) {
    const ob = m * N, wb = m * K;
    for (let n = 0; n < N; n++) out[ob + n] = b[m];
    for (let j = 0; j < K; j++) { const a = w[wb + j], cb = j * N; if (a !== 0) for (let n = 0; n < N; n++) out[ob + n] += a * cols[cb + n]; }
  }
  return { c: oc, h: OH, w: OW, d: out };
}

function maxpool(t, o) {
  const { c: C, h: H, w: Wd, d: x } = t, k = o.k, s = o.s, p = o.p;
  const OH = Math.floor((H + 2 * p - k) / s) + 1, OW = Math.floor((Wd + 2 * p - k) / s) + 1;
  const out = new Float32Array(C * OH * OW);
  for (let c = 0; c < C; c++) for (let oy = 0; oy < OH; oy++) for (let ox = 0; ox < OW; ox++) {
    let mx = -Infinity;
    for (let ky = 0; ky < k; ky++) {
      const iy = oy * s - p + ky; if (iy < 0 || iy >= H) continue;
      for (let kx = 0; kx < k; kx++) { const ix = ox * s - p + kx; if (ix < 0 || ix >= Wd) continue; const v = x[(c * H + iy) * Wd + ix]; if (v > mx) mx = v; }
    }
    out[(c * OH + oy) * OW + ox] = mx;
  }
  return { c: C, h: OH, w: OW, d: out };
}

function layernorm(t, N, D, w, b) {
  const out = new Float32Array(N * D);
  for (let n = 0; n < N; n++) {
    let mu = 0; for (let d = 0; d < D; d++) mu += t[n * D + d]; mu /= D;
    let v = 0; for (let d = 0; d < D; d++) { const q = t[n * D + d] - mu; v += q * q; } v /= D;
    const r = 1 / Math.sqrt(v + 1e-5);
    for (let d = 0; d < D; d++) out[n * D + d] = (t[n * D + d] - mu) * r * w[d] + b[d];
  }
  return out;
}
function linear(x, N, I, Wt, O, bias) { // x (N,I) · Wt(O,I)^T + b
  const out = new Float32Array(N * O);
  for (let n = 0; n < N; n++) for (let o = 0; o < O; o++) {
    let s = bias[o]; const xb = n * I, wb = o * I;
    for (let i = 0; i < I; i++) s += x[xb + i] * Wt[wb + i];
    out[n * O + o] = s;
  }
  return out;
}

function vit(t, o, W) {
  const D = o.D, N = t.h * t.w, H = o.heads, dh = D / H, F = o.ff, P = (off, n) => W.subarray(off, off + n);
  let x = new Float32Array(N * D);
  const pos = P(o.pos, N * D);
  for (let n = 0; n < N; n++) for (let d = 0; d < D; d++) x[n * D + d] = t.d[d * N + n] + pos[n * D + d];
  const sc = new Float32Array(N), scale = 1 / Math.sqrt(dh);
  for (const L of o.layers) {
    const h = layernorm(x, N, D, P(L.n1w, D), P(L.n1b, D));
    const qkv = linear(h, N, D, P(L.qkvw, 3 * D * D), 3 * D, P(L.qkvb, 3 * D));
    const att = new Float32Array(N * D);
    for (let hd = 0; hd < H; hd++) {
      const qo = hd * dh, ko = D + hd * dh, vo = 2 * D + hd * dh;
      for (let i = 0; i < N; i++) {
        let mx = -Infinity;
        for (let j = 0; j < N; j++) {
          let s = 0; for (let d = 0; d < dh; d++) s += qkv[i * 3 * D + qo + d] * qkv[j * 3 * D + ko + d];
          s *= scale; sc[j] = s; if (s > mx) mx = s;
        }
        let z = 0; for (let j = 0; j < N; j++) { sc[j] = Math.exp(sc[j] - mx); z += sc[j]; }
        for (let j = 0; j < N; j++) { const a = sc[j] / z; if (a === 0) continue; const vb = j * 3 * D + vo; for (let d = 0; d < dh; d++) att[i * D + qo + d] += a * qkv[vb + d]; }
      }
    }
    const pr = linear(att, N, D, P(L.ow, D * D), D, P(L.ob, D));
    for (let i = 0; i < N * D; i++) x[i] += pr[i];
    const h2 = layernorm(x, N, D, P(L.n2w, D), P(L.n2b, D));
    const f1 = linear(h2, N, D, P(L.f1w, F * D), F, P(L.f1b, F));
    for (let i = 0; i < f1.length; i++) f1[i] = gelu(f1[i]);
    const f2 = linear(f1, N, F, P(L.f2w, D * F), D, P(L.f2b, D));
    for (let i = 0; i < N * D; i++) x[i] += f2[i];
  }
  x = layernorm(x, N, D, P(o.nw, D), P(o.nb, D));
  const pw = P(o.pw, D), pb = W[o.pb], a = new Float32Array(N);
  let mx = -Infinity;
  for (let n = 0; n < N; n++) { let s = pb; for (let d = 0; d < D; d++) s += x[n * D + d] * pw[d]; a[n] = s; if (s > mx) mx = s; }
  let z = 0; for (let n = 0; n < N; n++) { a[n] = Math.exp(a[n] - mx); z += a[n]; }
  const pooled = new Float32Array(D);
  for (let n = 0; n < N; n++) { const q = a[n] / z; for (let d = 0; d < D; d++) pooled[d] += q * x[n * D + d]; }
  return { c: D, h: 1, w: 1, d: pooled };
}

function forward(M, x, trace) {
  const W = M.W, T = { in: { c: M.g.in_ch, h: M.g.size, w: M.g.size, d: x } };
  let last;
  for (const o of M.g.ops) {
    const t = T[o.x]; let y;
    if (o.op === 'conv') {
      y = conv(t, o, W);
      const d = y.d;
      if (o.add) { const r = T[o.add].d; for (let i = 0; i < d.length; i++) d[i] += r[i]; }
      if (o.act === 'relu') { for (let i = 0; i < d.length; i++) if (d[i] < 0) d[i] = 0; }
      else if (o.act === 'gelu') { for (let i = 0; i < d.length; i++) d[i] = gelu(d[i]); }
    } else if (o.op === 'maxpool') y = maxpool(t, o);
    else if (o.op === 'gmax') {
      const G = o.gsize, C = t.c / G, S = t.h * t.w, d = new Float32Array(C * S);
      for (let c = 0; c < C; c++) for (let s = 0; s < S; s++) { let mx = -Infinity; for (let g = 0; g < G; g++) { const v = t.d[(c * G + g) * S + s]; if (v > mx) mx = v; } d[c * S + s] = mx; }
      y = { c: C, h: t.h, w: t.w, d };
    } else if (o.op === 'gap') {
      const S = t.h * t.w, d = new Float32Array(t.c);
      for (let c = 0; c < t.c; c++) { let s = 0; for (let i = 0; i < S; i++) s += t.d[c * S + i]; d[c] = s / S; }
      y = { c: t.c, h: 1, w: 1, d };
    } else if (o.op === 'fc') {
      let s = W[o.b]; for (let i = 0; i < o.i; i++) s += W[o.w + i] * t.d[i];
      y = { c: 1, h: 1, w: 1, d: new Float32Array([s]) };
    } else if (o.op === 'vit') y = vit(t, o, W);
    T[o.y] = y; last = y;
  }
  return trace ? T : last.d[0];
}

function rot90(x, C, S) { // np.rot90(k=1, axes=(-2,-1)): out[i][j] = in[j][S-1-i]
  const out = new Float32Array(x.length);
  for (let c = 0; c < C; c++) for (let i = 0; i < S; i++) for (let j = 0; j < S; j++) out[(c * S + i) * S + j] = x[(c * S + j) * S + (S - 1 - i)];
  return out;
}

const IN_WORKER = typeof WorkerGlobalScope !== 'undefined' && self instanceof WorkerGlobalScope;
if (!IN_WORKER) self.DMLEngine = { half2float, forward, conv, maxpool, gelu };
if (IN_WORKER) self.onmessage = e => {
  const m = e.data;
  try {
    if (m.type === 'load') {
      MODELS[m.id] = { g: m.graph, W: half2float(new Uint16Array(m.buf)) };
      self.postMessage({ type: 'loaded', id: m.id });
    } else if (m.type === 'run') {
      // One cutout through every requested model (optionally also rotated by 90°)
      const logits = {}, t0 = Date.now();
      let xr = null;
      for (const id of m.ids) {
        const M = MODELS[id];
        if (!M) throw new Error('model not loaded: ' + id);
        const a = forward(M, m.x);
        let b = null;
        if (m.rot) { if (!xr) xr = rot90(m.x, M.g.in_ch, M.g.size); b = forward(M, xr); }
        logits[id] = [a, b];
      }
      self.postMessage({ type: 'out', job: m.job, logits, ms: Date.now() - t0 });
    } else if (m.type === 'unload') { delete MODELS[m.id]; }
  } catch (err) {
    self.postMessage({ type: 'error', job: m.job, id: m.id, message: String(err && err.message || err) });
  }
};
