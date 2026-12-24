/* Dark Matter Lensing — upload → unpack → preprocess → infer → evaluate.
 * Everything runs in the visitor's browser; no file leaves the device.
 * Exposes window.DML = { unpackInputs, buildSamples, fitNormalizer, prepare, Runner, metrics, MODELS }.
 */
(function () {
'use strict';

/* ================================================================== model catalogue */
const MODELS = [
  { id: 'eclipse_compact', fam: 'eclipse', name: 'CompactResNet + D4', mb: 1.4, def: true, auc: .7726 },
  { id: 'eclipse_equivariant', fam: 'eclipse', name: 'D4EquivariantResNet', mb: 22.2, def: true, auc: .8981, slow: true },
  { id: 'eclipse_vit', fam: 'eclipse', name: 'LensViT + D4', mb: 1.3, def: true, auc: .7365 },
  { id: 'eclipse_resnet18', fam: 'eclipse', name: 'ResNet-18 + D4', mb: 22.3, def: false, auc: .8128 },
  { id: 'legacy_compact', fam: 'legacy', name: 'CompactResNet + D4', mb: 1.4, def: true, auc: .9459 },
  { id: 'legacy_compact_field', fam: 'legacy', name: 'CompactResNet, field-trained', mb: 1.4, def: true, auc: .9045 },
  { id: 'legacy_equivariant', fam: 'legacy', name: 'D4EquivariantResNet', mb: 5.6, def: true, auc: .9008 },
  { id: 'legacy_vit', fam: 'legacy', name: 'LensViT + D4', mb: 1.3, def: true, auc: .9703 },
  { id: 'legacy_resnet18', fam: 'legacy', name: 'ResNet-18 + D4', mb: 22.3, def: false, auc: .9467 }
];

/* ================================================================== byte helpers */
const td = new TextDecoder('latin1');
const str = (u8, a, b) => { let s = td.decode(u8.subarray(a, b)); const z = s.indexOf('\0'); return z >= 0 ? s.slice(0, z) : s; };
async function streamThrough(u8, fmt) {
  if (typeof DecompressionStream === 'undefined') throw new Error('This browser cannot decompress ' + fmt + ' files (DecompressionStream missing). Try a recent Chrome, Edge, Firefox or Safari.');
  const s = new Blob([u8]).stream().pipeThrough(new DecompressionStream(fmt));
  return new Uint8Array(await new Response(s).arrayBuffer());
}
const gunzip = u8 => streamThrough(u8, 'gzip');
const inflateRaw = u8 => streamThrough(u8, 'deflate-raw');
const isGz = u8 => u8[0] === 0x1f && u8[1] === 0x8b;
const isZip = u8 => u8[0] === 0x50 && u8[1] === 0x4b && (u8[2] === 3 || u8[2] === 5);
const isTar = u8 => u8.length >= 512 && str(u8, 257, 262) === 'ustar' || (u8.length >= 512 && /^[0-7 \0]{7,}/.test(str(u8, 100, 108)) && tarSum(u8));
function tarSum(u8) { // verify header checksum for old-style tars
  let s = 0; for (let i = 0; i < 512; i++) s += (i >= 148 && i < 156) ? 32 : u8[i];
  return parseInt(str(u8, 148, 156).trim(), 8) === s;
}
const ext = n => { const m = n.toLowerCase().match(/\.([a-z0-9]+)$/); return m ? m[1] : ''; };
const base = n => n.split('/').pop();

/* ================================================================== archives */
function parseTar(u8) {
  const out = []; let p = 0, longName = null, paxName = null;
  while (p + 512 <= u8.length) {
    if (u8[p] === 0 && u8[p + 1] === 0) break;
    let name = str(u8, p, p + 100);
    const size = parseInt(str(u8, p + 124, p + 136).trim() || '0', 8) || 0;
    const type = String.fromCharCode(u8[p + 156] || 48);
    if (str(u8, p + 257, p + 262) === 'ustar') { const pre = str(u8, p + 345, p + 500); if (pre) name = pre + '/' + name; }
    const data = u8.subarray(p + 512, p + 512 + size);
    if (type === 'L') longName = str(data, 0, size);
    else if (type === 'x') {
      const t = new TextDecoder().decode(data); const m = t.match(/\d+ path=([^\n]*)\n/); if (m) paxName = m[1];
    } else if (type === '0' || type === '\0' || type === '7') {
      out.push({ path: paxName || longName || name, data });
      longName = paxName = null;
    } else { longName = paxName = null; }
    p += 512 + Math.ceil(size / 512) * 512;
  }
  return out;
}
async function parseZip(u8) {
  const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  let e = -1;
  for (let i = u8.length - 22; i >= Math.max(0, u8.length - 66000); i--) if (dv.getUint32(i, true) === 0x06054b50) { e = i; break; }
  if (e < 0) throw new Error('ZIP central directory not found (file may be truncated)');
  const n = dv.getUint16(e + 10, true); let c = dv.getUint32(e + 16, true);
  if (c === 0xffffffff) throw new Error('ZIP64 archives are not supported — please re-zip or use .tar.gz');
  const out = [];
  for (let k = 0; k < n; k++) {
    if (dv.getUint32(c, true) !== 0x02014b50) break;
    const flags = dv.getUint16(c + 8, true), method = dv.getUint16(c + 10, true);
    const csize = dv.getUint32(c + 20, true), nlen = dv.getUint16(c + 28, true), xlen = dv.getUint16(c + 30, true), clen = dv.getUint16(c + 32, true);
    const loc = dv.getUint32(c + 42, true);
    const name = new TextDecoder().decode(u8.subarray(c + 46, c + 46 + nlen));
    c += 46 + nlen + xlen + clen;
    if (name.endsWith('/')) continue;
    if (flags & 1) { out.push({ path: name, skip: 'encrypted ZIP entry' }); continue; }
    const ds = loc + 30 + dv.getUint16(loc + 26, true) + dv.getUint16(loc + 28, true);
    const raw = u8.subarray(ds, ds + csize);
    if (method === 0) out.push({ path: name, data: raw });
    else if (method === 8) out.push({ path: name, data: await inflateRaw(raw) });
    else out.push({ path: name, skip: 'unsupported ZIP compression (method ' + method + ')' });
  }
  return out;
}
/* Recursively expand archives into plain files. */
async function expand(path, u8, depth, log) {
  const lower = path.toLowerCase();
  if (depth > 3) return [{ path, data: u8 }];
  if (isZip(u8)) {
    log.archives.push(path);
    const items = await parseZip(u8); const out = [];
    for (const it of items) { if (it.skip) { log.skipped.push([it.path, it.skip]); continue; } out.push(...await expand(it.path, it.data, depth + 1, log)); }
    return out;
  }
  if (isGz(u8)) {
    const raw = await gunzip(u8);
    const inner = path.replace(/\.(tgz)$/i, '.tar').replace(/\.gz$/i, '');
    return expand(inner, raw, depth + 1, log);
  }
  if (/\.(bz2|xz|7z|rar|zst|lz|lzma)$/i.test(lower)) { log.skipped.push([path, 'compression format not supported in the browser — use .zip or .tar.gz']); return []; }
  if (/\.tar$/i.test(lower) || isTar(u8)) {
    log.archives.push(path);
    const out = [];
    for (const it of parseTar(u8)) out.push(...await expand(it.path, it.data, depth + 1, log));
    return out;
  }
  return [{ path, data: u8 }];
}

/* ================================================================== decoders */
function parseFITS(u8) {
  const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  let p = 0, hdu = 0, sawCompressed = false;
  while (p + 2880 <= u8.length) {
    const h = {};
    for (;;) {
      if (p + 80 > u8.length) throw new Error('truncated FITS header');
      const card = str(u8, p, p + 80); p += 80;
      const key = card.slice(0, 8).trim();
      if (key === 'END') break;
      if (card.slice(8, 10) === '= ') {
        let v = card.slice(10); const q = v.trim();
        if (q.startsWith("'")) { const m = q.match(/^'((?:[^']|'')*)'/); h[key] = m ? m[1].replace(/''/g, "'").trim() : q; }
        else h[key] = v.split('/')[0].trim();
      }
    }
    p = Math.ceil(p / 2880) * 2880;
    const bp = parseInt(h.BITPIX || '8', 10), na = parseInt(h.NAXIS || '0', 10);
    const dims = []; for (let i = 1; i <= na; i++) dims.push(parseInt(h['NAXIS' + i], 10));
    const count = (parseInt(h.GCOUNT || '1', 10)) * ((parseInt(h.PCOUNT || '0', 10)) + (na ? dims.reduce((a, b) => a * b, 1) : 0));
    const size = Math.abs(bp) / 8 * count;
    const xt = (h.XTENSION || 'IMAGE').toUpperCase();
    if (h.ZIMAGE === 'T') sawCompressed = true;
    if (na >= 2 && xt === 'IMAGE' && dims[0] > 1 && dims[1] > 1) {
      const n = dims[0] * dims[1] * (dims[2] || 1);
      const d = new Float32Array(n), bs = parseFloat(h.BSCALE || '1'), bz = parseFloat(h.BZERO || '0');
      for (let i = 0; i < n; i++) {
        const o = p + i * Math.abs(bp) / 8; let v;
        switch (bp) { case 8: v = u8[o]; break; case 16: v = dv.getInt16(o); break; case 32: v = dv.getInt32(o); break;
          case -32: v = dv.getFloat32(o); break; case -64: v = dv.getFloat64(o); break; case 64: v = Number(dv.getBigInt64(o)); break; default: throw new Error('BITPIX ' + bp); }
        v = v * bs + bz; d[i] = Number.isFinite(v) ? v : 0;
      }
      // FITS axis 1 = x (fastest). Stored as (C,H,W) row-major already.
      return { c: dims[2] || 1, h: dims[1], w: dims[0], d, band: (h.FILTER || h.BAND || '').toString(), hdu };
    }
    p += Math.ceil(size / 2880) * 2880; hdu++;
  }
  throw new Error(sawCompressed ? 'tile-compressed FITS (.fz) is not supported — decompress with funpack first' : 'no 2-D image found in FITS file');
}
function parseNPY(u8) {
  if (!(u8[0] === 0x93 && str(u8, 1, 6) === 'NUMPY')) throw new Error('not a .npy file');
  const major = u8[6], hl = major === 1 ? (u8[8] | (u8[9] << 8)) : new DataView(u8.buffer, u8.byteOffset + 8, 4).getUint32(0, true);
  const off = major === 1 ? 10 : 12, header = str(u8, off, off + hl);
  const descr = (header.match(/'descr':\s*'([^']+)'/) || [])[1], fo = /'fortran_order':\s*True/.test(header);
  const shape = ((header.match(/'shape':\s*\(([^)]*)\)/) || [])[1] || '').split(',').map(s => s.trim()).filter(Boolean).map(Number);
  if (fo) throw new Error('Fortran-ordered .npy not supported');
  const le = descr[0] !== '>', t = descr.slice(1), n = shape.reduce((a, b) => a * b, 1), dv = new DataView(u8.buffer, u8.byteOffset + off + hl);
  const sz = { f4: 4, f8: 8, u1: 1, i1: 1, i2: 2, u2: 2, i4: 4, u4: 4, f2: 2 }[t]; if (!sz) throw new Error('unsupported .npy dtype ' + descr);
  const d = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const o = i * sz; let v;
    switch (t) { case 'f4': v = dv.getFloat32(o, le); break; case 'f8': v = dv.getFloat64(o, le); break; case 'u1': v = dv.getUint8(o); break; case 'i1': v = dv.getInt8(o); break;
      case 'i2': v = dv.getInt16(o, le); break; case 'u2': v = dv.getUint16(o, le); break; case 'i4': v = dv.getInt32(o, le); break; case 'u4': v = dv.getUint32(o, le); break;
      case 'f2': { const hh = dv.getUint16(o, le); const e = (hh >> 10) & 31, m = hh & 1023; v = (hh & 0x8000 ? -1 : 1) * (e ? Math.pow(2, e - 15) * (1 + m / 1024) : Math.pow(2, -14) * m / 1024); break; } }
    d[i] = Number.isFinite(v) ? v : 0;
  }
  let c, h, w;
  if (shape.length === 2) { c = 1; [h, w] = shape; }
  else if (shape.length === 3 && shape[0] <= 6) { [c, h, w] = shape; }
  else if (shape.length === 3 && shape[2] <= 6) { // (H,W,C) -> (C,H,W)
    [h, w, c] = shape; const t2 = new Float32Array(n);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) for (let k = 0; k < c; k++) t2[(k * h + y) * w + x] = d[(y * w + x) * c + k];
    return { c, h, w, d: t2, rgbScale: t === 'u1' };
  } else throw new Error('expected (H,W), (C,H,W) or (H,W,C) array, got (' + shape.join(',') + ')');
  return { c, h, w, d, rgbScale: t === 'u1' };
}
const IMG_MIME = { png: 'image/png', jpg: 'image/jpeg', jpeg: 'image/jpeg', webp: 'image/webp', gif: 'image/gif', bmp: 'image/bmp', avif: 'image/avif' };
async function decodeImage(u8, e) {
  const bmp = await createImageBitmap(new Blob([u8], { type: IMG_MIME[e] || '' }));
  const cv = typeof OffscreenCanvas !== 'undefined' ? new OffscreenCanvas(bmp.width, bmp.height) : Object.assign(document.createElement('canvas'), { width: bmp.width, height: bmp.height });
  const cx = cv.getContext('2d'); cx.drawImage(bmp, 0, 0);
  const px = cx.getImageData(0, 0, bmp.width, bmp.height).data, h = bmp.height, w = bmp.width, d = new Float32Array(3 * h * w);
  for (let i = 0, n = h * w; i < n; i++) { d[i] = px[i * 4] / 255; d[n + i] = px[i * 4 + 1] / 255; d[2 * n + i] = px[i * 4 + 2] / 255; }
  bmp.close && bmp.close();
  return { c: 3, h, w, d };
}

/* ================================================================== labels */
const POS = new Set(['lens', 'lenses', 'lensed', 'positive', 'positives', 'pos', 'yes', 'true', '1', 'strong_lens', 'strong_lenses', 'sl', 'grade_a', 'grade_b', 'gradea', 'gradeb', 'grade_ab', 'confirmed']);
const NEG = new Set(['nonlens', 'nonlenses', 'non_lens', 'non_lenses', 'non-lens', 'non-lenses', 'not_lens', 'notlens', 'negative', 'negatives', 'neg', 'no', 'false', '0', 'grade_x', 'gradex', 'contaminant', 'contaminants', 'field', 'non']);
function labelFromPath(path) {
  const segs = path.toLowerCase().split('/').slice(0, -1).reverse();
  for (const s of segs) { if (NEG.has(s)) return 0; if (POS.has(s)) return 1; }
  return null;
}
function labelValue(v) {
  const s = String(v).trim().toLowerCase();
  if (['1', 'true', 'yes', 'lens', 'positive', 'pos', 'a', 'b', 'grade_a', 'grade_b'].includes(s)) return 1;
  if (['0', 'false', 'no', 'nonlens', 'non-lens', 'non_lens', 'negative', 'neg', 'x', 'grade_x'].includes(s)) return 0;
  const f = parseFloat(s); if (Number.isFinite(f)) return f >= .5 ? 1 : 0;
  return null;
}
function parseLabelTable(text) {
  const lines = text.split(/\r?\n/).filter(l => l.trim() && !l.startsWith('#'));
  if (!lines.length) return null;
  const sep = lines[0].includes('\t') ? '\t' : lines[0].includes(',') ? ',' : /;/.test(lines[0]) ? ';' : /\s+/;
  const split = l => l.split(sep).map(s => s.trim().replace(/^"|"$/g, ''));
  const hdr = split(lines[0]).map(s => s.toLowerCase());
  const idK = ['filename', 'file', 'name', 'path', 'image', 'image_path', 'fits_path', 'id', 'candidate_id', 'object_id'];
  const lbK = ['label', 'labels', 'is_lens', 'lens', 'class', 'y', 'target', 'truth', 'grade'];
  let ic = hdr.findIndex(h => idK.includes(h)), lc = hdr.findIndex(h => lbK.includes(h)), start = 1;
  if (ic < 0 || lc < 0) { if (hdr.length >= 2 && labelValue(hdr[1]) !== null) { ic = 0; lc = 1; start = 0; } else return null; }
  const map = new Map();
  for (let i = start; i < lines.length; i++) {
    const r = split(lines[i]); if (r.length <= Math.max(ic, lc)) continue;
    let v = r[lc]; if (hdr[lc] === 'grade') v = /^[ab]$/i.test(v) ? 1 : /^x$/i.test(v) ? 0 : null; else v = labelValue(v);
    if (v === null) continue;
    map.set(stem(base(r[ic].replace(/\\/g, '/'))).toLowerCase(), v);
  }
  return map.size ? map : null;
}
const stem = n => n.replace(/\.(fits|fit|fts)(\.gz)?$/i, '').replace(/\.[a-z0-9]+$/i, '');

/* ================================================================== unpack → samples */
const BAND_RE = /(?:^|[_\-.])(?:hsc-|band[_-]?|filter[_-]?)?([grizy])$/i;
async function unpackInputs(inputs, onStep) {
  // inputs: [{path, data:Uint8Array}]
  const log = { archives: [], skipped: [], labelFiles: [], files: 0 };
  let flat = [];
  for (const f of inputs) { onStep && onStep('Unpacking ' + base(f.path)); flat.push(...await expand(f.path, f.data, 0, log)); }
  flat = flat.filter(f => !/(^|\/)(__MACOSX|\.DS_Store)|(^|\/)\._/.test(f.path));
  log.files = flat.length;
  return { flat, log };
}
async function buildSamples(flat, log, onStep) {
  let labelMap = new Map();
  const items = [];
  for (const f of flat) {
    const e = ext(f.path.replace(/\.gz$/i, ''));
    if (['csv', 'tsv', 'txt', 'lst', 'dat'].includes(ext(f.path))) {
      const m = parseLabelTable(new TextDecoder().decode(f.data));
      if (m) { log.labelFiles.push(f.path); for (const [k, v] of m) labelMap.set(k, v); }
      continue;
    }
    if (['json', 'md', 'yml', 'yaml', 'py', 'ipynb', 'pdf', 'xml', 'html'].includes(ext(f.path))) { log.skipped.push([f.path, 'not an image']); continue; }
    items.push({ ...f, e });
  }
  const singles = [], samples = [];
  let i = 0;
  for (const it of items) {
    if (++i % 25 === 0) { onStep && onStep('Decoding ' + i + ' / ' + items.length); await new Promise(r => setTimeout(r)); }
    try {
      let rec;
      if (['fits', 'fit', 'fts'].includes(it.e)) { rec = parseFITS(it.data); rec.kind = 'flux'; }
      else if (it.e === 'npy') { rec = parseNPY(it.data); rec.kind = rec.rgbScale ? 'rgb' : 'flux'; if (rec.rgbScale) for (let k = 0; k < rec.d.length; k++) rec.d[k] /= 255; }
      else if (IMG_MIME[it.e]) { rec = await decodeImage(it.data, it.e); rec.kind = 'rgb'; }
      else if (['tif', 'tiff', 'heic', 'heif', 'fz'].includes(it.e)) { log.skipped.push([it.path, '.' + it.e + ' cannot be decoded in the browser — convert to FITS, PNG or .npy']); continue; }
      else { log.skipped.push([it.path, 'unrecognised file type']); continue; }
      rec.path = it.path;
      if (rec.kind === 'flux' && rec.c === 1) singles.push(rec); else samples.push(rec);
    } catch (err) { log.skipped.push([it.path, err.message]); }
  }
  // group single-band FITS/npy into multi-band cubes by filename
  const groups = new Map();
  for (const r of singles) {
    const dir = r.path.includes('/') ? r.path.slice(0, r.path.lastIndexOf('/') + 1) : '';
    const s = stem(base(r.path)); const m = s.match(BAND_RE);
    const band = (r.band && /^[grizy]$/i.test(r.band.trim()) ? r.band.trim() : m ? m[1] : '').toLowerCase();
    const key = dir + (m ? s.slice(0, m.index) : s);
    if (!groups.has(key)) groups.set(key, {});
    const g = groups.get(key); g[band || ('?' + Object.keys(g).length)] = r;
  }
  for (const [key, g] of groups) {
    const bands = Object.keys(g);
    let pick = ['g', 'r', 'z'].every(b => g[b]) ? ['g', 'r', 'z'] : ['g', 'r', 'i'].every(b => g[b]) ? ['g', 'r', 'i'] : null;
    let note = '';
    if (!pick) { pick = bands.slice(0, 3); while (pick.length < 3) pick.push(pick[pick.length - 1]); note = bands.length === 1 ? 'single band repeated ×3' : 'bands ' + bands.join(',') + ' used as available'; }
    else if (pick[2] === 'i') note = 'no z band — i used in its place';
    const rs = pick.map(b => g[b]);
    const h = Math.min(...rs.map(r => r.h)), w = Math.min(...rs.map(r => r.w)), d = new Float32Array(3 * h * w);
    rs.forEach((r, c) => { for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) d[(c * h + y) * w + x] = r.d[y * r.w + x]; });
    samples.push({ kind: 'flux', c: 3, h, w, d, path: key + (bands.length > 1 ? ' [' + pick.join('') + ']' : ''), group: key, note, bandsUsed: pick.join('') });
  }
  // reduce channel counts to 3
  for (const s of samples) {
    if (s.c === 3) continue;
    const n = s.h * s.w; let idx;
    if (s.c === 1) idx = [0, 0, 0]; else if (s.c === 2) idx = [0, 1, 1]; else if (s.c === 4 || s.c === 5) idx = [0, 1, 3]; else idx = [0, 1, 2];
    const d = new Float32Array(3 * n); idx.forEach((k, c) => d.set(s.d.subarray(k * n, (k + 1) * n), c * n));
    s.note = (s.note ? s.note + '; ' : '') + (s.c === 5 ? 'grizy cube → g,r,z' : s.c === 4 ? '4 channels → 1st,2nd,4th' : s.c + ' channel(s) mapped to 3');
    s.d = d; s.c = 3;
  }
  // labels
  samples.forEach((s, k) => {
    s.idx = k;
    s.name = (s.group ? base(s.group) : stem(base(s.path))).replace(/[_\-.]+$/, '') || base(s.path);
    const key = (s.group ? base(s.group) : stem(base(s.path))).toLowerCase();
    let lab = null;
    if (labelMap.size) { lab = labelMap.get(key); if (lab === undefined) lab = labelMap.get(key.replace(/[_\-.]+$/, '')); if (lab === undefined) lab = null; }
    if (lab === null) lab = labelFromPath(s.path);
    s.label = lab;
  });
  return samples;
}

/* ================================================================== preprocessing */
function fitShape(s, mode) {
  const S = 128; let { c, h, w, d } = s;
  if ((h > S || w > S) && mode !== 'crop') { // area-average resize so the longer side becomes 100 (Euclid ECLIPSE cutout scale) or 128
    const T = mode === 'r128' ? 128 : 100, f = Math.max(h, w) / T, nh = Math.max(1, Math.round(h / f)), nw = Math.max(1, Math.round(w / f)), o = new Float32Array(c * nh * nw);
    for (let k = 0; k < c; k++) for (let y = 0; y < nh; y++) for (let x = 0; x < nw; x++) {
      const y0 = Math.floor(y * f), y1 = Math.min(h, Math.max(y0 + 1, Math.floor((y + 1) * f))), x0 = Math.floor(x * f), x1 = Math.min(w, Math.max(x0 + 1, Math.floor((x + 1) * f)));
      let a = 0; for (let yy = y0; yy < y1; yy++) for (let xx = x0; xx < x1; xx++) a += d[(k * h + yy) * w + xx];
      o[(k * nh + y) * nw + x] = a / ((y1 - y0) * (x1 - x0));
    }
    d = o; h = nh; w = nw;
  }
  // centre-crop anything still larger, then centre-pad with zeros (fits_loader.pad_to_target_shape)
  const out = new Float32Array(c * S * S);
  const ch = Math.min(h, S), cw = Math.min(w, S), sy = Math.floor((h - ch) / 2), sx = Math.floor((w - cw) / 2);
  const py = Math.floor((S - ch) / 2), px = Math.floor((S - cw) / 2);
  for (let k = 0; k < c; k++) for (let y = 0; y < ch; y++) for (let x = 0; x < cw; x++) out[(k * S + py + y) * S + px + x] = d[(k * h + sy + y) * w + sx + x];
  return out;
}
function quantile(sorted, q) { const p = (sorted.length - 1) * q, i = Math.floor(p), f = p - i; return i + 1 < sorted.length ? sorted[i] * (1 - f) + sorted[i + 1] * f : sorted[i]; }
/* ChannelAsinhNormalizer.fit — on up to 500 padded cubes, pixel-subsampled for speed */
function fitNormalizer(samples, mode) {
  const pick = samples.slice(); for (let i = pick.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [pick[i], pick[j]] = [pick[j], pick[i]]; }
  const use = pick.slice(0, 500), S = 128 * 128, budget = 1500000, stride = Math.max(1, Math.floor(use.length * S / budget));
  const st = { medians: [], mad_sigmas: [], y_mins: [], y_maxs: [], q_softening: 2, fitted_on: use.length };
  const cubes = use.map(s => fitShape(s, mode));
  for (let c = 0; c < 3; c++) {
    const vals = []; let k = 0;
    for (const cb of cubes) for (let i = 0; i < S; i++, k++) if (k % stride === 0) vals.push(cb[c * S + i]);
    const v = Float32Array.from(vals).sort(), med = quantile(v, .5);
    const dev = v.map(x => Math.abs(x - med)).sort(), sig = Math.max(1.4826 * quantile(dev, .5), 1e-6);
    const y = v.map(x => Math.asinh(2 * (x - med) / sig)).sort();
    const lo = quantile(y, .01), hi = quantile(y, .99);
    st.medians.push(med); st.mad_sigmas.push(sig); st.y_mins.push(lo); st.y_maxs.push(hi > lo ? hi : lo + 1);
  }
  return st;
}
function prepare(s, cfg) {
  const x = fitShape(s, cfg.resize[s.kind]);
  if (s.kind === 'rgb' && cfg.family === 'eclipse') return x; // RGB / 255 as in training
  const N = cfg.norm, S = 128 * 128, q = N.q_softening || 2;
  for (let c = 0; c < 3; c++) {
    const m = N.medians[c], sg = N.mad_sigmas[c], lo = N.y_mins[c], r = N.y_maxs[c] - lo;
    for (let i = c * S; i < (c + 1) * S; i++) { const v = (Math.asinh(q * (x[i] - m) / sg) - lo) / r; x[i] = v < 0 ? 0 : v > 1 ? 1 : v; }
  }
  return x;
}
function thumb(x, kind, size) {
  const S = 128, cv = document.createElement('canvas'); cv.width = cv.height = S;
  const cx = cv.getContext('2d'), im = cx.createImageData(S, S), n = S * S;
  // FITS g,r,z → display as B,G,R; RGB as is
  const ch = kind === 'rgb' ? [0, 1, 2] : [2, 1, 0];
  // display stretch for flux: per-channel sky median → 0, 99.7th percentile → 1 (the model input itself is unchanged)
  const lo = [0, 0, 0], sc = [1, 1, 1];
  if (kind !== 'rgb') for (let c = 0; c < 3; c++) {
    const v = Float32Array.from(x.subarray(c * n, (c + 1) * n)).filter(q => q !== 0).sort();
    if (v.length) { lo[c] = quantile(v, .5); sc[c] = 1 / Math.max(quantile(v, .997) - lo[c], 1e-6); }
  }
  for (let i = 0; i < n; i++) { for (let c = 0; c < 3; c++) { const k = ch[c], v = (x[k * n + i] - lo[k]) * sc[k]; im.data[i * 4 + c] = Math.min(255, Math.max(0, (kind === 'rgb' ? v : Math.pow(Math.max(v, 0), .8)) * 255)); } im.data[i * 4 + 3] = 255; }
  cx.putImageData(im, 0, 0);
  const t = document.createElement('canvas'); t.width = t.height = size; t.getContext('2d').drawImage(cv, 0, 0, size, size);
  return t.toDataURL('image/jpeg', .82);
}

/* ================================================================== model loading + worker pool */
const BUF = new Map(), GRAPH = new Map();
/* Weights are served as base64 text (the host serves web file types only) and decoded back to raw fp16 bytes. */
function b64bytes(txt) {
  const out = new Uint8Array(Math.floor(txt.length * 3 / 4) - (txt.endsWith('==') ? 2 : txt.endsWith('=') ? 1 : 0));
  const CH = 1 << 20; let o = 0;
  for (let i = 0; i < txt.length; i += CH) { const bin = atob(txt.slice(i, i + CH)); for (let k = 0; k < bin.length; k++) out[o++] = bin.charCodeAt(k); }
  return out;
}
async function fetchText(url, onBytes) {
  const r = await fetch(url); if (!r.ok) throw new Error(url + ': HTTP ' + r.status);
  if (!r.body || !r.body.getReader) { const t = await r.text(); onBytes && onBytes(t.length); return t; }
  const rd = r.body.getReader(), parts = []; let n = 0;
  for (;;) { const { done, value } = await rd.read(); if (done) break; parts.push(value); n += value.length; onBytes && onBytes(value.length); }
  const all = new Uint8Array(n); let o = 0; for (const p of parts) { all.set(p, o); o += p.length; }
  return new TextDecoder('ascii').decode(all);
}
async function fetchModel(id, onBytes) {
  if (BUF.has(id)) return;
  const g = await fetch('models/' + id + '.json').then(r => { if (!r.ok) throw new Error('model graph ' + id + ': HTTP ' + r.status); return r.json(); });
  const bytes = b64bytes((await fetchText('models/' + id + '.b64.txt', onBytes)).trim());
  if (bytes.length !== g.n * 2) throw new Error('model weights ' + id + ' incomplete (' + bytes.length + ' of ' + g.n * 2 + ' bytes)');
  GRAPH.set(id, g); BUF.set(id, bytes.buffer);
}
async function fetchSample(url) { return b64bytes((await fetchText(url + '.b64.txt')).trim()); }
let engineURL = null;
async function makeWorker() {
  try { return new Worker('engine.js'); } catch (e) {
    if (!engineURL) engineURL = URL.createObjectURL(new Blob([await (await fetch('engine.js')).text()], { type: 'text/javascript' }));
    return new Worker(engineURL);
  }
}
class Runner {
  constructor() { this.pool = []; this.cancelled = false; }
  static size() { return Math.max(1, Math.min(6, (navigator.hardwareConcurrency || 2) - 1)); }
  async ensure(n, ids) {
    while (this.pool.length < n) this.pool.push({ w: await makeWorker(), loaded: new Set(), busy: false });
    await Promise.all(this.pool.map(p => Promise.all(ids.filter(id => !p.loaded.has(id)).map(id => new Promise((res, rej) => {
      const h = e => { if (e.data.type === 'loaded' && e.data.id === id) { p.w.removeEventListener('message', h); p.loaded.add(id); res(); } else if (e.data.type === 'error') { p.w.removeEventListener('message', h); rej(new Error(e.data.message)); } };
      p.w.addEventListener('message', h);
      p.w.postMessage({ type: 'load', id, graph: GRAPH.get(id), buf: BUF.get(id).slice(0) });
    })))));
  }
  cancel() { this.cancelled = true; this.pool.forEach(p => p.w.terminate()); this.pool = []; }
  /* jobs: array of {x:Float32Array}. Calls onDone(jobIndex, logits) as results arrive. */
  run(jobs, ids, rot, onDone) {
    this.cancelled = false;
    return new Promise((resolve, reject) => {
      let next = 0, done = 0;
      if (!jobs.length) return resolve();
      const feed = p => {
        if (this.cancelled) return;
        if (next >= jobs.length) { p.busy = false; return; }
        const j = next++, x = jobs[j]();
        p.busy = true;
        p.w.onmessage = e => {
          const m = e.data;
          if (m.type === 'out') { onDone(j, m.logits, m.ms); done++; if (done === jobs.length) resolve(); else feed(p); }
          else if (m.type === 'error') reject(new Error(m.message));
        };
        p.w.onerror = e => reject(new Error(e.message || 'worker failed'));
        p.w.postMessage({ type: 'run', job: j, ids, x, rot }, [x.buffer]);
      };
      this.pool.forEach(feed);
    });
  }
}

/* ================================================================== metrics */
const sig = z => 1 / (1 + Math.exp(-z));
function auc(scores, labels) { // Mann–Whitney with ties
  const a = scores.map((s, i) => [s, labels[i]]).sort((p, q) => p[0] - q[0]);
  let r = 0, np = 0, nn = 0, i = 0;
  while (i < a.length) { let j = i; while (j < a.length && a[j][0] === a[i][0]) j++; const rank = (i + j + 1) / 2; for (let k = i; k < j; k++) if (a[k][1] === 1) { r += rank; np++; } else nn++; i = j; }
  return np && nn ? (r - np * (np + 1) / 2) / (np * nn) : NaN;
}
function curves(scores, labels) {
  const a = scores.map((s, i) => [s, labels[i]]).sort((p, q) => q[0] - p[0]);
  const P = labels.filter(l => l === 1).length, N = labels.length - P;
  const roc = [[0, 0]], pr = []; let tp = 0, fp = 0, ap = 0, prevR = 0;
  for (let i = 0; i < a.length;) {
    let j = i; while (j < a.length && a[j][0] === a[i][0]) { if (a[j][1] === 1) tp++; else fp++; j++; }
    const R = P ? tp / P : 0, Pr = tp / (tp + fp);
    roc.push([N ? fp / N : 0, R]); pr.push([R, Pr]); ap += (R - prevR) * Pr; prevR = R; i = j;
  }
  return { roc, pr, ap: P ? ap : NaN };
}
function atThreshold(p, y, t) {
  let tp = 0, fp = 0, fn = 0, tn = 0;
  p.forEach((v, i) => { const h = v >= t ? 1 : 0; if (h && y[i]) tp++; else if (h) fp++; else if (y[i]) fn++; else tn++; });
  const prec = tp + fp ? tp / (tp + fp) : NaN, rec = tp + fn ? tp / (tp + fn) : NaN, spec = tn + fp ? tn / (tn + fp) : NaN;
  const f1 = prec + rec ? 2 * prec * rec / (prec + rec) : 0, fpr = tn + fp ? fp / (tn + fp) : NaN;
  const mccD = Math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)), mcc = mccD ? (tp * tn - fp * fn) / mccD : 0;
  const pi = .001, bayes = rec * pi / (rec * pi + fpr * (1 - pi));
  return { tp, fp, fn, tn, acc: (tp + tn) / (p.length || 1), prec, rec, spec, f1, mcc, fpr, bal: (rec + spec) / 2, bayes };
}
function metrics(p, y, t) {
  const L = [], P = [];
  p.forEach((v, i) => { if (y[i] === 0 || y[i] === 1) { L.push(y[i]); P.push(v); } });
  const m = { n: p.length, nLab: L.length, pos: L.filter(v => v === 1).length };
  m.neg = m.nLab - m.pos;
  const srt = p.slice().sort((a, b) => a - b);
  m.median = srt.length ? quantile(srt, .5) : NaN; m.mean = p.reduce((a, b) => a + b, 0) / (p.length || 1);
  m.nAbove = p.filter(v => v >= t).length; m.n90 = p.filter(v => v >= .9).length;
  if (m.pos && m.neg) {
    m.auc = auc(P, L); const c = curves(P, L); m.ap = c.ap; m.roc = c.roc; m.pr = c.pr;
    Object.assign(m, atThreshold(P, L, t));
    m.brier = P.reduce((a, v, i) => a + (v - L[i]) ** 2, 0) / P.length;
    m.logloss = -P.reduce((a, v, i) => { const q = Math.min(1 - 1e-7, Math.max(1e-7, v)); return a + (L[i] ? Math.log(q) : Math.log(1 - q)); }, 0) / P.length;
    let best = { f1: -1, t: .5 }; for (let tt = .01; tt < 1; tt += .01) { const r = atThreshold(P, L, tt); if (r.f1 > best.f1) best = { f1: r.f1, t: tt }; } m.bestF1 = best;
  } else if (m.nLab) Object.assign(m, atThreshold(P, L, t));
  return m;
}

window.DML = { BUF, fetchSample, MODELS, unpackInputs, buildSamples, fitNormalizer, prepare, fitShape, thumb, fetchModel, Runner, metrics, sig, GRAPH };
})();
