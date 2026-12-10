"""Convert repo .pt checkpoints into a flat op graph (JSON) + fp16 weight blob for the browser.

Also provides a NumPy forward pass over the *same* graph (fp16-rounded weights) for
checking the JavaScript engine, and a torch-faithful NumPy forward over the raw
state_dict to check the conversion itself (BN folding, D4 filter expansion).
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import ptload

EPS = 1e-5


# ---------------------------------------------------------------- D4 helpers (mirror equivariant_cnn.py)
def d4_compose(g, h):
    fg, rg = g // 4, g % 4
    fh, rh = h // 4, h % 4
    if fg == 0:
        return (rg + rh) % 4 if fh == 0 else 4 + ((rh - rg) % 4)
    return 4 + ((rg + rh) % 4) if fh == 0 else (rh - rg) % 4


def d4_inv(g):
    for h in range(8):
        if d4_compose(g, h) == 0 and d4_compose(h, g) == 0:
            return h


D4_INV_MUL = [[d4_compose(d4_inv(g), h) for h in range(8)] for g in range(8)]


def apply_d4(x, g):
    fg, rg = g // 4, g % 4
    out = np.rot90(x, k=rg, axes=(-2, -1)) if rg else x
    if fg:
        out = np.flip(out, axis=-1)
    return np.ascontiguousarray(out)


def lift_filters(w):  # (Cout, Cin, k, k) -> (Cout*8, Cin, k, k)
    f = np.stack([apply_d4(w, g) for g in range(8)], axis=1)
    return f.reshape(w.shape[0] * 8, w.shape[1], w.shape[2], w.shape[3])


def group_filters(w):  # (Cout, Cin, 8, k, k) -> (Cout*8, Cin*8, k, k)
    ex = []
    for g in range(8):
        wg = w[:, :, D4_INV_MUL[g], :, :]
        ex.append(apply_d4(wg, g))
    f = np.stack(ex, axis=1)  # (Cout, 8, Cin, 8, k, k)
    return f.reshape(w.shape[0] * 8, w.shape[1] * 8, w.shape[3], w.shape[4])


# ---------------------------------------------------------------- graph builder
class G:
    def __init__(self, name, in_ch):
        self.name = name
        self.ops = []
        self.blobs = []
        self.n = 0
        self.in_ch = in_ch
        self.t = 0

    def add(self, arr):
        a = np.asarray(arr, np.float32).ravel()
        off = self.n
        self.blobs.append(a)
        self.n += a.size
        return off

    def tid(self):
        self.t += 1
        return 't%d' % self.t

    def conv(self, x, w, bn=None, bn_rep=1, bias=None, s=1, p=0, act=None, add=None):
        w = np.asarray(w, np.float32)
        oc = w.shape[0]
        b = np.zeros(oc, np.float32) if bias is None else np.asarray(bias, np.float32).copy()
        if bn is not None:
            gam, bet, mu, var = bn
            if bn_rep > 1:
                gam, bet, mu, var = [np.repeat(v, bn_rep) for v in (gam, bet, mu, var)]
            sc = gam / np.sqrt(var + EPS)
            w = w * sc[:, None, None, None]
            b = (b - mu) * sc + bet
        o = self.tid()
        self.ops.append(dict(op='conv', x=x, y=o, oc=oc, ic=w.shape[1], k=w.shape[2], s=s, p=p,
                             act=act, add=add, w=self.add(w), b=self.add(b)))
        return o

    def op(self, op, x, **kw):
        o = self.tid()
        d = dict(op=op, x=x, y=o)
        d.update(kw)
        self.ops.append(d)
        return o

    def save(self, outdir, meta):
        blob = np.concatenate(self.blobs).astype(np.float16)
        if not np.all(np.isfinite(blob)):
            raise ValueError('non-finite weights after fp16 cast in ' + self.name)
        blob.tofile(os.path.join(outdir, self.name + '.bin'))
        g = dict(name=self.name, in_ch=self.in_ch, size=128, n=int(self.n), ops=self.ops)
        g.update(meta)
        json.dump(g, open(os.path.join(outdir, self.name + '.json'), 'w'))
        return blob


def bnp(sd, k):
    return (sd[k + '.weight'], sd[k + '.bias'], sd[k + '.running_mean'], sd[k + '.running_var'])


# ---------------------------------------------------------------- architectures
def build_compact(sd, name):
    g = G(name, sd['stem.0.weight'].shape[1])
    x = g.conv('in', sd['stem.0.weight'], bnp(sd, 'stem.1'), s=2, p=3, act='relu')
    x = g.op('maxpool', x, k=3, s=2, p=1)
    for st in (1, 2, 3):
        for bi in (0, 1):
            pre = 'stage%d.%d.' % (st, bi)
            stride = 2 if (st > 1 and bi == 0) else 1
            if pre + 'shortcut.0.weight' in sd:
                idn = g.conv(x, sd[pre + 'shortcut.0.weight'], bnp(sd, pre + 'shortcut.1'), s=stride, p=0)
            else:
                idn = x
            h = g.conv(x, sd[pre + 'conv1.weight'], bnp(sd, pre + 'bn1'), s=stride, p=1, act='relu')
            x = g.conv(h, sd[pre + 'conv2.weight'], bnp(sd, pre + 'bn2'), s=1, p=1, act='relu', add=idn)
    x = g.op('gap', x)
    x = g.op('fc', x, w=g.add(sd['fc.weight']), b=g.add(sd['fc.bias']), i=sd['fc.weight'].shape[1])
    return g


def build_resnet18(sd, name):
    p = 'backbone.'
    g = G(name, sd[p + 'conv1.weight'].shape[1])
    x = g.conv('in', sd[p + 'conv1.weight'], bnp(sd, p + 'bn1'), s=2, p=3, act='relu')
    x = g.op('maxpool', x, k=3, s=2, p=1)
    for li in (1, 2, 3, 4):
        for bi in (0, 1):
            pre = p + 'layer%d.%d.' % (li, bi)
            stride = 2 if (li > 1 and bi == 0) else 1
            if pre + 'downsample.0.weight' in sd:
                idn = g.conv(x, sd[pre + 'downsample.0.weight'], bnp(sd, pre + 'downsample.1'), s=stride, p=0)
            else:
                idn = x
            h = g.conv(x, sd[pre + 'conv1.weight'], bnp(sd, pre + 'bn1'), s=stride, p=1, act='relu')
            x = g.conv(h, sd[pre + 'conv2.weight'], bnp(sd, pre + 'bn2'), s=1, p=1, act='relu', add=idn)
    x = g.op('gap', x)
    x = g.op('fc', x, w=g.add(sd[p + 'fc.1.weight']), b=g.add(sd[p + 'fc.1.bias']), i=512)
    return g


def build_equivariant(sd, name):
    g = G(name, sd['stem.0.weight'].shape[1])
    x = g.conv('in', lift_filters(sd['stem.0.weight']), bnp(sd, 'stem.1'), bn_rep=8, s=1, p=2, act='relu')
    x = g.op('maxpool', x, k=2, s=2, p=0)
    x = g.op('maxpool', x, k=2, s=2, p=0)
    for st in (1, 2, 3):
        for bi in (0, 1):
            pre = 'stage%d.%d.' % (st, bi)
            if pre + 'shortcut.0.weight' in sd:
                idn = g.conv(x, group_filters(sd[pre + 'shortcut.0.weight']), bnp(sd, pre + 'shortcut.1'), bn_rep=8, p=0)
            else:
                idn = x
            h = g.conv(x, group_filters(sd[pre + 'conv1.weight']), bnp(sd, pre + 'bn1'), bn_rep=8, p=1, act='relu')
            x = g.conv(h, group_filters(sd[pre + 'conv2.weight']), bnp(sd, pre + 'bn2'), bn_rep=8, p=1, act='relu', add=idn)
        if st < 3:
            x = g.op('maxpool', x, k=2, s=2, p=0)
    x = g.op('gmax', x, gsize=8)
    x = g.op('gap', x)
    x = g.op('fc', x, w=g.add(sd['fc.weight']), b=g.add(sd['fc.bias']), i=sd['fc.weight'].shape[1])
    return g


def build_vit(sd, name):
    g = G(name, sd['tokenizer.0.weight'].shape[1])
    x = g.conv('in', sd['tokenizer.0.weight'], bnp(sd, 'tokenizer.1'), s=2, p=2, act='gelu')
    x = g.op('maxpool', x, k=2, s=2, p=0)
    x = g.conv(x, sd['tokenizer.4.weight'], bnp(sd, 'tokenizer.5'), s=2, p=1, act='gelu')
    layers = []
    i = 0
    while 'encoder.layers.%d.norm1.weight' % i in sd:
        pre = 'encoder.layers.%d.' % i
        layers.append({k: g.add(sd[pre + v]) for k, v in dict(
            n1w='norm1.weight', n1b='norm1.bias', qkvw='self_attn.in_proj_weight', qkvb='self_attn.in_proj_bias',
            ow='self_attn.out_proj.weight', ob='self_attn.out_proj.bias', n2w='norm2.weight', n2b='norm2.bias',
            f1w='linear1.weight', f1b='linear1.bias', f2w='linear2.weight', f2b='linear2.bias').items()})
        i += 1
    D = sd['pos_embed'].shape[2]
    x = g.op('vit', x, D=D, heads=4, ff=sd['encoder.layers.0.linear1.weight'].shape[0], pos=g.add(sd['pos_embed']),
             layers=layers, nw=g.add(sd['norm.weight']), nb=g.add(sd['norm.bias']),
             pw=g.add(sd['attn_pool.weight']), pb=g.add(sd['attn_pool.bias']))
    x = g.op('fc', x, w=g.add(sd['fc.weight']), b=g.add(sd['fc.bias']), i=D)
    return g


BUILD = dict(compact=build_compact, resnet18=build_resnet18, equivariant=build_equivariant, vit=build_vit)


# ---------------------------------------------------------------- NumPy forward over the graph
def conv2d(x, w, b, s, p):
    C, H, W = x.shape
    oc, ic, k, _ = w.shape
    xp = np.pad(x, ((0, 0), (p, p), (p, p)))
    oh = (H + 2 * p - k) // s + 1
    ow = (W + 2 * p - k) // s + 1
    cols = np.lib.stride_tricks.as_strided(
        xp, shape=(C, k, k, oh, ow),
        strides=(xp.strides[0], xp.strides[1], xp.strides[2], xp.strides[1] * s, xp.strides[2] * s))
    out = np.tensordot(w, cols, axes=([1, 2, 3], [0, 1, 2]))
    return out + b[:, None, None]


def maxpool(x, k, s, p):
    C, H, W = x.shape
    xp = np.pad(x, ((0, 0), (p, p), (p, p)), constant_values=-np.inf)
    oh = (H + 2 * p - k) // s + 1
    ow = (W + 2 * p - k) // s + 1
    cols = np.lib.stride_tricks.as_strided(
        xp, shape=(C, oh, ow, k, k),
        strides=(xp.strides[0], xp.strides[1] * s, xp.strides[2] * s, xp.strides[1], xp.strides[2]))
    return cols.max(axis=(3, 4))


def gelu(x):
    from math import erf
    return 0.5 * x * (1 + np.vectorize(erf)(x / np.sqrt(2)))


def ln(x, w, b):
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + EPS) * w + b


def run_graph(gj, W, x):
    T = {'in': x.astype(np.float64)}
    P = lambda off, shape: W[off:off + int(np.prod(shape))].reshape(shape).astype(np.float64)
    for o in gj['ops']:
        a = T[o['x']]
        if o['op'] == 'conv':
            y = conv2d(a, P(o['w'], (o['oc'], o['ic'], o['k'], o['k'])), P(o['b'], (o['oc'],)), o['s'], o['p'])
            if o['add']:
                y = y + T[o['add']]
            if o['act'] == 'relu':
                y = np.maximum(y, 0)
            elif o['act'] == 'gelu':
                y = gelu(y)
        elif o['op'] == 'maxpool':
            y = maxpool(a, o['k'], o['s'], o['p'])
        elif o['op'] == 'gmax':
            C = a.shape[0] // o['gsize']
            y = a.reshape(C, o['gsize'], *a.shape[1:]).max(1)
        elif o['op'] == 'gap':
            y = a.mean(axis=(1, 2))
        elif o['op'] == 'fc':
            y = P(o['w'], (1, o['i'])) @ a + P(o['b'], (1,))
        elif o['op'] == 'vit':
            D, hd, ff = o['D'], o['heads'], o['ff']
            t = a.reshape(D, -1).T  # (N, D)
            N = t.shape[0]
            t = t + P(o['pos'], (N, D))
            for L in o['layers']:
                h = ln(t, P(L['n1w'], (D,)), P(L['n1b'], (D,)))
                qkv = h @ P(L['qkvw'], (3 * D, D)).T + P(L['qkvb'], (3 * D,))
                q, k, v = qkv[:, :D], qkv[:, D:2 * D], qkv[:, 2 * D:]
                dh = D // hd
                outs = []
                for i in range(hd):
                    qi, ki, vi = q[:, i * dh:(i + 1) * dh], k[:, i * dh:(i + 1) * dh], v[:, i * dh:(i + 1) * dh]
                    s = qi @ ki.T / np.sqrt(dh)
                    s = np.exp(s - s.max(1, keepdims=True))
                    s /= s.sum(1, keepdims=True)
                    outs.append(s @ vi)
                att = np.concatenate(outs, 1) @ P(L['ow'], (D, D)).T + P(L['ob'], (D,))
                t = t + att
                h = ln(t, P(L['n2w'], (D,)), P(L['n2b'], (D,)))
                h = gelu(h @ P(L['f1w'], (ff, D)).T + P(L['f1b'], (ff,)))
                t = t + h @ P(L['f2w'], (D, ff)).T + P(L['f2b'], (D,))
            t = ln(t, P(o['nw'], (D,)), P(o['nb'], (D,)))
            sc = t @ P(o['pw'], (1, D)).T + P(o['pb'], (1,))
            sc = np.exp(sc - sc.max())
            sc /= sc.sum()
            y = (t * sc).sum(0)
        T[o['y']] = y
    return float(T[gj['ops'][-1]['y']][0])


# ---------------------------------------------------------------- torch-faithful reference for the equivariant net
def ref_equivariant(sd, x):
    """Direct port of D4EquivariantResNet.forward using 5-D tensors (no BN folding)."""
    def bn3(t, k):
        w, b, m, v = [a.astype(np.float64) for a in bnp(sd, k)]
        return (t - m[:, None, None, None]) / np.sqrt(v[:, None, None, None] + EPS) * w[:, None, None, None] + b[:, None, None, None]

    def gconv(t, w, p):
        C, _, H, Wd = t.shape
        y = conv2d(t.reshape(C * 8, H, Wd), group_filters(w).astype(np.float64), np.zeros(w.shape[0] * 8), 1, p)
        return y.reshape(w.shape[0], 8, *y.shape[1:])

    def pool(t):
        C, Gs, H, Wd = t.shape
        return maxpool(t.reshape(C * Gs, H, Wd), 2, 2, 0).reshape(C, Gs, H // 2, Wd // 2)

    w0 = sd['stem.0.weight']
    y = conv2d(x.astype(np.float64), lift_filters(w0).astype(np.float64), np.zeros(w0.shape[0] * 8), 1, 2)
    y = y.reshape(w0.shape[0], 8, *y.shape[1:])
    y = np.maximum(bn3(y, 'stem.1'), 0)
    y = pool(pool(y))
    for st in (1, 2, 3):
        for bi in (0, 1):
            pre = 'stage%d.%d.' % (st, bi)
            idn = bn3(gconv(y, sd[pre + 'shortcut.0.weight'], 0), pre + 'shortcut.1') if pre + 'shortcut.0.weight' in sd else y
            h = np.maximum(bn3(gconv(y, sd[pre + 'conv1.weight'], 1), pre + 'bn1'), 0)
            y = np.maximum(bn3(gconv(h, sd[pre + 'conv2.weight'], 1), pre + 'bn2') + idn, 0)
        if st < 3:
            y = pool(y)
    y = y.max(1).mean(axis=(1, 2))
    return float((sd['fc.weight'].astype(np.float64) @ y + sd['fc.bias'])[0])


MODELS = [
    # id, file, arch, survey
    ('eclipse_compact', 'eclipse_compact_resnet_d4', 'compact', 'eclipse'),
    ('eclipse_equivariant', 'eclipse_d4_equivariant', 'equivariant', 'eclipse'),
    ('eclipse_vit', 'eclipse_lens_vit_d4', 'vit', 'eclipse'),
    ('eclipse_resnet18', 'eclipse_resnet18_d4', 'resnet18', 'eclipse'),
    ('legacy_compact', 'legacy_compact_resnet_d4', 'compact', 'legacy'),
    ('legacy_compact_field', 'legacy_compact_field_trained', 'compact', 'legacy'),
    ('legacy_equivariant', 'legacy_d4_equivariant', 'equivariant', 'legacy'),
    ('legacy_vit', 'legacy_lens_vit_d4', 'vit', 'legacy'),
    ('legacy_resnet18', 'legacy_resnet18_d4', 'resnet18', 'legacy'),
]

if __name__ == '__main__':
    src, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    for mid, f, arch, survey in MODELS:
        sd = ptload.load(os.path.join(src, f + '.pt'))
        g = BUILD[arch](sd, mid)
        g.save(out, dict(arch=arch, survey=survey, source='models/%s.pt' % f))
        print(mid, arch, 'params(graph)=', g.n, 'MB fp16=', round(g.n * 2 / 1e6, 2))
