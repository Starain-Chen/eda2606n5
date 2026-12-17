"""Style-adaptive colour roles for schematic structure.

The geometry layer needs two complementary colour roles, not two specific hues:
the ink used for symbol outlines and pin stems, and the ink used for wires.
JLC sheets happen to use red/green; Altium reader sheets use brown pins on blue
wires; KiCad uses its own palette. Choosing the roles from the image keeps every
downstream routine (rectangles, tips, grounds, wire tracing) unchanged.

The selector deliberately rejects *filled* areas: an IC body fill is the largest
coloured region on many sheets and would otherwise be mistaken for the wire ink.
"""
import numpy as np
from scipy import ndimage as ndi

DISK = np.array([[0, 0, 1, 1, 1, 0, 0],
                 [0, 1, 1, 1, 1, 1, 0],
                 [1, 1, 1, 1, 1, 1, 1],
                 [1, 1, 1, 1, 1, 1, 1],
                 [1, 1, 1, 1, 1, 1, 1],
                 [0, 1, 1, 1, 1, 1, 0],
                 [0, 0, 1, 1, 1, 0, 0]], dtype=bool)


def _hsv(a):
    r, g, b = a[..., 0].astype(np.float32), a[..., 1].astype(np.float32), a[..., 2].astype(np.float32)
    mx = a.max(axis=2).astype(np.float32)
    mn = a.min(axis=2).astype(np.float32)
    d = mx - mn
    hue = np.zeros_like(mx)
    nz = d > 0
    rmax = nz & (mx == r)
    gmax = nz & (mx == g) & ~rmax
    bmax = nz & (mx == b) & ~rmax & ~gmax
    with np.errstate(invalid='ignore', divide='ignore'):
        hue[rmax] = (60.0 * ((g[rmax] - b[rmax]) / d[rmax]) + 360.0) % 360.0
        hue[gmax] = 60.0 * ((b[gmax] - r[gmax]) / d[gmax]) + 120.0
        hue[bmax] = 60.0 * ((r[bmax] - g[bmax]) / d[bmax]) + 240.0
    return hue, d, mx


def _frame_free(mask, ratio=0.92):
    """Drop sheet borders: only components that hug an edge and span an axis."""
    h, w = mask.shape
    labels, count = ndi.label(mask)
    if not count:
        return mask
    keep = np.zeros_like(mask)
    for i, sl in enumerate(ndi.find_objects(labels), 1):
        if sl is None:
            continue
        ys, xs = sl
        wide = (xs.stop - xs.start) > ratio * w
        tall = (ys.stop - ys.start) > ratio * h
        on_edge = (xs.start <= 2 or ys.start <= 2 or xs.stop >= w - 2 or ys.stop >= h - 2)
        if on_edge and (wide or tall):
            continue
        keep[sl][labels[sl] == i] = True
    return keep


def _long(mask, length=28):
    return (ndi.binary_opening(mask, structure=np.ones((1, length))) |
            ndi.binary_opening(mask, structure=np.ones((length, 1))))


def classes(a, background=None):
    """Candidate ink classes: hue bins plus one neutral/dark class."""
    hue, sat, val = _hsv(a)
    if background is None:
        flat = a.reshape(-1, 3)
        colours, counts = np.unique(flat, axis=0, return_counts=True)
        background = colours[int(counts.argmax())]
    distance = np.abs(a - background.astype(np.int16)).sum(axis=2)
    foreground = distance > 60
    coloured = foreground & (sat >= 55) & (val >= 55)
    neutral = foreground & (sat < 55) & (val < 150)
    area = a.shape[0] * a.shape[1]
    out = {}
    index = (hue // 24).astype(np.int16)
    for k in range(15):
        mask = coloured & (index == k)
        if mask.sum() >= 0.0002 * area:
            out[f'h{k * 24:03d}'] = mask
    if neutral.sum() >= 0.0002 * area:
        out['dark'] = neutral
    return {name: _frame_free(mask) for name, mask in out.items()}


def _stats(mask):
    solid = ndi.binary_opening(mask, structure=DISK).sum()
    longmask = _long(mask)
    mass = max(1, int(mask.sum()))
    return {'mass': mass, 'long': int(longmask.sum()),
            'fill': float(solid) / mass, 'long_ratio': float(longmask.sum()) / mass}


def select(a):
    """Choose (symbol ink class, wire ink class) for this drawing, or None."""
    candidates = classes(a)
    if len(candidates) < 2:
        return None
    stats = {name: _stats(mask) for name, mask in candidates.items()}
    area = a.shape[0] * a.shape[1]
    wires = [n for n, s in stats.items()
             if s['fill'] < 0.35 and s['long'] >= 0.0005 * area and s['mass'] >= 0.0004 * area]
    if not wires:
        wires = [n for n, s in stats.items() if s['long'] >= 0.0005 * area]
    if not wires:
        return None
    wire = max(wires, key=lambda n: stats[n]['long'])
    symbols = [n for n in stats if n != wire and stats[n]['fill'] < 0.45]
    if not symbols:
        symbols = [n for n in stats if n != wire]
    if not symbols:
        return None
    symbol = max(symbols, key=lambda n: stats[n]['mass'])
    return {'symbol': symbol, 'wire': wire}


def masks_for(a, spec):
    """Recompute the two role masks for a possibly different crop/scale."""
    if not spec:
        return None, None
    candidates = classes(a)
    symbol = candidates.get(spec.get('symbol'))
    wire = candidates.get(spec.get('wire'))
    if symbol is None or wire is None or not wire.any():
        return None, None
    return symbol, wire
