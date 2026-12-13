"""Reference direct-path labels for the exact same unquantized cloud volume."""
import argparse
import json
from pathlib import Path
import numpy as np


def trace_sun(beta, meta, elevation, azimuth):
    """Integrate from the sea along the sun vector using layer midpoints."""
    if not 0 < elevation <= 90:
        raise ValueError('Solar elevation must be in (0, 90] degrees')
    e, a = np.deg2rad([elevation, azimuth])
    dz, dx = meta['dz'], meta['dx']
    x_step, y_step = np.array([np.sin(a), np.cos(a)]) / np.tan(e) / dx
    h, w = beta.shape[1:]
    tau = np.zeros((h, w), np.float64)
    for k, layer in enumerate(beta):
        z = meta['base'] + (k + .5) * dz
        sx, sy = z * x_step, z * y_step
        x0, y0 = int(np.floor(sx)), int(np.floor(sy))
        fx, fy = sx - x0, sy - y0
        for x, wx in [(x0, 1 - fx), (x0 + 1, fx)]:
            for y, wy in [(y0, 1 - fy), (y0 + 1, fy)]:
                if abs(x) >= w or abs(y) >= h:
                    continue
                left, right = max(0, -x), min(w, w - x)
                low, high = max(0, -y), min(h, h - y)
                tau[low:high, left:right] += layer[low + y:high + y, left + x:right + x].astype(np.float64) * (wx * wy)
    return tau * dz / np.sin(e)


def targets(beta, meta, elevation, azimuth):
    if not (np.isfinite(beta).all() and (beta >= 0).all()):
        raise ValueError('Extinction must be finite and nonnegative')
    dz = meta['dz']
    tau = beta.sum(0, dtype=np.float64) * dz
    sun = trace_sun(beta, meta, elevation, azimuth)
    mask = beta > .001
    base = np.where(mask.any(0), meta['base'] + dz * mask.argmax(0), np.nan)
    top = np.where(mask.any(0), meta['base'] + dz * (len(beta) - mask[::-1].argmax(0)), np.nan)
    arrays = {'tau': tau, 'tau_sun': sun, 't_up': np.exp(-tau), 't_down': np.exp(-sun),
              'cloud_base_m': base, 'cloud_top_m': top}
    return {k: v.astype(np.float32) for k, v in arrays.items()}


def verify(beta, meta, labels):
    # Independent identities for a clear column, overhead sun and 45-degree slab.
    zenith = trace_sun(beta, meta, 90., 0.)
    err = float(np.max(abs(zenith - beta.sum(0, dtype=np.float64) * meta['dz'])))
    assert err < 1e-8
    dx, dz = meta['dx'], meta['dz']
    width = max(14, int(np.ceil(6 * dz / dx)) + 8)
    slab = np.full((5, 6, width), .01, np.float32)
    slab_meta = dict(meta, base=0.)
    inclined = trace_sun(slab, slab_meta, 45., 90.)
    clear_cols = max(1, width - int(np.ceil(5 * dz / dx)) - 1)
    np.testing.assert_allclose(inclined[:, :clear_cols], .01 * 5 * dz * np.sqrt(2), atol=1.e-6)
    assert not trace_sun(slab * 0., slab_meta, 45., 45.).any()
    # A point located above x=src_x must cast westwards by 2.5*dz/dx under an eastern 45-deg sun.
    src_x = width - 2
    block = slab * 0.
    block[2, 3, src_x] = 1.
    a = trace_sun(block, slab_meta, 45., 90.)
    expected_x = src_x - 2.5 * dz / dx
    assert abs((a * np.arange(width)).sum() / a.sum() - expected_x) < 1e-6
    errors = []
    for key, t in [('tau', 't_up'), ('tau_sun', 't_down')]:
        target = labels[t]
        assert np.isfinite(target).all() and 0 <= target.min() <= target.max() <= 1
        errors.append(float(abs(np.exp(-labels[key].astype(np.float64)) - target).max()))
    assert max(errors) < 1e-6
    print('Zenith tau max residual = %.3g, Beer-Lambert max residual = %.3g' % (err, max(errors)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--volume', type=Path, default=Path('output/street3d/streets.npz'))
    ap.add_argument('--out', type=Path)
    ap.add_argument('--elevation', type=float, default=38.)
    ap.add_argument('--azimuth', type=float, default=335.)
    args = ap.parse_args()
    with np.load(args.volume, allow_pickle=False) as d:
        beta = d['beta']
        meta = json.loads(str(d['metadata']))
    labels = targets(beta, meta, args.elevation, args.azimuth)
    verify(beta, meta, labels)
    meta.update(elevation_deg=args.elevation, azimuth_deg=args.azimuth,
                azimuth_convention='clockwise from north (+y), east is +x',
                indexing='[y,x], y increases northwards, x downwind',
                height_threshold_m_inverse=.001, source='unquantized_beta')
    out = args.out or args.volume.with_name('direct_labels.npz')
    out.parent.mkdir(exist_ok=True, parents=True)
    if out.resolve() == args.volume.resolve():
        raise ValueError('Use distinct output and volume paths')
    np.savez_compressed(out, **labels, metadata=json.dumps(meta))
    print(out)


if __name__ == '__main__':
    main()
