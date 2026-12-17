"""Read-only consistency checks for one CloudStreets experiment. NumPy only."""
import argparse
import base64
import gzip
import json
from pathlib import Path
import re

import numpy as np

from .labels import targets


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_metadata(archive):
    return json.loads(str(archive["metadata"]))


def check_html(path, beta, meta):
    text = path.read_text(encoding="utf-8")
    data = re.search(r'<script id="data"[^>]*>([^<]*)</script>', text)
    scene = re.search(r"const scene=(\{.*?\});", text)
    require(data and scene, f"{path}: embedded scene or data missing")
    info = json.loads(scene.group(1))
    require(all(info.get(k) == v for k, v in meta.items()), "HTML metadata differs from volume")
    packed = gzip.decompress(base64.b64decode(data.group(1).strip(), validate=True))
    quant = np.frombuffer(packed, dtype=np.uint8).reshape(beta.shape)
    scale = info["scale"]
    require(0 < scale and beta.max() <= scale, "HTML scale clips the field")
    expected = np.rint(np.sqrt(beta / scale) * 255).astype(np.uint8)
    require(np.array_equal(expected, quant), "HTML was built from a different field")
    decoded = quant.astype(np.float32)**2 * (scale / 65025)
    mae = float(np.abs((decoded - beta).sum(axis=0) * meta["dz"]).mean())
    np.testing.assert_allclose(mae, info["tauMae"], atol=1e-7, rtol=1e-5)
    return mae


def inspect(folder, html=None, labels=None):
    with np.load(folder / "streets.npz", allow_pickle=False) as f:
        beta, m = f["beta"], read_metadata(f)
    require(beta.shape == (m["nz"], m["ny"], m["nx"]), "Expected beta[z,y,x]")
    require(beta.dtype == np.float32, "Expected float32 beta")
    require(m["dx"] > 0 and m["dz"] > 0, "Invalid voxel spacing")
    np.testing.assert_allclose([m["lx"], m["ly"], m["depth"]],
                               [m["nx"] * m["dx"], m["ny"] * m["dx"], m["nz"] * m["dz"]])
    with np.load(labels or folder / "direct_labels.npz", allow_pickle=False) as f:
        lm = read_metadata(f)
        require(all(lm.get(k) == v for k, v in m.items()), "Label metadata differs from volume")
        require(lm["height_threshold_m_inverse"] == .001, "Check height threshold in labels.py")
        e, a = lm["elevation_deg"], lm["azimuth_deg"]
        # Recompute from the volume. Detect stale files, including wrong sun angles.
        ref = targets(beta, m, e, a)
        for key, value in ref.items():
            saved = f[key]
            require(saved.shape == beta.shape[1:] and saved.dtype == np.float32,
                    f"{key} must be float32 [y,x]")
            np.testing.assert_allclose(saved, value, rtol=2e-6, atol=1e-7,
                                       equal_nan=True, err_msg=f"Stale or inconsistent {key}")
        err = max(float(np.abs(f[t] - np.exp(-f[k].astype(np.float64))).max())
                  for t, k in (("t_up", "tau"), ("t_down", "tau_sun")))
        require(err < 1e-6, "Direct transmission inconsistent with optical depth")

    tau = beta.sum(axis=0, dtype=np.float64) * m["dz"]
    fraction = float((tau > .5).mean())
    spectrum = np.abs(np.fft.rfft(tau.mean(axis=1)))[1:]
    spacing = m["ly"] / (1 + int(spectrum.argmax())) if spectrum.size and spectrum.max() > 0 else None
    np.testing.assert_allclose([fraction, tau.mean(), beta.max()],
                               [m["fraction"], m["tauMean"], m["betaMax"]], rtol=1e-6, atol=1e-8)
    if spacing is not None:
        np.testing.assert_allclose(spacing, m["pitchSpectrum"])
    mask = np.isfinite(ref["cloud_base_m"])
    thickness = ref["cloud_top_m"][mask] - ref["cloud_base_m"][mask]
    # The 4th harmonic is the prescribed 2304 m spacing for this domain.
    k = round(m["ly"] / m["spacing"])
    power = spectrum**2
    share = float(power[k-1] / power.sum()) if 1 <= k <= len(power) and power.sum() else None
    result = {
        "seed": m["seed"], "roll": m["roll"], "amount": m["cfg"]["cloud_amount"],
        "shape_zyx": list(beta.shape), "sun_elevation_azimuth_deg": [e, a],
        "fraction_tau_gt_0.5": fraction, "mean_tau": float(tau.mean()),
        "peak_spacing_m": spacing, "prescribed_bin": k, "prescribed_power_fraction": share,
        "height_valid_fraction": float(mask.mean()),
        "envelope_m_p10_p50_p90": np.percentile(thickness, [10, 50, 90]).tolist() if thickness.size else [],
        "max_beer_error": err,
    }
    if html is not None:
        result["viewer_quantization_tau_mae"] = check_html(html, beta, m)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=Path("output/street3d"))
    parser.add_argument("--labels", type=Path, help="Override direct_labels.npz")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--html", type=Path, help="Check a repacked viewer against the given folder")
    group.add_argument("--no-html", action="store_true", help="Only check NPZ data")
    args = parser.parse_args()
    if args.no_html:
        html = None
    elif args.html:
        html = args.html
    else:
        default_html = args.folder / "CloudStreets_3D.html"
        if default_html.exists():
            html = default_html
        else:
            candidates = sorted(args.folder.glob("PhyCloud3D_*.html"))
            html = candidates[0] if len(candidates) == 1 else default_html
    print(json.dumps(inspect(args.folder, html, args.labels), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
