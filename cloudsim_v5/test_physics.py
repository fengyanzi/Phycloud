"""Run with python -m unittest cloudsim_v5.test_physics -v"""
import unittest
from dataclasses import replace
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
import torch
from . import Scene, simulate, CLOUD_TYPES, MIXED_RECIPES
from .config import PROFILES
from .weather import Volume, adjust
from .transport import march, linear
from .supervision import audit_rays, reference_tau, check_tile, load_targets, load_rays, transport_loss


class TestPhysics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(min(4, cls.threads))
        cls.im = np.random.default_rng(4).integers(0, 256, (112, 125, 3), np.uint8)
        cls.s = Scene(origin_m=(2624.0, 776.0), grid_m=12, levels=9, steps=3, cloud_amount=0.64)
        cls.dev = "cpu"

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def fields(self, cfg, case, img=None):
        typ, recipe = ("mixed", case) if case in MIXED_RECIPES else (case, None)
        return simulate(self.im if img is None else img, cfg, typ, recipe, self.dev)[:2]

    def test_all_types_close_and_finite(self):
        for kind in CLOUD_TYPES + MIXED_RECIPES:
            with self.subTest(kind=kind):
                rgb, maps = self.fields(self.s, kind)
                check_tile(self.im, rgb, maps)
                self.assertTrue((maps["t_detail"] + 1e-6 >= maps["t_up"]).all())
                if kind in ("haze", "fog"):
                    self.assertGreater(maps["tau"].max(), 0.0)
                    np.testing.assert_array_equal(maps["tau"], maps["tau_" + kind])

    def test_zero_extinction_retains_white(self):
        for kind in ("haze", "cellular_cumulus", "veil_cumulus"):
            rgb, a = self.fields(replace(self.s, strength=0), kind)
            np.testing.assert_array_equal(rgb, self.im)
            np.testing.assert_array_equal(a["t_up"], 1)
            np.testing.assert_array_equal(a["shadow"], 0)

    def test_water_exchange(self):
        q = torch.tensor([6.0, 12.0])
        l = torch.tensor([0.1, 0.0])
        t = torch.full_like(q, 10.0)
        v2, l2, t2 = adjust(q, l, t, 960.0)
        torch.testing.assert_close(q + l, v2 + l2)
        self.assertTrue(l2[0] < l[0] and l2[1] > l[1])
        torch.testing.assert_close(t + 2.49 * q, t2 + 2.49 * v2)

    def test_analytic_homogeneous_slab(self):
        p = replace(PROFILES["thin"], base=4.0, depth=12.0)
        beta = torch.full((6, 64, 64), 0.075)
        v = Volume(beta, -32.0, -32.0, 1.0, p)
        x, y = torch.zeros((2, 2)), torch.ones((2, 2))
        for z in (0.0, 25.0, 55.0):
            s = replace(self.s, sun_zenith_deg=z)
            tau, _ = march(v, s, x, y, 0.0)
            np.testing.assert_allclose(tau.numpy(), 0.9 / s.mu, rtol=2e-6)
            r = reference_tau(v, x.flatten().numpy(), y.flatten().numpy(), s.slope)
            np.testing.assert_allclose(r, 0.9 / s.mu, rtol=2e-6)

    def test_fixed_view_changing_sun(self):
        other = replace(self.s, sun_zenith_deg=53.0, sun_azimuth_deg=112.0)
        for kind in ("cellular_cumulus", "veil_cumulus"):
            _, a = self.fields(self.s, kind)
            _, b = self.fields(other, kind)
            for key in ("tau", "t_up", "opacity", "t_detail"):
                np.testing.assert_array_equal(a[key], b[key])
            self.assertGreater(np.abs(a["path"] - b["path"]).max(), 0.001)

    def test_vertical_sun(self):
        _, a = self.fields(replace(self.s, sun_zenith_deg=0.0), "haze_cumulus_cirrus")
        for up, down in (("tau", "tau_sun"), ("t_up", "t_down")):
            np.testing.assert_array_equal(a[up], a[down])

    def test_repeatable_world_tiles_and_crop(self):
        rgb, a = self.fields(self.s, "cellular_cumulus")
        rgb2, b = self.fields(replace(self.s, tile=64), "cellular_cumulus")
        self.assertLessEqual(np.abs(rgb.astype(int) - rgb2).max(), 1)
        np.testing.assert_allclose(a["tau"], b["tau"], atol=0.001)
        x0, y0 = self.s.origin_m
        roi = np.s_[20:89, 18:100]
        sub = replace(self.s, origin_m=(x0 + 18 * self.s.gsd_m, y0 + 20 * self.s.gsd_m))
        _, c = self.fields(sub, "cellular_cumulus", self.im[roi])
        for key in ("tau", "tau_sun", "t_up", "t_down"):
            np.testing.assert_allclose(a[key][roi], c[key], atol=0.001)

    def test_direct_transmission_independent_quadrature(self):
        _, a = self.fields(self.s, "veil_cumulus")
        r, c = slice(0, 112), slice(0, 125)
        _, audit = audit_rays(self.s, "mixed", "veil_cumulus", r, c, a, self.dev, 64)
        self.assertLess(audit["t_up_max"], 0.0005)
        self.assertLess(audit["t_down_mae"], 0.002)

    def test_targets_and_gradients(self):
        _, a = self.fields(self.s, "cellular_cumulus")
        with TemporaryDirectory() as d:
            path = Path(d) / "tile.npz"
            np.savez(path, **a)
            y = load_targets(path)
            anchors, _ = audit_rays(
                self.s, "mixed", "cellular_cumulus", slice(0, 112), slice(0, 125), a, self.dev, 32
            )
            np.savez(Path(d) / "rays.npz", **anchors)
            ref = load_rays(Path(d) / "rays.npz")
        clear = linear(torch.from_numpy(self.im).permute(2, 0, 1)[None].float() / 255)
        q = {k: y[k] for k in ("tau", "t_up", "path", "t_detail", "adjacency")}
        loss, _ = transport_loss(q, y, clear)
        self.assertLess(loss.item(), 1.0e-6)
        pred = {k: (v + 0.01).requires_grad_() for k, v in q.items()}
        loss, terms = transport_loss(pred, y, clear, rays=ref)
        self.assertGreater(terms["rays"].item(), 0.0)
        loss.backward()
        for x in pred.values():
            self.assertTrue(torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0)


if __name__ == "__main__":
    unittest.main()
