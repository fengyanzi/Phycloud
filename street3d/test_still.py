"""Checks for the offline still: Beer-Lambert on a uniform interior, and brighter thick clouds once higher scatter orders are on."""
import unittest

import torch

from street3d.still import _sample, render, sun_and_zenith_tau


def _meta(nx=24, ny=24, nz=16, dx=10.0, dz=10.0, base=0.0):
    return {
        "nx": nx,
        "ny": ny,
        "nz": nz,
        "dx": dx,
        "dz": dz,
        "base": base,
        "depth": nz * dz,
        "lx": nx * dx,
        "ly": ny * dx,
        "cloudType": "test",
        "seed": 1,
    }


def _view(width, height, eye, forward):
    return {
        "width": width,
        "height": height,
        "eye": eye,
        "forward": forward,
        "right": [1.0, 0.0, 0.0],
        "up": [0.0, 1.0, 0.0],
        "ortho": 0.0,
        "fovY": 0.0,
        "sun": [0.0, 0.0, 1.0],
        "gain": 1.0,
        "vertScale": 1.0,
    }


class StillTests(unittest.TestCase):
    def test_interior_sample_matches_constant_field(self):
        beta = torch.full((8, 8, 8), 0.02)
        field = beta[None]
        center = torch.tensor([[40.0, 40.0, 40.0]])
        got = _sample(field, center, 10.0, 10.0, 10.0, 0.0)
        self.assertAlmostEqual(float(got[0, 0]), 0.02, places=4)

    def test_vertical_optical_depth_of_a_uniform_slab(self):
        beta = torch.full((12, 8, 8), 0.01)
        sun = torch.tensor([0.0, 0.0, 1.0])
        tau_sun, tau_up, column = sun_and_zenith_tau(beta, 10.0, 10.0, sun)
        # Center of the lowest layer: eleven full layers plus half of its own.
        self.assertAlmostEqual(float(tau_up[0, 4, 4]), 0.01 * 10.0 * 11.5, places=3)
        self.assertAlmostEqual(float(column[4, 4]), 0.01 * 10.0 * 12.0, places=3)
        self.assertAlmostEqual(float(tau_sun[0, 4, 4]), float(tau_up[0, 4, 4]), places=3)

    def test_primary_ray_extinguishes_a_clear_sky(self):
        torch.manual_seed(0)
        beta = torch.zeros(8, 8, 8)
        beta[2:6] = 0.2
        meta = _meta(8, 8, 8, 10.0, 10.0)
        # Look straight down through the domain center. fov 0 keeps the center pixel on the forward axis.
        view = _view(5, 5, [0.0, 0.0, 0.2], [0.0, 0.0, -1.0])
        cloudy = render(beta, meta, view, step_m=2.0, batch=8)
        empty = render(torch.zeros_like(beta), meta, view, step_m=2.0, batch=8)
        self.assertGreater(float((cloudy - empty).abs().sum()), 0.05)
        self.assertGreater(float(cloudy[2, 2].sum()), float(empty[2, 2].sum()))

    def test_higher_orders_brighten_the_cloud_base(self):
        # Looking up into an optically thick slab. Single scatter at the base is
        # dark because the sun is extinguished; later orders still diffuse light down.
        beta = torch.full((10, 6, 6), 0.05)
        meta = _meta(6, 6, 10, 20.0, 20.0)
        view = _view(3, 3, [0.0, 0.0, -0.05], [0.0, 0.0, 1.0])
        view["up"] = [0.0, 1.0, 0.0]
        single = render(beta, meta, view, step_m=5.0, batch=4, n_orders=1)
        several = render(beta, meta, view, step_m=5.0, batch=4, n_orders=3)
        self.assertGreater(float(several[1, 1].sum()), float(single[1, 1].sum()))


if __name__ == "__main__":
    unittest.main()
