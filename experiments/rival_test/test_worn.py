"""Behaviour of worn.py."""

import unittest
import torch
from errors import Rays
from worn import DELAY, NOISE, SLOW, shortened, worn


def random():
    return torch.Generator().manual_seed(1)


class WornTest(unittest.TestCase):
    def test_it_does_what_the_errors_do_while_driving(self):
        true = 1 + 5 * torch.rand(40, 6, 11)
        step = iter(true)
        sensor = Rays(
            lambda *a, **k: next(step), 1, {"noise": NOISE, "missed": 0, "slow": SLOW, "delay": DELAY}, 0.02, random()
        )
        driving = torch.stack([sensor(None, None, true[0], None, None, 0.1, 6.0) for _ in range(40)])
        self.assertTrue(torch.allclose(worn(true, random()), driving))
        self.assertGreater((driving - true).abs().mean(), 0.1)

    def test_only_rays_that_reach_beyond_the_goal_are_shortened_and_end_behind_it(self):
        rays = 1 + 5 * torch.rand(50, 6, 11)
        goal = torch.tensor([1.8, 2.4]).expand(50, 6, 2)
        out = shortened(rays, goal, random())
        far = rays > 3.35  # the goal is 3 m away
        self.assertTrue((out[~far] == rays[~far]).all())
        self.assertTrue(((out[far] >= 3.35) & (out[far] <= rays[far])).all())
        self.assertGreater((rays - out)[far].mean(), 0.5)


if __name__ == "__main__":
    unittest.main()
