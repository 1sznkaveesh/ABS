"""Behaviour of tracker.py on small worlds with exact rays."""

import math, unittest
import torch
from errors import turned
from tracker import SETTINGS, Tracker


def world(places, speeds, walks=(0.0, 0.0), turns=0.0, steps=60):
    """What a robot sees that walks and turns at a constant rate among round obstacles, in the columns that the
    estimator gets, and the true speeds for each ray.
    """
    theta = torch.linspace(-math.pi / 4, math.pi / 4, 11)
    at, heading, rows, truth = torch.zeros(2), torch.tensor(0.0), [], []
    places, speeds = torch.tensor(places), torch.tensor(speeds)
    for t in range(steps):
        seen = turned(places + speeds * t * 0.02 - at, -heading) + torch.tensor([0.05, 0.0])
        d = torch.stack([theta.cos(), theta.sin()], -1)
        along = seen @ d.T
        off = (seen**2).sum(-1, keepdim=True) - along**2  # by obstacle and ray
        reach = torch.where((along > 0) & (off < 0.16), along - (0.16 - off).clamp(min=0).sqrt(), torch.inf)
        ray, which = reach.min(0)
        hit = ray < 6
        row = torch.zeros(30)
        row[:2] = torch.tensor(walks)
        row[5] = turns
        row[19:] = ray.clamp(max=6.0).log2()
        rows.append(row)
        truth.append((turned(speeds, -heading)[which] * hit[:, None]).flatten())
        at = at + turned(torch.tensor(walks), heading) * 0.02
        heading = heading + turns * 0.02
    return torch.stack(rows)[:, None], torch.stack(truth)[:, None]


class TrackerTest(unittest.TestCase):
    def test_it_finds_the_speed_of_obstacles_that_come_nearer_or_cross(self):
        x, truth = world([[4.0, 1.0], [3.0, -1.5]], [[-1.34, 0.0], [0.0, 1.0]])
        found = Tracker()(x)
        known = truth[30:].unflatten(-1, (11, 2)).norm(dim=-1) > 0
        self.assertGreater(known.sum(), 60)
        self.assertLess((found - truth)[30:].unflatten(-1, (11, 2)).norm(dim=-1)[known].median(), 0.2)
        self.assertEqual(
            found[truth == 0].abs()[x[..., 19:].repeat_interleave(2, -1)[truth == 0] >= 2.584].max(), 0
        )  # rays that meet nothing have speed 0

    def test_what_stands_still_stands_still_although_the_robot_walks_and_turns(self):
        x, _ = world([[4.0, 0.3], [3.0, -1.0]], [[0.0, 0.0], [0.0, 0.0]], walks=(1.5, 0.3), turns=0.8)
        self.assertLess(Tracker()(x)[20:].abs().median(), 0.15)

    def test_slow_errors_of_the_sensor_are_not_taken_for_motion(self):
        x, _ = world([[3.0, 0.0]], [[0.0, 0.0]], steps=200)
        x = x.repeat(1, 200, 1)
        x[..., 19:] += 0.15 * torch.sin(torch.arange(200)[:, None, None] * 0.02 / 0.5 + 6.28 * torch.rand(1, 200, 1))
        wrong = [Tracker({**SETTINGS, "swing": swing})(x)[50:].abs().mean() for swing in (1e-3, 0.1)]
        self.assertLess(wrong[1], wrong[0] / 2)  # all rays are off by the same share

    def test_robots_do_not_disturb_each_other_and_a_new_run_begins_empty(self):
        a, _ = world([[4.0, 0.3]], [[-1.34, 0.0]])
        b, _ = world([[2.4, 0.3]], [[0.0, 1.0]])
        alone = [Tracker()(x) for x in (a, b)]
        both = Tracker()(torch.cat([a, b], 1))
        self.assertTrue(torch.allclose(both, torch.cat(alone, 1), atol=1e-5))
        tracker, before, out = Tracker(), None, []
        for t in range(120):
            now, before = tracker.step((a if t < 60 else b)[[t % 60]], before, torch.tensor([t == 60]))
            out.append(now)
        self.assertTrue(torch.allclose(torch.cat(out), torch.cat(alone), atol=1e-5))


if __name__ == "__main__":
    unittest.main()
