import math, unittest
import torch
import errors as e

GPU = "cuda"


def random():
    return torch.Generator(GPU).manual_seed(0)


def everyone(n, value=True):
    return torch.full((n,), value, device=GPU)


def walk(drift, places):
    """The believed places and heading errors along a walk; all robots walk the same way."""
    n = len(drift.at)
    found = [drift(torch.tensor([p], device=GPU).expand(n, 2), everyone(n, i == 0)) for i, p in enumerate(places)]
    return [f[0].clone() for f in found], [f[1].clone() for f in found]


class Drifting(unittest.TestCase):
    straight = [(0.05 * i, 1.0) for i in range(201)]  # 10 m

    def test_none(self):
        at, off = walk(e.Drift(5, 0.0, 0.0, random()), self.straight)
        self.assertTrue(torch.allclose(at[-1], torch.tensor([10.0, 1.0], device=GPU), atol=1e-4))
        self.assertEqual(off[-1].abs().max(), 0)

    def test_two_percent_is_twenty_centimetres_after_ten_metres(self):
        at, _ = walk(e.Drift(1000, 0.02, 0.0, random()), self.straight)
        wrong = at[-1] - torch.tensor([10.0, 1.0], device=GPU)
        self.assertTrue(torch.allclose(wrong.norm(dim=1), torch.tensor(0.2, device=GPU), atol=1e-4))
        self.assertLess(wrong.mean(0).norm(), 0.02)  # in all directions

    def test_a_way_back_does_not_undo_it(self):
        at, _ = walk(e.Drift(1, 0.02, 0.0, random()), self.straight + self.straight[::-1][1:])
        self.assertAlmostEqual((at[-1] - at[0]).norm().item(), 0.4, 3)

    def test_heading(self):
        at, off = walk(e.Drift(1000, 0.0, 0.01, random()), self.straight)
        self.assertTrue(torch.allclose(off[-1].abs(), torch.tensor(0.1, device=GPU), atol=1e-4))
        self.assertAlmostEqual((off[-1] > 0).float().mean().item(), 0.5, 1)
        self.assertTrue(torch.allclose((at[-1][:, 1] - 1).abs(), torch.tensor(0.5, device=GPU), atol=0.01))
        self.assertTrue(
            ((at[-1][:, 1] > 1) == (off[-1] > 0)).all()
        )  # 10 m on an arc of 0.01 radians a metre: 10 * 10 * 0.01 / 2 to that side

    def test_a_new_episode_begins_without_error(self):
        drift = e.Drift(2, 0.1, 0.1, random())
        walk(drift, self.straight)
        at, off = drift(torch.tensor([[3.0, 3.0], [10.0, 1.0]], device=GPU), torch.tensor([True, False], device=GPU))
        self.assertEqual(at[0].tolist(), [3.0, 3.0])
        self.assertEqual(off[0], 0)
        self.assertNotEqual(off[1], 0)


class Moving(unittest.TestCase):
    def go(self, speed, share, steps):
        places = torch.rand(1000, 8, 2, device=GPU) * torch.tensor([5.5, 4.0], device=GPU) + torch.tensor(
            [1.5, -2.0], device=GPU
        )
        movers = e.Movers(1000, 8, speed, share, random())
        every = [places]
        for i in range(steps):
            every.append(movers(every[-1], everyone(1000, i == 0), 0.02))
        return torch.stack(every)

    def test_speed_and_share(self):
        every = self.go(1.3, 0.5, 1)
        speed = (every[1] - every[0]).norm(dim=-1) / 0.02
        moves = speed > 0
        self.assertTrue(torch.allclose(speed[moves], torch.tensor(1.3, device=GPU), atol=1e-3))
        self.assertAlmostEqual(moves.float().mean().item(), 0.5, 1)

    def test_they_stay_in_the_field(self):
        every = self.go(1.5, 1.0, 450)
        self.assertGreaterEqual(every[..., 0].min(), 1.46)
        self.assertLessEqual(every[..., 0].max(), 7.04)
        self.assertLessEqual(every[..., 1].abs().max(), 2.04)

    def test_none(self):
        every = self.go(0.0, 1.0, 5)
        self.assertTrue(torch.equal(every[0], every[-1]))


class Seeing(unittest.TestCase):
    """The rays stand for themselves here: obstacle i is seen at i + 2 metres by all three rays."""

    def see(self, steps, **errors):
        rays = e.Rays(
            lambda x, y, angles, place, radius, min_, max_: place,
            3,
            {"noise": 0.0, "missed": 0.0, "delay": 0, "slow": 0.0, **errors},
            0.02,
            random(),
        )
        angles = torch.zeros(2000, 3, device=GPU)
        every = []
        for t in range(steps):
            every.append(
                torch.stack(
                    [
                        rays(None, None, angles, torch.full_like(angles, i + 2.0 + 0.01 * t), 0.4, 0.1, 6.0)
                        for i in range(3)
                    ]
                ).amin(0)
            )
        return torch.stack(every)

    def test_none(self):
        self.assertTrue(torch.allclose(self.see(3)[:, 0, 0], torch.tensor([2.0, 2.01, 2.02], device=GPU)))

    def test_noise(self):
        for slow in (0.0, 0.5):
            off = torch.log2(
                self.see(200, noise=0.18, slow=slow) / (2 + 0.01 * torch.arange(200, device=GPU)[:, None, None])
            )[:100]
            self.assertAlmostEqual(off.std().item(), 0.18, 2)
            self.assertAlmostEqual(off.mean().item(), 0, 2)

    def test_slow_noise_is_similar_a_moment_later(self):
        alike = lambda slow, later: torch.corrcoef(
            torch.log2(self.see(later + 1, noise=0.18, slow=slow)[[0, later]]).flatten(1)
        )[0, 1].item()
        self.assertAlmostEqual(alike(0.5, 25), math.exp(-1), 1)
        self.assertAlmostEqual(alike(0.0, 1), 0, 1)

    def test_delay(self):
        self.assertTrue(
            torch.allclose(self.see(6, delay=3)[:, 0, 0], torch.tensor([2.0, 2.0, 2.0, 2.0, 2.01, 2.02], device=GPU))
        )

    def test_missed(self):
        seen = self.see(1, missed=0.3)[0, :, 0]
        self.assertAlmostEqual((seen > 2.5).float().mean().item(), 0.3, 1)
        self.assertAlmostEqual((seen > 5.5).float().mean().item(), 0.027, 1)
        self.assertEqual(self.see(1, missed=0.3)[0].std(1).max(), 0)  # an obstacle is overlooked by all rays at once
