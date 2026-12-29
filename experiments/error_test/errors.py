"""What a real robot gets wrong, the same for every system. Draws its own random numbers, so the maps stay those of
the official program.
"""

import math
from collections import deque
from statistics import NormalDist
import torch

FIELD = torch.tensor(
    [[1.5, -2.0], [7.0, 2.0]]
)  # corners of the field in which the official program places the obstacles, around each origin


def turned(v, angle):
    """The vectors turned to the left by the angles."""
    c, s = torch.cos(angle), torch.sin(angle)
    return torch.stack([c * v[..., 0] - s * v[..., 1], s * v[..., 0] + c * v[..., 1]], -1)


class Drift:
    """Where the robot believes it is. The error grows with the distance travelled: by `share` of it in one
    direction, and by `turn` radians a metre in the heading. Direction and side are drawn for each episode.
    """

    def __init__(self, robots, share, turn, random):
        self.share, self.turn, self.random = share, turn, random
        self.last, self.at, self.direction = torch.zeros(3, robots, 2, device=random.device)
        self.off, self.side = torch.zeros(2, robots, device=random.device)

    def __call__(self, at, new):
        """Takes the true place, returns the believed one and by how much the believed heading is off. New episodes
        begin without error.
        """
        draw = torch.rand(2, len(at), generator=self.random, device=at.device)
        angle = 2 * math.pi * draw[0]
        self.direction = torch.where(
            new[:, None], torch.stack([torch.cos(angle), torch.sin(angle)], -1), self.direction
        )
        self.side = torch.where(new, torch.where(draw[1] < 0.5, -1.0, 1.0), self.side)
        step = torch.where(new[:, None], 0.0, at - self.last)
        length = step.norm(dim=-1)
        self.last = at.clone()
        self.off = torch.where(new, 0.0, self.off + self.turn * self.side * length)
        self.at = torch.where(
            new[:, None], at, self.at + turned(step, self.off) + self.share * length[:, None] * self.direction
        )
        return self.at, self.off


class Movers:
    """Obstacles that walk: each one with the chance `share`, at `speed`, straight on in a direction drawn for each
    episode, turning back at the edges of the field.
    """

    def __init__(self, robots, obstacles, speed, share, random):
        self.speed, self.share, self.random = speed, share, random
        self.velocity = torch.zeros(robots, obstacles, 2, device=random.device)

    def __call__(self, at, new, time):
        """Takes the obstacles' places around the origin and returns those `time` seconds later."""
        draw = torch.rand(2, *at.shape[:2], generator=self.random, device=at.device)
        angle = 2 * math.pi * draw[0]
        speed = self.speed * (draw[1] < self.share)
        self.velocity = torch.where(
            new[:, None, None], speed[..., None] * torch.stack([torch.cos(angle), torch.sin(angle)], -1), self.velocity
        )
        low, high = FIELD.to(at.device)
        self.velocity = torch.where(
            (at < low) & (self.velocity < 0) | (at > high) & (self.velocity > 0), -self.velocity, self.velocity
        )
        return at + self.velocity * time


class Slowly:
    """Random numbers with a standard normal distribution that change gradually: after `time` seconds a third is
    left of what they were. With 0 they are new at every step.
    """

    def __init__(self, time, step, random):
        self.keep, self.random, self.now = math.exp(-step / time) if time else 0.0, random, None

    def __call__(self, *shape):
        fresh = torch.randn(*shape, generator=self.random, device=self.random.device)
        self.now = fresh if self.now is None else self.keep * self.now + math.sqrt(1 - self.keep**2) * fresh
        return self.now


class Rays:
    """Takes the place of the official function that measures the rays to one obstacle. It answers with the longest
    distance until it is asked for the last obstacle, and then with the wrong rays to all of them; the official
    program keeps the shortest answer.
    Each ray is off by a factor (`noise` is its standard deviation in log2), each obstacle is overlooked with
    the chance `missed`, and the rays are `delay` steps old. `slow` is the time in seconds in which the first
    two change.
    """

    def __init__(self, measure, obstacles, errors, step, random):
        self.measure, self.obstacles, self.noise, self.missed, self.found, self.recent = (
            measure,
            obstacles,
            errors["noise"],
            errors["missed"],
            [],
            deque(maxlen=errors["delay"] + 1),
        )
        self.factor, self.eye = Slowly(errors["slow"], step, random), Slowly(errors["slow"], step, random)

    def __call__(self, x, y, angles, place, radius, min_, max_):
        self.found.append(self.measure(x, y, angles, place, radius=radius, min_=min_, max_=max_))
        if len(self.found) < self.obstacles:
            return torch.full_like(angles, max_)
        rays, self.found = torch.stack(self.found, 1), []
        overlooked = (
            self.eye(*rays.shape[:2]) < NormalDist().inv_cdf(self.missed)
            if self.missed
            else torch.zeros(rays.shape[:2], dtype=torch.bool, device=rays.device)
        )
        shortest = torch.where(overlooked[..., None], max_, rays).amin(1)
        self.recent.append(
            (shortest * 2 ** (self.noise * self.factor(*shortest.shape))).clamp(min_, max_) if self.noise else shortest
        )
        return self.recent[0]
