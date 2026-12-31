"""A classic tracker in place of the estimator of ../memory_test/speeds.py: it finds round obstacles in the rays
and follows each with a Kalman filter for constant speed that also knows that the errors of the rays change
slowly.
"""

import torch, torch.nn as nn
from speeds import ANGLES, BACK, MEASURED, MEETS, RADIUS, RAYS, STEP

TRACKS = 12  # obstacles followed at the same time; there are 8
SETTINGS = {
    "gap": 0.4,  # metres between neighbouring rays on one obstacle
    "gate": 0.6,  # metres in which a track is found again
    "jerky": 1.0,  # how fast speeds may change, m/s in a second
    "short": 0.01,  # error of a ray, metres
    "far": 0.01,  # error of a ray, share of its length
    "beside": 0.2,  # metres to the side, for an obstacle that one ray meets
    "speed": 0.7,  # spread of the speeds of new obstacles, m/s
    "lost": 0.5,  # seconds until a track is given up
    "swing": 0.01,  # slow error of the distance, share of it
    "slow": 0.5,  # seconds in which the slow error changes
}


def inverse(m):
    """Of matrices of two by two."""
    (a, b), (c, d) = (row.unbind(-1) for row in m.unbind(-2))
    return torch.stack([torch.stack([d, -b], -1), torch.stack([-c, a], -1)], -2) / (a * d - b * c)[..., None, None]


class Tracker(nn.Module):
    """Has the interface of Speeds. The settings are tensors with one value, or one for each robot."""

    def __init__(self, settings=SETTINGS):
        super().__init__()
        self.register_buffer("angles", ANGLES)
        for name, value in settings.items():
            self.register_buffer(name, torch.as_tensor(value, dtype=torch.float).reshape(-1))

    def circles(self, rays, hit):
        """The obstacles that these rays meet: which one each ray meets, where the middle of each is, how sure that
        is, and which of the RAYS places are taken.
        """
        joined = hit[:, 1:] & hit[:, :-1] & ((rays[:, 1:] - rays[:, :-1]).abs() < self.gap[:, None])
        which = ((hit & ~nn.functional.pad(joined, (1, 0))).cumsum(1) - 1).clamp(min=0)
        mine = (which[:, None] == torch.arange(RAYS, device=rays.device)[:, None]) & hit[:, None]
        points = torch.stack([self.angles.cos(), self.angles.sin()], -1) * rays[..., None]
        count = mine.sum(-1, keepdim=True)
        middle = (mine.float() @ points) / count.clamp(min=1)
        guess = middle + RADIUS * nn.functional.normalize(middle, dim=-1)
        sure = mine / (self.short[:, None] + self.far[:, None] * rays)[:, None] ** 2
        loose = self.beside[:, None, None] ** -2
        place, one = guess, torch.eye(2, device=rays.device)
        for _ in range(5):  # Gauss-Newton: every point lies on the circle, and the middle is not far from the guess
            away = place[:, :, None] - points[:, None]
            far = away.norm(dim=-1).clamp(min=1e-6)
            toward = away / far[..., None]
            weight = sure[..., None] * toward
            known = toward.transpose(-1, -2) @ weight + loose[..., None] * one
            error = inverse(known)
            place = (
                place
                - (error @ ((weight * (far - RADIUS)[..., None]).sum(-2) + loose * (place - guess))[..., None])[..., 0]
            )
        return which, place - torch.tensor([BACK, 0.0], device=rays.device), error, count[..., 0] > 0

    def swings(self, place):
        """The spread of the slow error of these places: along the line of sight, and larger far away."""
        return self.swing[:, None, None, None] ** 2 * place[..., None] @ place[..., None, :]

    def one(self, x, tracks):
        """One step for all robots. `tracks`: place, speed and slow error of the place as the robot sees them, how
        unsure these are, and for how long the obstacle has not been met; inf where there is no track.
        """
        state, unsure, missed = tracks
        n = len(x)
        every = torch.arange(n, device=x.device)[:, None]
        turn = x[:, 5] * STEP
        c, s = turn.cos(), turn.sin()
        back = torch.stack([torch.stack([c, s], -1), torch.stack([-s, c], -1)], -2)
        zero, keep = torch.zeros_like(back), torch.exp(-STEP / self.slow)[:, None, None]
        moves = torch.cat(
            [
                torch.cat([back, STEP * back, zero], -1),
                torch.cat([zero, back, zero], -1),
                torch.cat([zero, zero, keep * back], -1),
            ],
            -2,
        )[:, None]
        shift = torch.cat([(back @ (x[:, :2] * STEP)[..., None])[..., 0], x.new_zeros(n, 4)], -1)
        state = (moves @ state[..., None])[..., 0] - shift[:, None]
        unsure = (
            moves @ unsure @ moves.transpose(-1, -2)
            + torch.diag_embed(torch.tensor([0.0, 0.0, 1.0, 1.0, 0.0, 0.0], device=x.device))
            * (self.jerky**2 * STEP)[:, None, None, None]
        )
        unsure[..., 4:, 4:] += (1 - keep[:, None] ** 2) * self.swings(state[..., :2])
        rays, hit = 2 ** x[:, MEASURED], x[:, MEASURED] < MEETS
        which, place, error, there = self.circles(rays, hit)
        apart = ((state[..., :2] + state[..., 4:])[:, :, None] - place[:, None]).norm(dim=-1)
        apart = torch.where(
            there[:, None] & missed.isfinite()[..., None] & (apart < self.gate[:, None, None]), apart, torch.inf
        )
        near, circle = apart.min(-1)
        found = near.isfinite() & (
            apart.argmin(1).gather(1, circle) == torch.arange(TRACKS, device=x.device)
        )  # track and circle are each other's nearest
        seen = unsure[..., :2, :] + unsure[..., 4:, :]
        gain = (inverse(seen[..., :2] + seen[..., 4:] + error[every, circle]) @ seen).transpose(-1, -2)
        state = (
            state
            + found[..., None] * (gain @ (place[every, circle] - state[..., :2] - state[..., 4:])[..., None])[..., 0]
        )
        unsure = unsure - found[..., None, None] * (gain @ seen)
        missed = torch.where(found, 0.0, missed + STEP)
        missed = torch.where(missed > self.lost[:, None], torch.inf, missed)
        owner = torch.full((n, RAYS + 1), TRACKS, device=x.device).scatter(
            1, torch.where(found, circle, RAYS), torch.arange(TRACKS, device=x.device).expand(n, -1)
        )[
            :, :RAYS
        ]  # the track of each circle
        new, free = there & (owner == TRACKS), missed.isinf()
        order, rank = (~new).int().argsort(dim=1, stable=True), free.cumsum(1) - 1
        taken = free & (rank < new.sum(1, keepdim=True))
        circle = order.gather(1, rank.clamp(0, RAYS - 1))
        fresh, swings = torch.zeros_like(unsure), self.swings(place[every, circle])
        fresh[..., :2, :2] = error[every, circle] + swings
        fresh[..., 4:, 4:] = swings
        fresh[..., :2, 4:] = fresh[..., 4:, :2] = -swings
        fresh[..., 2, 2] = fresh[..., 3, 3] = (self.speed**2)[:, None]
        state = torch.where(taken[..., None], nn.functional.pad(place[every, circle], (0, 4)), state)
        unsure = torch.where(taken[..., None, None], fresh, unsure)
        missed = torch.where(taken, 0.0, missed)
        speeds = torch.cat([state[..., 2:4], x.new_zeros(n, 1, 2)], 1)[every, owner.gather(1, which)] * hit[..., None]
        return speeds.flatten(1), (state, unsure, missed)

    def step(self, x, before=None, new=None):
        """As Speeds.step."""
        n = x.shape[1]
        empty = (
            x.new_zeros(n, TRACKS, 6, dtype=torch.float),
            torch.eye(6, device=x.device).expand(n, TRACKS, 6, 6),
            x.new_full((n, TRACKS), torch.inf, dtype=torch.float),
        )
        tracks = before or empty
        out = []
        if new is not None:
            tracks = [
                torch.where(new.reshape(-1, *[1] * (old.dim() - 1)), begin, old) for old, begin in zip(tracks, empty)
            ]
        for now in x.float():
            speeds, tracks = self.one(now, tracks)
            out.append(speeds)
        return torch.stack(out), tracks

    def forward(self, x):
        return self.step(x)[0]
