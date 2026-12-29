"""The recordings of ../memory_test with the ray errors of the noisy world."""

import torch
from errors import Slowly
from speeds import FAR, MEASURED, STEP

NOISE, SLOW, DELAY, NEAR, BEHIND = (
    0.18,
    0.5,
    3,
    0.1,
    0.35,
)  # log2, seconds, steps; metres: shortest ray, and how far behind the goal the official program shortens rays
OFFICIAL_RAYS, GOAL = slice(8, 19), slice(6, 8)  # columns


def worn(rays, random):
    """These rays (step, robot, ray) in metres, one step after the other, with the errors that class Rays of
    ../error_test makes while a robot drives.
    """
    factor = Slowly(SLOW, STEP, random)
    wrong = torch.stack([(now * 2 ** (NOISE * factor(*now.shape))).clamp(NEAR, FAR) for now in rays])
    return torch.cat([wrong[:1].expand(DELAY, -1, -1), wrong[:-DELAY]])


def shortened(rays, goal, random):
    """What the official program makes of them: rays that reach beyond the goal end anywhere behind it."""
    end = goal.norm(dim=-1, keepdim=True) + BEHIND
    return rays + (rays > end) * torch.rand(rays.shape, generator=random, device=rays.device) * (end - rays)


def wear(steps, seed):
    """Put the errors into recorded steps as speeds.load returns them. The true speeds stay."""
    random = torch.Generator(steps.device).manual_seed(seed)
    rays = worn(2 ** steps[..., MEASURED].float(), random)
    steps[..., MEASURED] = rays.log2().to(steps.dtype)
    for part, seen in zip(steps.split(1000), rays.split(1000)):
        part[..., OFFICIAL_RAYS] = shortened(seen, part[..., GOAL].float(), random).log2().to(steps.dtype)
