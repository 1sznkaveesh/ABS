"""Safety networks that estimate from the past how fast the obstacles move. Usage: speeds.py, with IN the recording
to learn from, JUDGE the one to judge, TRUTH the networks of ../safety_test and OUT the file to write. Needs no
simulator.
"""

import copy, math, os
import numpy as np, torch, torch.nn as nn
from networks import FAR, OFFICIAL, RAYS, whole_runs
from students import WITH_CLEAR_RAYS, Seen, answers, learn, report, squared, whole

RADIUS, BACK = (
    0.4,
    0.05,
)  # of the obstacles; the rays start this far behind the middle of the robot (both from the official program)
ANGLES = torch.linspace(-math.pi / 4, math.pi / 4, RAYS)
MEASURED, STEP, FAST = (
    WITH_CLEAR_RAYS[-RAYS:],
    0.02,
    4.0,
)  # columns of the rays as measured, seconds, and m/s; a ray that changes faster meets something else
MEETS = math.log2(FAR) - 0.002  # a ray up to here meets an obstacle; the recordings are rounded


def met(numbers):
    """For each ray of these recorded steps how fast the first obstacle that it meets moves ahead and to the left,
    seen from the robot; 0 where it meets none.
    """
    ahead, left, *speed = numbers[..., 30:62].float().unflatten(-1, (8, 4)).unbind(-1)
    ahead, left = ahead[..., None] + BACK, left[..., None]
    c, s = ANGLES.to(numbers.device).cos(), ANGLES.to(numbers.device).sin()
    along, across = c * ahead + s * left, s * ahead - c * left
    meets = (along > 0) & (across.abs() < RADIUS)
    distance, first = torch.where(meets, along - (RADIUS**2 - across**2).clamp(min=0).sqrt(), torch.inf).min(-2)
    return (torch.stack([v.gather(-1, first) for v in speed], -1) * (distance < FAR)[..., None]).flatten(-2)


class Speeds(nn.Module):
    """Estimates what `met` tells, from the robot's own speed, the goal, the rays as measured and how fast they
    change, in this step and the steps of the run before it.
    """

    def __init__(self, numbers):
        super().__init__()
        self.seen, self.memory = Seen(numbers, WITH_CLEAR_RAYS), nn.GRU(len(WITH_CLEAR_RAYS) + RAYS, 256)
        self.net = nn.Sequential(nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 2 * RAYS))

    def recall(self, x, before=None, new=None):
        """What it remembers after each of these steps, and what the next steps need as `before`. `new` says for
        which robots a run begins with the first of these steps.
        """
        rays = 2 ** x[..., MEASURED].float()
        memory, last = before or (None, rays[:1])
        if new is not None and before:
            memory, last = memory * ~new[:, None], torch.where(new[:, None], rays[:1], last)
        change = (rays - torch.cat([last, rays[:-1]])) / STEP
        out, after = self.memory(torch.cat([self.seen(x), 2 * (change / FAST).clamp(-1, 1)], -1), memory)
        return out, (after, rays[-1:])

    def told(self, out, x):
        return self.net(out) * (x[..., MEASURED] < MEETS).repeat_interleave(2, -1)

    def step(self, x, before=None, new=None):
        out, after = self.recall(x, before, new)
        return self.told(out, x), after

    def forward(self, x):
        return self.step(x)[0]


class Estimated(nn.Module):
    """A safety network that was told the true speeds and now gets the estimated ones."""

    def __init__(self, speeds, safety):
        super().__init__()
        self.speeds, self.safety = speeds, safety

    def forward(self, x):
        return self.safety(torch.cat([x[..., :OFFICIAL].float(), self.speeds(x)], -1))[..., 0]


def load(recording):
    """Its steps: the 19 official inputs, the 11 rays as measured, the true speeds that they meet.
    Then the flags, and how near the goal is and whether the step crashes.
    """
    numbers, flags = [np.load(f"{recording}_{part}.npy", mmap_mode="r") for part in ("numbers", "flags")]
    steps = torch.empty(*numbers.shape[:2], 30 + 2 * RAYS, dtype=torch.half, device="cuda")
    for a in range(0, len(steps), 500):
        some = torch.from_numpy(numbers[a : a + 500].copy()).cuda()
        steps[a : a + 500] = torch.cat([some[..., :30], met(some)], -1)
    return (
        steps,
        torch.from_numpy(flags[:].copy()).cuda(),
        *torch.from_numpy(numbers[..., -2:].copy()).cuda().float().unbind(-1),
    )


def main():
    torch.manual_seed(1)
    steps, flags, goal, crash = load(os.environ["IN"])
    done = flags[..., 0].bool()
    which = whole(done)
    happened, _ = whole_runs(crash, goal, done)
    truth = torch.load(os.environ["TRUTH"])["truth whole Adam"]

    speeds = Speeds(steps).cuda()
    report("speeds", learn(speeds, squared, steps, steps[..., 30:], which, batch=80))
    speeds.requires_grad_(False)
    networks = {
        "estimated speeds": Estimated(speeds, truth),
        "estimated speeds, adapted": Estimated(speeds, copy.deepcopy(truth)),
    }
    report("adapted", learn(networks["estimated speeds, adapted"], squared, steps, happened, which))
    steps, flags, *_ = load(os.environ["JUDGE"])
    runs = whole(flags[..., 0].bool())
    torch.save(networks, os.environ["OUT"] + ".pt")
    np.savez_compressed(
        os.environ["OUT"] + ".npz",
        names=list(networks),
        values=torch.stack([answers(net, steps, runs) for net in networks.values()], -1).half().cpu().numpy(),
    )
    print(f"{len(which)} runs learned from or checked, {len(runs)} judged")


if __name__ == "__main__":
    import speeds

    speeds.main()  # so that the saved networks belong to this module and others can load them
