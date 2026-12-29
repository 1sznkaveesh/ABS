"""Safety networks that learn from the same steps and differ only in what they see and how they learn."""

import copy, itertools
import torch, torch.nn as nn
from errors import turned

OFFICIAL, RAYS, FAR = 19, 11, 6.0  # inputs of the official network, rays, and metres up to which a ray sees
LAGS = (5, 10, 15, 20)  # how old the past rays are, in steps of 0.02 s
PAST = len(LAGS) * (RAYS + 3)
TRUTH = 2 * RAYS
SEES = {
    "now": [*range(OFFICIAL)],
    "past": [*range(OFFICIAL + PAST)],
    "truth": [*range(OFFICIAL), *range(OFFICIAL + PAST, OFFICIAL + PAST + TRUTH)],
}  # which columns of the state
RULES, SOLVERS = ("step", "whole"), {
    "SGD": lambda p: torch.optim.SGD(p, lr=0.002, momentum=0.0),
    "Adam": lambda p: torch.optim.Adam(p, lr=0.001),
}  # SGD as in the official program
BATCH, GAMMA = 200, 0.999999  # steps and discount, as in the official program


def aim(crash, goal, later):
    """The official target: unsafe if it crashes in this step, else as good as the goal is near now or later.
    `later` is the value of the next step.
    """
    return GAMMA * torch.maximum(crash, torch.minimum(goal, later)) + (1 - GAMMA) * torch.maximum(goal, crash)


def whole_runs(crash, goal, done):
    """The same target, but with what really happened until the end of the run in place of the network's value of
    the next step. Also returns for which steps that end is in the record.
    """
    value, known = torch.empty_like(goal), torch.empty_like(done)
    later, ended = torch.ones_like(goal[0]), torch.zeros_like(done[0])
    for t in reversed(range(len(goal))):
        ended = known[t] = ended | done[t]
        later = value[t] = aim(crash[t], goal[t], torch.where(done[t], 1.0, later))
    return value, known


class Inputs:
    """Takes the place of env.compute_observations and keeps in `now` what the official program does not tell the
    safety network: PAST and TRUTH columns.
    `program` is the module in which the environment looks up the function that measures the rays to one
    obstacle, `velocity` returns the speed of the obstacles in the world.
    """

    def __init__(self, env, program, velocity):
        self.env, self.observe, self.velocity, self.found = env, env.compute_observations, velocity, []
        self.frames = torch.zeros(max(LAGS) + 1, len(env.obs_buf), RAYS + 3, device=env.obs_buf.device)
        self.measure, program.circle_ray_query = program.circle_ray_query, self.measured

    def measured(self, *a, **k):
        self.found.append(self.measure(*a, **k))
        return self.found[-1]

    def __call__(self):
        self.found.clear()
        self.observe()
        env = self.env
        x, y, z, w = env.base_quat.T
        heading = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        frame = torch.cat([env.obs_buf[:, -RAYS:], env.root_states[:, :2], heading[:, None]], 1)
        self.frames = self.frames.roll(1, 0)
        self.frames[0] = frame
        new = env.episode_length_buf <= 1
        self.frames[:, new] = frame[
            new
        ]  # in the first step of a run the official rays still look in the direction of the last run
        old = self.frames[list(LAGS)]
        moved = turned(old[..., -3:-1] - frame[:, -3:-1], -heading)
        turn = old[..., -1] - heading
        turn = torch.atan2(torch.sin(turn), torch.cos(turn))
        past = torch.cat([old[..., :RAYS], moved, turn[..., None]], -1).transpose(0, 1).flatten(1)
        self.nearest, self.which = torch.stack(self.found, 1).min(1)
        self.hit = (
            self.nearest < FAR
        )  # by robot and ray, before the official program shortens rays that reach beyond the goal
        speed = self.velocity().gather(1, self.which[..., None].expand(-1, -1, 2)) * self.hit[..., None]
        self.now = torch.cat([past, turned(speed, -heading[:, None]).flatten(1)], 1)


@torch.no_grad()
def values(networks, state):
    """What every network says of these states. The first word of a name tells what the network sees."""
    return torch.cat([net(state[..., SEES[name.split()[0]]]) for name, net in networks.items()], -1)


class Learners:
    """One network for each combination of what it sees, the rule and the solver. All begin as the same function as
    the given official network: the weights of additional inputs are zero.
    """

    def __init__(self, official):
        self.networks, self.solvers = {}, {}
        for sees, rule, solver in itertools.product(SEES, RULES, SOLVERS):
            net = copy.deepcopy(official)
            first = nn.Linear(len(SEES[sees]), net[0].out_features).to(net[0].weight.device)
            with torch.no_grad():
                first.weight.zero_()
                first.weight[:, :OFFICIAL] = net[0].weight
                first.bias.copy_(net[0].bias)
            net[0] = first
            name = f"{sees} {rule} {solver}"
            self.networks[name] = net
            self.solvers[name] = SOLVERS[solver](net.parameters())

    def learn(self, state, crash, goal, done):
        """One round over the record, as in the official program. Row t + 1 of `crash` and `done` says what the
        step after row t of `state` and `goal` led to. Returns the mean loss of each network.
        """
        crash, goal, done = crash[1:], goal[:-1], done[1:]
        whole, known = whole_runs(crash, goal, done)
        losses = {name: [] for name in self.networks}
        for a in range(0, len(goal), BATCH):
            rows = slice(a, a + BATCH)
            for name, net in self.networks.items():
                sees, rule, _ = name.split()
                x = state[a : a + BATCH + 1][..., SEES[sees]]
                value = net(x[:-1]).squeeze(-1)
                if rule == "step":
                    with torch.no_grad():
                        later = torch.where(done[rows], 1.0, net(x[1:]).squeeze(-1))
                    error = value - aim(crash[rows], goal[rows], later)
                else:
                    error = (value - whole[rows])[known[rows]]
                loss = 100 * torch.mean(torch.square(error))
                self.solvers[name].zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                self.solvers[name].step()
                losses[name].append(loss.item())
        return {name: sum(v) / len(v) for name, v in losses.items()}
