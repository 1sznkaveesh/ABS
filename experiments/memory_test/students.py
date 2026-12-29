"""Safety networks with and without memory that learn whether a crash is near. Usage: students.py, with IN the
recording to learn from, JUDGE the one to judge and OUT the file to write. Needs no simulator.
"""

import copy, os
import numpy as np, torch, torch.nn as nn
from judged import runs

CHECKED, SOON = 100, 50  # robots that are not learned from, steps (1 s)
WITH_OFFICIAL_RAYS, WITH_CLEAR_RAYS = [*range(19)], [*range(8), *range(19, 30)]  # columns


def whole(done):
    return torch.tensor(
        np.array(list(runs(done.cpu().numpy()))), device=done.device
    )  # first and last step and robot of every whole run


def soon(hit, done, steps=SOON):
    """1 where the run ends in a hit within this many steps, -1 elsewhere. The mean that a network learns from it
    is the chance of a hit.
    """
    left, out = torch.full(hit.shape[1:], torch.inf, device=hit.device), torch.empty(hit.shape, device=hit.device)
    for t in reversed(range(len(hit))):
        left = torch.where(hit[t] & done[t], 0.0, torch.where(done[t], torch.inf, left + 1))
        out[t] = torch.where(left < steps, 1.0, -1.0)
    return out


def cut(numbers, which):
    """These runs side by side, all from their first step (step, run, ...), and which of the steps belong to them."""
    begin, end, robot = which.T
    step = torch.arange((end - begin).max() + 1, device=which.device)[:, None]
    return numbers[torch.minimum(begin + step, end), robot], begin + step <= end


class Seen(nn.Module):
    """These columns, each brought to the same scale."""

    def __init__(self, numbers, columns):
        super().__init__()
        some = numbers[:, ::10][..., columns].float()
        self.columns = columns
        self.register_buffer("middle", some.mean((0, 1)))
        self.register_buffer("spread", some.std((0, 1)) + 1e-6)

    def forward(self, x):
        return (x[..., self.columns].float() - self.middle) / self.spread


class Present(nn.Module):
    """Judges every step alone."""

    def __init__(self, numbers, columns=WITH_OFFICIAL_RAYS):
        super().__init__()
        self.net = nn.Sequential(
            Seen(numbers, columns),
            nn.Linear(len(columns), 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
            nn.Tanh(),
        )

    def forward(self, x):
        return self.net(x)[..., 0]


class Memory(nn.Module):
    """Judges every step after all the steps of the run before it."""

    def __init__(self, numbers, columns=WITH_OFFICIAL_RAYS):
        super().__init__()
        self.seen, self.memory = Seen(numbers, columns), nn.GRU(len(columns), 128)
        self.net = nn.Sequential(nn.Linear(128, 256), nn.ReLU(), nn.Linear(256, 1), nn.Tanh())

    def forward(self, x):
        return self.net(self.memory(self.seen(x))[0])[..., 0]


def squared(error):
    return error**2


def learn(net, loss, numbers, aim, which, rounds=30, batch=500):
    """Keeps the state with the smallest error on the last robots, from which it does not learn. Returns that error
    after each round.
    """
    kept = which[:, 2] < numbers.shape[1] - CHECKED
    checked, which = which[~kept], which[kept]
    solver = torch.optim.Adam(net.parameters(), lr=0.001)
    best, errors = None, []

    def error(some):
        x, valid = cut(numbers, some)
        return loss(cut(aim, some)[0] - net(x))[valid].mean()

    for _ in range(rounds):
        for some in which[torch.randperm(len(which), device=which.device)].split(batch):
            solver.zero_grad()
            error(some).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            solver.step()
        with torch.no_grad():
            errors.append(
                torch.stack([error(some) * len(some) for some in checked.split(batch)]).sum().item() / len(checked)
            )
        if errors[-1] == min(errors):
            best = copy.deepcopy(net.state_dict())
    net.load_state_dict(best)
    return errors


def report(name, errors):
    best = min(errors)
    print(
        f"{name}: error on the robots not learned from, first {errors[0]:.4f}, "
        f"smallest {best:.4f} after round {errors.index(best) + 1}, last {errors[-1]:.4f}",
        flush=True,
    )


@torch.no_grad()
def answers(net, numbers, which, batch=500):
    """The network's value in every step of these runs, nan elsewhere."""
    out = torch.full(numbers.shape[:2], torch.nan, device=numbers.device)
    for some in which.split(batch):
        x, valid = cut(numbers, some)
        begin, _, robot = some.T
        step, run = valid.nonzero().T
        out[begin[run] + step, robot[run]] = net(x)[valid]
    return out


def main():
    torch.manual_seed(1)
    load = lambda name: [
        torch.from_numpy(np.load(f"{os.environ[name]}_{part}.npy")).cuda() for part in ("numbers", "flags")
    ]
    numbers, flags = load("IN")
    done = flags[..., 0].bool()
    which = whole(done)
    chance = soon(flags[..., 1].bool(), done)
    test, test_flags = load("JUDGE")
    test_runs = whole(test_flags[..., 0].bool())
    networks, values = {}, {}

    def student(name, net):
        report(name, learn(net.cuda(), squared, numbers, chance, which))
        networks[name] = net
        values[name] = answers(net, test, test_runs).half().cpu().numpy()

    student("present, chance", Present(numbers))
    student("memory, chance", Memory(numbers))
    student("memory, chance, clear rays", Memory(numbers, WITH_CLEAR_RAYS))
    torch.save(networks, os.environ["OUT"] + ".pt")
    np.savez_compressed(os.environ["OUT"] + ".npz", names=list(values), values=np.stack(list(values.values()), -1))
    print(f"{len(which)} runs learned from or checked, {len(test_runs)} judged")


if __name__ == "__main__":
    import students

    students.main()  # so that the saved networks belong to this module and others can load them
