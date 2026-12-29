"""Stand-in for the official test program, with the variable names the recorder reads. Goals are 6 m ahead of the
start at x = 100.
Robot 0 walks to the goal, robot 1 stops 2 m before it and is in recovery every other step, robot 2 collides
after 5 steps.
Like the official program it sets its own seed, 1 unless args.seed is given, while making the simulator, and
steps once while loading the policy.
"""

import types
import torch

LENGTH = (20, 20, 5)


class Env:
    num_envs = 3

    def __init__(self):
        self.position_targets = torch.tensor([[106.0, 0, 0.5]] * 3)
        self.root_states = torch.zeros(3, 13)
        self.root_states[:, 6] = 1
        self.root_states[:, 0] = 100
        self.root_states_obj = [torch.zeros(3, 13) for _ in range(2)]
        self.clock = torch.zeros(3, dtype=int)
        self.episode = torch.zeros(3, dtype=int)
        self.obstacles()

    def obstacles(self):  # new ones for every episode: x = 101 + the number of the episode
        for o in self.root_states_obj:
            o[:, 0] = 101 + self.episode

    def step(self, actions):
        self.clock += 1
        self.root_states[:, 0] = 100 + torch.minimum(self.clock * 0.3, torch.tensor([6.0, 4, 6]))
        dones = self.clock == torch.tensor(LENGTH)
        self.episode += dones
        self.clock[dones] = 0
        self.root_states[dones, 0] = 100
        self.obstacles()
        return None, None, None, dones, {}

    def reset(self):
        self.step(torch.zeros(3, 12))
        self.__init__()


def make_env(name, args):
    torch.manual_seed(1 if args.seed is None else args.seed)
    return Env(), None


task_registry = types.SimpleNamespace(make_env=make_env)
get_args = lambda: types.SimpleNamespace(seed=None)


def play(args):
    env, _ = task_registry.make_env(name="go1_pos_rough", args=args)
    env.reset()
    print("random numbers of this test:", torch.rand(2).tolist(), flush=True)
    total_n_collision, total_n_reach, total_n_timeout = 0, 0, 0
    for i in range(200):
        current_recovery_status = torch.tensor([False, bool(env.clock[1] % 2), False])
        v_pred = torch.full((3, 1), -0.5, requires_grad=True)
        obs, _, rews, dones, infos = env.step(torch.zeros(3, 12))
        where_reach, where_timeout, where_collision = (
            torch.where(dones & (torch.arange(3) == robot))[0] for robot in range(3)
        )
        total_n_collision += len(where_collision)
        total_n_reach += len(where_reach)
        total_n_timeout += len(where_timeout)
