"""Train the safety networks of networks.py next to the official one, on the same steps of the official training
program, which is not changed; or let the trained ones judge new runs in which nothing is learned.
A quarter of the obstacles walk. Usage: learn.py train|judge and the options of the official program. EVAL_SEED
is the seed, OUT the beginning of the names of the files, STEPS the length.
"""

import builtins, os, runpy, sys
import isaacgym  # noqa: F401  must come before torch
import numpy as np, torch
from torch.utils.tensorboard import SummaryWriter
from legged_gym.envs.base import legged_robot_pos
import errors
from networks import Inputs, Learners, PAST, TRUTH, values
from with_errors import Test

SPEED, SHARE = 1.34, 0.25  # as in the set "moving" of ../error_test
BEST = os.environ["OUT"] + "_official_best.pt"
errors.FIELD = torch.tensor([[-3.0, -2.5], [8.0, 2.5]])  # where the official training puts the obstacles


class World:
    """Takes the place of env.compute_observations and lets the obstacles walk before the robots look."""

    move = Test.move

    def __init__(self, env, seed):
        self.env, self.obstacles, self.begun = env, len(env.root_states_obj), False
        self.movers = errors.Movers(
            env.num_envs, self.obstacles, SPEED, SHARE, torch.Generator(env.device).manual_seed(10 * seed + 1)
        )
        self.places = torch.zeros(env.num_envs, self.obstacles, 2, device=env.device)
        self.inputs = Inputs(env, legged_robot_pos, lambda: self.movers.velocity)

    def __call__(self):
        self.move(
            self.env.episode_length_buf == 0
            if self.begun
            else torch.ones(self.env.num_envs, dtype=torch.bool, device=self.env.device)
        )
        self.begun = True
        self.inputs()


class Step:
    """Takes the place of env.step and reads the variables of the official program before each step of the
    simulation.
    """

    def __init__(self, env, inputs):
        self.env, self.inputs, self.step, self.out, self.last = (
            env,
            inputs,
            env.step,
            os.environ["OUT"],
            int(os.environ["STEPS"]) - 1,
        )
        self.begin()

    def __call__(self, actions):
        caller = sys._getframe(1)
        if caller.f_code.co_name == "play":
            self.look(caller.f_locals)  # loading the policy also takes a step
        return self.step(actions)

    def end(self, text):
        print(text)
        sys.stdout.flush()
        os._exit(0)  # Isaac Gym can crash while closing


class Train(Step):
    """Repeats for our networks what the official program has just done for its own, with its record of the last
    1,001 steps.
    """

    def begin(self):
        self.learners, self.graphs = None, SummaryWriter(self.out + "_graphs")

    def look(self, play):
        i, record = play["i"], play["queue_len"]
        if i == 0:
            self.learners = Learners(play["ra_vf"])
            self.more = torch.zeros(record, self.env.num_envs, PAST + TRUTH, device=self.env.device)
            return
        self.more[(i - 1) % record] = self.inputs.now  # belongs to the last row of the official record
        if i - 1 > record and (i - 1) % 20 == 0:
            order = (i + torch.arange(record, device=self.env.device)) % record
            losses = self.learners.learn(
                torch.cat([play["s_queue"], self.more[order]], -1),
                play["g_hs_queue"],
                play["l_queue"],
                play["done_queue"],
            )
            if (i - 1) % 1000 == 0:
                self.graphs.add_scalars("loss", losses, i - 1)
        if i < self.last:
            return
        ours = self.learners.networks
        off = max(
            (a - b).abs().max().item() for a, b in zip(ours["now step SGD"].parameters(), play["ra_vf"].parameters())
        )
        finite = all(p.isfinite().all() for net in ours.values() for p in net.parameters())
        if os.path.exists(BEST):
            ours["now official best"] = torch.load(
                BEST
            )  # the state that the official program found best, if any met its conditions
        self.graphs.close()
        torch.save(ours, self.out + ".pt")
        self.end(
            f"largest difference between the official network and our copy of it: {off}; "
            f"all networks finite: {finite}; the official program saved a best network: {os.path.exists(BEST)}"
        )


class Judge(Step):
    """Writes down for every step and robot what each network says, what the nearest obstacle is and whether the
    robot then crashes. ORIGINAL is the network trained where nothing moves.
    """

    def begin(self):
        self.networks = {**torch.load(self.out + ".pt"), "now original": torch.load(os.environ["ORIGINAL"])}
        self.rows, self.after = [], []

    def look(self, play):
        if play["i"] == 0:
            return  # nothing seen yet
        if self.rows:
            self.after.append(torch.stack([play["collision"], play["dones"]], -1).cpu())
        if play["i"] == self.last:
            np.savez_compressed(
                self.out + "_judged.npz",
                networks=list(self.networks),
                values=torch.stack([v for v, _ in self.rows]).numpy(),
                nearest_walks_seen=torch.stack([w for _, w in self.rows]).numpy(),
                crash_done=torch.stack(self.after).numpy(),
            )
            self.end("judged")
        env, see = self.env, self.inputs
        nearest = (
            (torch.stack([o[:, :2] for o in env.root_states_obj], 1) - env.root_states[:, None, :2])
            .norm(dim=-1)
            .argmin(1, keepdim=True)
        )
        walks = see.velocity().norm(dim=-1).gather(1, nearest)[:, 0] > 0
        seen = ((see.which == nearest) & see.hit).any(1)
        self.rows.append(
            (
                values(self.networks, torch.cat([play["ra_obs"], see.now], 1)).half().cpu(),
                torch.stack([walks, seen], -1).cpu(),
            )
        )


def main(does):
    """Run the official training program with `does`, a kind of Step."""
    sys.path.insert(0, os.path.join(os.environ["ABS_GYM"], "scripts"))
    import testbed

    make, save = testbed.task_registry.make_env, torch.save

    def made(*a, **k):
        env, config = make(*a, **k)
        env.compute_observations = world = World(env, int(os.environ["EVAL_SEED"]))
        env.step = does(env, world.inputs)
        return env, config

    testbed.task_registry.make_env = made
    torch.save = lambda what, path, *a, **k: save(
        what, BEST if "/RA/" in str(path) else path, *a, **k
    )  # the network trained without walking obstacles stays where it is
    builtins.input = lambda question: "n"  # load existing value? y/n
    runpy.run_path(os.path.join(os.environ["SCRIPTS"], "testbed_seeded.py"), run_name="__main__")


if __name__ == "__main__":
    main({"train": Train, "judge": Judge}[sys.argv.pop(1)])
