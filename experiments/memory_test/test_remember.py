"""Behaviour of remember.py without a simulator."""

import types, unittest
from remember import Remembers  # brings Isaac Gym, which must come before torch
import torch
from students import WITH_CLEAR_RAYS, Memory, Present, answers, whole


class RemembersTest(unittest.TestCase):
    def drive(self, net, ask=None, kind=Remembers):
        """Three robots drive for 30 steps and begin anew after steps 7, 15 and 23. Returns what the network says
        while they drive and what it said of the same steps when it was judged. The true rays (`nearest`) are
        not for the network.
        """
        torch.manual_seed(1)
        numbers = torch.rand(30, 3, 30)
        numbers[..., 19:] += 1
        done = torch.zeros(30, 3, dtype=torch.bool)
        done[[7, 15, 23], [0, 1, 0]] = True
        done[[2, 28]] = True
        sensor = types.SimpleNamespace(recent=[torch.ones(3, 11)])
        env = types.SimpleNamespace(
            episode_length_buf=torch.ones(3), compute_observations=types.SimpleNamespace(rays=sensor)
        )
        inputs = types.SimpleNamespace(env=env, now=torch.zeros(3, 1), nearest=torch.full((3, 11), torch.nan))
        chosen, said = kind(net(numbers), "memory, chance", inputs, -0.05), []
        chosen(torch.zeros(3, 19))  # the official program asks once before it has looked
        for t in range(30):
            env.episode_length_buf = torch.where(done[t - 1], 0, 5) if t else torch.full((3,), 5)
            sensor.recent = [2 ** numbers[t, :, 19:], None]
            chosen(torch.zeros(1, 19))
            said.append(chosen(numbers[t, :, :19])[:, 0].detach())
            if ask:
                ask(chosen, numbers[t, :, :19], said[-1])
        judged = answers(chosen.network, numbers, whole(done))
        known = ~judged.isnan()
        self.assertGreater(known.sum(), 60)
        return torch.stack(said)[known], judged[known]

    def test_it_says_the_same_as_when_it_was_judged(self):
        for net in (Memory, Present, lambda numbers: Memory(numbers, WITH_CLEAR_RAYS)):
            said, judged = self.drive(net)
            self.assertLess((said - judged).abs().max(), 1e-5)

    def test_the_search_remembers_the_steps_before_and_leaves_the_memory_as_it_was(self):
        def play(chosen, x, said):  # named as in the official program
            where_recovery = torch.tensor([0, 2])
            tried = x[where_recovery].clone().requires_grad_()
            value = chosen(tried)[:, 0]
            value.sum().backward()
            self.assertTrue((tried.grad != 0).any(1).all())
            self.assertLess(
                (value - said[where_recovery]).abs().max(), 1e-5
            )  # the present speed tried again gives the present answer

        said, judged = self.drive(Memory, play)
        self.assertLess((said - judged).abs().max(), 1e-5)


if __name__ == "__main__":
    unittest.main()
