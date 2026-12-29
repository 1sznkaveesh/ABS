"""Behaviour of drive.py's networks without a simulator."""

import types, unittest
from drive import Chosen
import torch


class First(torch.nn.Module):
    def forward(self, x):
        return x[:, :1]


class ChosenTest(unittest.TestCase):
    def test_a_network_warns_at_its_own_threshold(self):
        """The official program warns above -0.05."""
        values = torch.tensor([[-0.40], [-0.31], [-0.29], [0.0]])
        inputs = types.SimpleNamespace(now=torch.zeros(4, 78))
        chosen = lambda limit: Chosen(First(), "now", inputs, limit)
        self.assertEqual((chosen(-0.30)(values.expand(4, 19)) > -0.05)[:, 0].tolist(), [False, False, True, True])
        self.assertTrue(torch.equal(chosen(-0.05)(values.expand(4, 19)), values))


if __name__ == "__main__":
    unittest.main()
