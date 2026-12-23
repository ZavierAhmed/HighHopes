import unittest

import torch

import experiment as e


class ParameterTests(unittest.TestCase):
    def test_connected_parameters(self):
        net = e.network()
        x = torch.ones(1, 12, 5, 4)
        total = sum(p.numel() for p in net.parameters())
        self.assertEqual(total, 3873)
        for model, expected in [("A", 801), ("B", 3873)]:
            masked = e.inputs(x, model)[0] == 0
            self.assertEqual(total - net[0].weight[:, masked].numel(), expected)
