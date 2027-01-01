import math
import unittest

import torch

from hanlp.metrics.spearman_correlation import SpearmanCorrelation


class TestSpearmanCorrelation(unittest.TestCase):
    def test_unsupported_mask(self):
        metric = SpearmanCorrelation()
        with self.assertRaisesRegex(NotImplementedError, 'mask not supported in SpearmanCorrelation'):
            metric(torch.ones(2), torch.ones(2), mask=torch.tensor([True, False]))

    def test_ties_across_batches(self):
        metric = SpearmanCorrelation()
        metric(torch.tensor([1.0, 2.0]), torch.tensor([1.0, 1.0]))
        metric(torch.tensor([3.0]), torch.tensor([2.0]))
        self.assertAlmostEqual(metric.score, math.sqrt(3) / 2, places=6)

    def test_constant_input(self):
        metric = SpearmanCorrelation()
        metric(torch.tensor([1.0, 2.0, 3.0]), torch.ones(3))
        self.assertTrue(math.isnan(metric.score))

    def test_large_constant_inputs(self):
        metric = SpearmanCorrelation()
        metric(torch.ones(12345), torch.ones(12345))
        self.assertTrue(math.isnan(metric.score))

    def test_distinct_ranks_after_reset(self):
        metric = SpearmanCorrelation()
        metric(torch.ones(3), torch.ones(3))
        metric.reset()
        metric(torch.tensor([3.0, 2.0, 1.0]), torch.tensor([1.0, 2.0, 3.0]))
        self.assertAlmostEqual(metric.score, -1.0, places=6)
