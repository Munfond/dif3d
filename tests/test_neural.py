import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch is not installed")
class PointGraphContracts(unittest.TestCase):
    def test_forward_and_partial_offset_backward(self):
        import torch

        from ad3d.neural import PointDetector, detector_loss

        generator = torch.Generator().manual_seed(42)
        points = torch.randn(2, 36, 3, generator=generator)
        descriptors = torch.randn(2, 36, 15, generator=generator)
        graph = torch.cdist(points, points).argsort(dim=-1)[:, :, 1:17]
        logits, offset = PointDetector()(points, descriptors, graph)
        self.assertEqual(tuple(logits.shape), (2, 36))
        self.assertEqual(tuple(offset.shape), (2, 36, 3))

        mask = torch.zeros_like(logits, dtype=torch.bool)
        mask[1, 3:5] = True
        valid = torch.ones_like(mask)
        corr = valid.clone()
        corr[1, 4] = False
        expected = torch.zeros_like(offset)
        expected[1, 3, 2] = -0.03
        loss = detector_loss(logits, offset, mask, valid, expected, corr, offset_weight=2)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
