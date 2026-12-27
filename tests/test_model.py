"""Fast checks for architecture, training, and command-line behavior."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torchvision.datasets import FakeData

from fashion_mnist.fashion_model import Net, ResNetBlock
from fashion_mnist import fashion_training as training


class ModelTests(unittest.TestCase):
    def test_architecture_and_backward(self):
        model = Net()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 53522)
        output = model(torch.randn(2, 1, 28, 28))
        self.assertEqual(output.shape, (2, 10))
        output.sum().backward()
        self.assertTrue(all(p.grad is not None for p in model.parameters()))

    def test_model_options(self):
        self.assertEqual(Net(num_classes=3)(torch.randn(2, 1, 28, 28)).shape, (2, 3))
        self.assertEqual(
            ResNetBlock(24, 32, stride=2)(torch.randn(2, 24, 28, 28)).shape,
            (2, 32, 14, 14),
        )

    def test_small_training_run(self):
        dataset = FakeData(size=30, image_size=(1, 28, 28), num_classes=10)
        weights, train_losses, val_losses, accuracies = training.train_fashion_model(
            dataset, n_epochs=1, seed=0, return_state_dict_only=False,
        )
        model = Net()
        model.load_state_dict(weights)
        self.assertEqual(len(train_losses), 1)
        self.assertEqual(len(val_losses), 1)
        self.assertTrue(0 <= accuracies[0] <= 1)
        self.assertTrue(all(torch.isfinite(value).all() for value in weights.values()))

    def test_full_data_cli_honors_epochs_and_output(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "weights.pth"
            argv = ["train", "--full-data", "--epochs", "7", "--output", str(output)]
            with patch.object(sys, "argv", argv), \
                 patch.object(training, "load_training_data", return_value=list(range(30))), \
                 patch.object(training, "train_fashion_model", return_value=Net().state_dict()) as train:
                training.main()
            self.assertEqual(train.call_args.kwargs["n_epochs"], 7)
            self.assertEqual(list(train.call_args.kwargs["split_indices"][0]), list(range(30)))
            self.assertEqual(train.call_args.kwargs["split_indices"][1], [])
            Net().load_state_dict(torch.load(output, weights_only=True))


if __name__ == "__main__":
    unittest.main()
