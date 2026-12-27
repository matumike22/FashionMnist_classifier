"""Evaluate a compatible checkpoint on the Fashion-MNIST test split."""

import argparse
from pathlib import Path

import torch
from torchvision.datasets import FashionMNIST

from fashion_mnist.engine import evaluate
from fashion_mnist.fashion_model import Net
from fashion_mnist.fashion_training import get_transforms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--download", action="store_true", help="Download the dataset if absent.")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint not found: {args.checkpoint}")

    device = torch.device("cpu")
    model = Net()
    model.load_state_dict(torch.load(args.checkpoint, weights_only=True, map_location=device))
    dataset = FashionMNIST(
        root=str(args.data_dir), train=False, download=args.download,
        transform=get_transforms("eval"),
    )
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    loss, accuracy = evaluate(model, loader, torch.nn.CrossEntropyLoss(), device)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Test images: {len(dataset):,}")
    print(f"Test loss: {loss:.4f}")
    print(f"Test accuracy: {accuracy:.2%}")


if __name__ == "__main__":
    main()
