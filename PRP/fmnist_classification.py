"""Run: python -m PRP.fmnist_classification --epochs 20"""
import argparse
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from .prp import ParametrizedRandomProjection


class PRPClassifier(nn.Module):
    def __init__(self, width: int = 512, bias: bool = True, persistent: bool = True,
                 projection_seed: int | None = None, dtype: torch.dtype | None = None) -> None:
        super().__init__()
        seeds = (None, None) if projection_seed is None else (projection_seed, projection_seed + 1)
        self.network = nn.Sequential(
            nn.Flatten(),
            ParametrizedRandomProjection(784, width, bias=bias, persistent=persistent, seed=seeds[0], dtype=dtype),
            nn.ReLU(),
            ParametrizedRandomProjection(width, 10, bias=bias, persistent=persistent, seed=seeds[1], dtype=dtype),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


def seed_everything(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval(); correct = total = 0
    dtype = next(model.parameters()).dtype
    with torch.no_grad():
        for images, labels in loader:
            correct += (model(images.to(device=device, dtype=dtype)).argmax(1) == labels.to(device)).sum().item(); total += labels.numel()
    return correct / total


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data"); parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256); parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-2); parser.add_argument("--seed", type=int, default=0); parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--bias", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--persistent", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--projection-seed", type=int, default=None, help="Base seed; successive PRP layers use successive seeds")
    parser.add_argument("--dtype", choices=("float64", "float32", "float16", "bfloat16"), default="float32")
    args = parser.parse_args(); seed_everything(args.seed)
    dtype = {"float64": torch.float64, "float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[args.dtype]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((.5,), (.5,))])
    train = datasets.FashionMNIST(args.data_dir, train=True, download=True, transform=transform)
    test = datasets.FashionMNIST(args.data_dir, train=False, download=True, transform=transform)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train, args.batch_size, shuffle=True, num_workers=args.workers, generator=generator)
    test_loader = DataLoader(test, args.batch_size, num_workers=args.workers)
    model = PRPClassifier(args.width, args.bias, args.persistent, args.projection_seed, dtype).to(device); optimizer = torch.optim.Adam(model.parameters(), lr=args.lr); loss_fn = nn.CrossEntropyLoss()
    print(f"device={device} dtype={args.dtype} bias={args.bias} persistent={args.persistent} trainable_parameters={sum(p.numel() for p in model.parameters()):,}")
    for epoch in range(1, args.epochs + 1):
        model.train(); total_loss = 0.0
        for images, labels in train_loader:
            optimizer.zero_grad(); loss = loss_fn(model(images.to(device=device, dtype=dtype)), labels.to(device)); loss.backward(); optimizer.step(); total_loss += loss.item() * labels.size(0)
        print(f"epoch={epoch:02d} loss={total_loss / len(train):.4f} test_accuracy={evaluate(model, test_loader, device):.4%}")


if __name__ == "__main__": main()
