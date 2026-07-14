"""Run: python -m PRP.mnist_autoencoder --epochs 20"""
import argparse
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from .prp import ParametrizedRandomProjection


class PRPAutoencoder(nn.Module):
    def __init__(self, width: int = 512, bias: bool = True, persistent: bool = True,
                 projection_seed: int | None = None, dtype: torch.dtype | None = None) -> None:
        super().__init__()
        self.encoder = ParametrizedRandomProjection(784, width, projection_type="orthogonal", bias=bias, persistent=persistent, seed=projection_seed, dtype=dtype)
        self.decoder = ParametrizedRandomProjection(width, 784, fixed_proj=self.encoder.fixed_proj.T, bias=bias, persistent=persistent, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.decoder(torch.relu(self.encoder(x.flatten(1))))).view_as(x)


def seed_everything(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, loss_fn: nn.Module) -> float:
    model.eval(); total_loss = 0.0
    dtype = next(model.parameters()).dtype
    with torch.no_grad():
        for images, _ in loader:
            images = images.to(device=device, dtype=dtype); total_loss += loss_fn(model(images), images).item() * images.size(0)
    return total_loss / len(loader.dataset)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data"); parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256); parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-2); parser.add_argument("--seed", type=int, default=0); parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--bias", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--persistent", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--projection-seed", type=int, default=None, help="Seed for the encoder projection")
    parser.add_argument("--dtype", choices=("float64", "float32", "float16", "bfloat16"), default="float32")
    args = parser.parse_args(); seed_everything(args.seed)
    dtype = {"float64": torch.float64, "float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[args.dtype]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = datasets.MNIST(args.data_dir, train=True, download=True, transform=transforms.ToTensor())
    test = datasets.MNIST(args.data_dir, train=False, download=True, transform=transforms.ToTensor())
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train, args.batch_size, shuffle=True, num_workers=args.workers, generator=generator)
    test_loader = DataLoader(test, args.batch_size, num_workers=args.workers)
    model = PRPAutoencoder(args.width, args.bias, args.persistent, args.projection_seed, dtype).to(device); optimizer = torch.optim.Adam(model.parameters(), lr=args.lr); loss_fn = nn.MSELoss()
    print(f"device={device} dtype={args.dtype} bias={args.bias} persistent={args.persistent} trainable_parameters={sum(p.numel() for p in model.parameters()):,}")
    for epoch in range(1, args.epochs + 1):
        model.train(); total_loss = 0.0
        for images, _ in train_loader:
            images = images.to(device=device, dtype=next(model.parameters()).dtype); optimizer.zero_grad(); loss = loss_fn(model(images), images); loss.backward(); optimizer.step(); total_loss += loss.item() * images.size(0)
        print(f"epoch={epoch:02d} loss={total_loss / len(train):.6f} test_mse={evaluate(model, test_loader, device, loss_fn):.6f}")


if __name__ == "__main__": main()
