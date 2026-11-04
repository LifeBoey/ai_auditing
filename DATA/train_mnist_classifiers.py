"""
Train small MNIST classifiers to audit labels with (run_audit_imclass.py).

    MNIST train split (mnist_download/, from make_mnist500.py)
        -> weights/mnist/mnist_<arch>.pt   one TorchScript model per architecture

The 500 audit images come from the MNIST test split, so no model has seen them.
Each saved model takes (N, 1, 28, 28) images in [0, 1] and returns (N, 10) logits;
normalisation is built in, so the audit needs no model-specific preprocessing.

    python train_mnist_classifiers.py
    python train_mnist_classifiers.py --archs cnn --epochs 5
"""

import argparse
import warnings
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import MNIST

# Paths relative to this script
BASE_DIR = Path(__file__).resolve().parent
DOWNLOAD_DIR = BASE_DIR / "mnist_download"
OUTPUT_DIR = BASE_DIR / "weights" / "mnist"

MEAN, STD = 0.1307, 0.3081  # MNIST train-set pixel statistics
RANDOM_SEED = 42


def mlp():
    return nn.Sequential(nn.Flatten(), nn.Linear(784, 256), nn.ReLU(),
                         nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 10))


def cnn():
    return nn.Sequential(
        nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(64 * 7 * 7, 128), nn.ReLU(), nn.Linear(128, 10))


def lenet():
    return nn.Sequential(
        nn.Conv2d(1, 6, 5, padding=2), nn.BatchNorm2d(6), nn.Tanh(), nn.AvgPool2d(2),
        nn.Conv2d(6, 16, 5), nn.BatchNorm2d(16), nn.Tanh(), nn.AvgPool2d(2),
        nn.Flatten(), nn.Linear(16 * 5 * 5, 120), nn.Tanh(), nn.Dropout(0.2),
        nn.Linear(120, 84), nn.Tanh(), nn.Linear(84, 10))


ARCHS = {"mlp": mlp, "cnn": cnn, "lenet": lenet}


class Normalized(nn.Module):
    """Takes raw [0, 1] pixels, so whoever loads the model doesn't need MEAN / STD."""

    def __init__(self, net):
        super().__init__()
        self.net = net
        self.mean, self.std = MEAN, STD  # attributes, so TorchScript keeps them

    def forward(self, x):
        return self.net((x - self.mean) / self.std)


def accuracy(model, loader, device):
    model.eval()
    correct = 0
    with torch.no_grad():
        for x, y in loader:
            correct += (model(x.to(device)).argmax(1).cpu() == y).sum().item()
    return correct / len(loader.dataset)


def train(arch, epochs, device):
    torch.manual_seed(RANDOM_SEED)
    to_tensor = transforms.ToTensor()
    train_loader = DataLoader(MNIST(DOWNLOAD_DIR, train=True, download=True, transform=to_tensor),
                              batch_size=128, shuffle=True)
    test_loader = DataLoader(MNIST(DOWNLOAD_DIR, train=False, download=True, transform=to_tensor),
                             batch_size=1000)

    model = Normalized(ARCHS[arch]()).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for epoch in range(epochs):
        model.train()
        for x, y in train_loader:
            optimizer.zero_grad()
            nn.functional.cross_entropy(model(x.to(device)), y.to(device)).backward()
            optimizer.step()
        print(f"  {arch} epoch {epoch + 1}/{epochs}: test accuracy {accuracy(model, test_loader, device):.4f}")

    model = model.cpu().eval()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)  # torch.jit is deprecated but still the simplest portable format
        path = OUTPUT_DIR / f"mnist_{arch}.pt"
        torch.jit.save(torch.jit.script(model), path)
    print(f"Wrote {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--archs", default=",".join(ARCHS), help=f"comma-separated, from {', '.join(ARCHS)}")
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for arch in args.archs.split(","):
        train(arch, args.epochs, device)


if __name__ == "__main__":
    main()
