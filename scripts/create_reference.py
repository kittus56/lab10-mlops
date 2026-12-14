import torch
import numpy as np
from pathlib import Path
from torchvision.datasets import MNIST


dataset = MNIST(
    root="../lab06/data",
    train=True,
    download=True
)

generator = torch.Generator().manual_seed(42)

indices = torch.randperm(
    len(dataset),
    generator=generator
)[:12000]

images = dataset.data[indices].float() / 255.0

reference = images.mean(dim=(1, 2)).numpy()

Path("models").mkdir(exist_ok=True)

np.save(
    "models/reference_distribution.npy",
    reference
)

print("Reference distribution created!")
print("Reference samples:", len(reference))
print("Mean pixel intensity:", reference.mean())
print("Standard deviation:", reference.std())