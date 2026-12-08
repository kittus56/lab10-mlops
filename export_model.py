from pathlib import Path
import torch

checkpoint = torch.load(
    "../lab06/checkpoints/checkpoint.pt",
    map_location="cpu",
    weights_only=False
)

Path("models").mkdir(exist_ok=True)

torch.save(
    checkpoint["model"],
    "models/mnist_cnn.pt"
)

size = Path("models/mnist_cnn.pt").stat().st_size

print("Model exported successfully!")
print(f"Model size: {size / 1000000:.3f} MB")
print("Saved to models/mnist_cnn.pt")