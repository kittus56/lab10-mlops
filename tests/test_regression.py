import torch
from pathlib import Path
from torchvision.datasets import MNIST
from torchvision.transforms import ToTensor

from app.model import SimpleCNN
from app.preprocessing import preprocess_image


BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "mnist_cnn.pt"

ACCURACY_THRESHOLD = 0.9607


def test_model_accuracy():

    torch.set_num_threads(1)

    model = SimpleCNN()

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location="cpu",
            weights_only=True
        )
    )

    model.eval()

    dataset = MNIST(
        root=str(BASE_DIR / "data"),
        train=False,
        download=True,
        transform=ToTensor()
    )

    generator = torch.Generator().manual_seed(42)

    indices = torch.randperm(
        len(dataset),
        generator=generator
    )[:1000]

    correct = 0

    with torch.inference_mode():

        for index in indices:

            image, label = dataset[index.item()]

            tensor = preprocess_image(
                image.squeeze(0).numpy()
            )

            output = model(tensor)

            prediction = output.argmax(dim=1).item()

            if prediction == label:
                correct += 1

    accuracy = correct / 1000

    print(f"\nRegression accuracy: {accuracy:.2%}")
    print(f"Required threshold: {ACCURACY_THRESHOLD:.2%}")

    assert accuracy >= ACCURACY_THRESHOLD, (
        f"Accuracy regression detected: {accuracy:.2%}"
    )