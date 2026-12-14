import httpx
import numpy as np
from torchvision.datasets import MNIST


dataset = MNIST(
    root="data",
    train=False,
    download=True
)

URL = "http://127.0.0.1:8000/predict"

rng = np.random.default_rng(42)

indices = rng.choice(
    len(dataset),
    size=200,
    replace=False
)


with httpx.Client(timeout=30) as client:

    print("Sending 100 normal MNIST images...")

    for index in indices[:100]:

        image = dataset[int(index)][0]

        pixels = np.asarray(
            image,
            dtype=np.float32
        ) / 255.0

        response = client.post(
            URL,
            json={"image": pixels.tolist()}
        )

        response.raise_for_status()

    print("Normal requests completed.")

    print("Sending 100 shifted images...")

    for index in indices[100:]:

        image = dataset[int(index)][0]

        pixels = np.asarray(
            image,
            dtype=np.float32
        ) / 255.0

        shifted = np.clip(
            pixels + 0.4,
            0,
            1
        )

        response = client.post(
            URL,
            json={"image": shifted.tolist()}
        )

        response.raise_for_status()

    print("Shifted requests completed.")
    print("Check logs/alerts.jsonl for drift alerts.")