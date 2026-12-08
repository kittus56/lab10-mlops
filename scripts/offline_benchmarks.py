import time
from pathlib import Path

import torch
import numpy as np
import pandas as pd

from app.model import SimpleCNN
from app.preprocessing import preprocess_image
from torchvision.datasets import MNIST


def main():

    torch.set_num_threads(1)

    model = SimpleCNN()

    model.load_state_dict(
        torch.load(
            "models/mnist_cnn.pt",
            map_location="cpu",
            weights_only=True
        )
    )

    model.eval()

    dataset = MNIST(
        root="data",
        train=False,
        download=True
    )

    latencies = []

    with torch.inference_mode():

        # Warm-up
        for i in range(50):
            image = np.asarray(dataset[i][0]) / 255.0
            model(preprocess_image(image))

        # Benchmark
        for i in range(1000):

            image = np.asarray(dataset[i][0]) / 255.0

            start = time.perf_counter()

            tensor = preprocess_image(image)
            output = torch.softmax(model(tensor), dim=1)

            elapsed = (time.perf_counter() - start) * 1000

            latencies.append(elapsed)

    results = {
        "mode": "Offline CPU",
        "mean_ms": np.mean(latencies),
        "p50_ms": np.percentile(latencies, 50),
        "p95_ms": np.percentile(latencies, 95),
        "p99_ms": np.percentile(latencies, 99)
    }

    df = pd.DataFrame([results])

    Path("results").mkdir(exist_ok=True)

    df.to_csv("results/offline_latency.csv", index=False)

    print(df.to_string(index=False))
    print("Offline benchmark completed!")


if __name__ == "__main__":
    main()