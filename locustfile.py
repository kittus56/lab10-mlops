from locust import HttpUser, task, constant
from torchvision.datasets import MNIST
import numpy as np
import random


dataset = MNIST(
    root="data",
    train=False,
    download=True
)

payloads = []

for i in range(1000):
    image, label = dataset[i]

    pixels = np.asarray(
        image, dtype=np.float32
    ) / 255.0

    payloads.append({
        "image": pixels.tolist()
    })


class MNISTUser(HttpUser):

    wait_time = constant(0.1)

    @task
    def predict_digit(self):

        with self.client.post(
            "/predict",
            json=random.choice(payloads),
            catch_response=True
        ) as response:

            if response.status_code != 200:
                response.failure(
                    f"HTTP {response.status_code}"
                )
            elif len(response.json()["probabilities"]) != 10:
                response.failure("Invalid prediction")
            else:
                response.success()