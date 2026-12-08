import numpy as np
import torch


def preprocess_image(image):

    pixels = np.asarray(image, dtype=np.float32)

    if pixels.shape != (28, 28):
        raise ValueError("Image must have shape 28x28")

    if not np.isfinite(pixels).all():
        raise ValueError("Pixel values must be finite")

    if np.any(pixels < 0) or np.any(pixels > 1):
        raise ValueError("Pixel values must be between 0 and 1")

    # Same normalization used during training
    pixels = (pixels - 0.1307) / 0.3081

    tensor = torch.from_numpy(pixels)

    return tensor.unsqueeze(0).unsqueeze(0)