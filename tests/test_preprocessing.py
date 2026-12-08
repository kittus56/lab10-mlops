import pytest
import torch
import numpy as np

from app.preprocessing import preprocess_image


def test_output_shape():
    image = np.zeros((28, 28))
    result = preprocess_image(image)

    assert result.shape == (1, 1, 28, 28)


def test_output_dtype():
    image = np.zeros((28, 28))
    result = preprocess_image(image)

    assert result.dtype == torch.float32


def test_invalid_shape():
    image = np.zeros((10, 10))

    with pytest.raises(ValueError):
        preprocess_image(image)


def test_invalid_range():
    image = np.full((28, 28), 2.0)

    with pytest.raises(ValueError):
        preprocess_image(image)


def test_normalization():
    image = np.zeros((28, 28))
    result = preprocess_image(image)

    expected = (0 - 0.1307) / 0.3081

    assert result[0, 0, 0, 0].item() == pytest.approx(
        expected, abs=1e-6
    )


def test_invalid_nan():
    image = np.full((28, 28), np.nan)

    with pytest.raises(ValueError):
        preprocess_image(image)