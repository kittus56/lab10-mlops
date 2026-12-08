import pytest

from fastapi.testclient import TestClient
from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_health(client):

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_valid_prediction(client):

    image = [[0.5] * 28 for _ in range(28)]

    response = client.post(
        "/predict",
        json={"image": image}
    )

    assert response.status_code == 200

    result = response.json()

    assert 0 <= result["prediction"] <= 9
    assert 0 <= result["confidence"] <= 1
    assert len(result["probabilities"]) == 10

    assert sum(result["probabilities"]) == pytest.approx(
        1.0, abs=1e-5
    )


def test_invalid_shape(client):

    image = [[0.5] * 10 for _ in range(10)]

    response = client.post(
        "/predict",
        json={"image": image}
    )

    assert response.status_code == 400


def test_invalid_range(client):

    image = [[2.0] * 28 for _ in range(28)]

    response = client.post(
        "/predict",
        json={"image": image}
    )

    assert response.status_code == 400


def test_missing_image(client):

    response = client.post(
        "/predict",
        json={}
    )

    assert response.status_code == 400