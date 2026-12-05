import importlib
import pickle

from fastapi.testclient import TestClient


def test_predict_endpoint(fitted_pipeline, tmp_path, monkeypatch):
    pipe, _ = fitted_pipeline
    path = tmp_path / "model.pkl"
    with open(path, "wb") as f:
        pickle.dump(pipe, f)
    monkeypatch.setenv("MODEL_PATH", str(path))

    from api import main
    importlib.reload(main)

    payload = {
        "latitude": 51.5, "longitude": -0.1, "accommodates": 2,
        "bathrooms": 1.0, "bedrooms": 1.0, "beds": 1.0, "minimum_nights": 2.0,
        "neighbourhood_cleansed": "Westminster",
        "property_type": "Entire rental unit", "room_type": "Entire home/apt",
    }
    with TestClient(main.app) as client:
        r = client.post("/predict", json=payload)
    assert r.status_code == 200
    assert r.json()["predicted_price"] > 0
