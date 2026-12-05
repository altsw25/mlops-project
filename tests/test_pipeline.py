import pickle

import numpy as np


def test_predictions_count_and_finite(fitted_pipeline):
    pipe, X = fitted_pipeline
    pred = pipe.predict(X)
    assert len(pred) == len(X)
    assert np.isfinite(pred).all()


def test_transform_shape(fitted_pipeline):
    pipe, X = fitted_pipeline
    out = pipe.named_steps["preprocess"].transform(X)
    assert out.shape[0] == len(X)
    assert out.shape[1] > X.shape[1]


def test_save_load_same_predictions(fitted_pipeline, tmp_path):
    pipe, X = fitted_pipeline
    path = tmp_path / "model.pkl"
    with open(path, "wb") as f:
        pickle.dump(pipe, f)
    with open(path, "rb") as f:
        loaded = pickle.load(f)
    assert np.allclose(pipe.predict(X), loaded.predict(X))
