import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@pytest.fixture
def small_df():
    rng = np.random.default_rng(0)
    n = 60
    return pd.DataFrame({
        "latitude": rng.uniform(51.3, 51.7, n),
        "longitude": rng.uniform(-0.3, 0.1, n),
        "accommodates": rng.integers(1, 6, n),
        "bathrooms": rng.choice([1.0, 1.5, 2.0, np.nan], n),
        "bedrooms": rng.integers(1, 4, n).astype(float),
        "beds": rng.integers(1, 4, n).astype(float),
        "minimum_nights": rng.integers(1, 5, n).astype(float),
        "neighbourhood_cleansed": rng.choice(["Westminster", "Camden"], n),
        "property_type": rng.choice(["Entire rental unit", "Private room in home"], n),
        "room_type": rng.choice(["Entire home/apt", "Private room"], n),
        "price": rng.uniform(40, 400, n),
    })


def build_pipeline(X):
    num = X.select_dtypes(include="number").columns.tolist()
    cat = X.select_dtypes(exclude="number").columns.tolist()
    pre = ColumnTransformer([
        ("num", Pipeline([("i", SimpleImputer(strategy="median")),
                          ("s", StandardScaler())]), num),
        ("cat", Pipeline([("i", SimpleImputer(strategy="most_frequent")),
                          ("o", OneHotEncoder(handle_unknown="ignore"))]), cat),
    ])
    return Pipeline([("preprocess", pre), ("model", TransformedTargetRegressor(
        regressor=RandomForestRegressor(n_estimators=5, random_state=0),
        func=np.log1p, inverse_func=np.expm1))])


@pytest.fixture
def fitted_pipeline(small_df):
    X, y = small_df.drop(columns=["price"]), small_df["price"]
    return build_pipeline(X).fit(X, y), X
