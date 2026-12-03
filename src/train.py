import os
import pickle

import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data import read_data

TARGET = "price"


def main():
    df = read_data(os.environ["S3_BUCKET"], os.environ["S3_KEY"])
    df = df.drop(columns=["listing_id", "snapshot_date"])
    df = df.dropna(subset=[TARGET])
    df = df[df[TARGET] > 0]
    df = df[df[TARGET] <= df[TARGET].quantile(0.99)]

    X, y = df.drop(columns=[TARGET]), df[TARGET]
    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = X.select_dtypes(exclude="number").columns.tolist()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    preprocessor = ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), num_cols),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), cat_cols),
    ])
    pipeline = Pipeline([
        ("preprocess", preprocessor),
        ("model", TransformedTargetRegressor(
            regressor=RandomForestRegressor(
                n_estimators=200, random_state=42, n_jobs=-1
            ),
            func=np.log1p,
            inverse_func=np.expm1,
        )),
    ])
    pipeline.fit(X_train, y_train)

    pred = pipeline.predict(X_test)
    print("MAE :", round(mean_absolute_error(y_test, pred), 2))
    print("RMSE:", round(float(np.sqrt(mean_squared_error(y_test, pred))), 2))
    print("R2  :", round(r2_score(y_test, pred), 3))

    path = os.getenv("MODEL_PATH", "models/model.pkl")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(pipeline, f)
    print("Model saved to", path)


if __name__ == "__main__":
    main()
