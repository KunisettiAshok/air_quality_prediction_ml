from pathlib import Path

import pandas as pd
from sklearn.impute import KNNImputer
from sklearn.preprocessing import LabelEncoder, MinMaxScaler


def preprocess_data(path):
    csv_path = Path(path)
    if not csv_path.is_absolute():
        csv_path = Path(__file__).resolve().parent.parent / csv_path

    df = pd.read_csv(csv_path)

    # Remove columns not needed
    df = df.drop(columns=["AQI_Bucket", "Date"])

    # Encode city column
    encoder = LabelEncoder()
    df["City"] = encoder.fit_transform(df["City"])

    # Handle missing values
    imputer = KNNImputer(n_neighbors=5)
    df = pd.DataFrame(imputer.fit_transform(df), columns=df.columns)

    # Split features and target
    X = df.drop(columns=["PM2.5"])
    y = df["PM2.5"]

    # Scale features
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y, scaler, encoder, X.columns.tolist()
