from pathlib import Path

import numpy as np
import joblib
from tensorflow.keras.models import load_model

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"

# Load trained model and preprocessing artifacts
model = load_model(MODELS_DIR / "cnn_lstm_model.keras")

scaler = joblib.load(MODELS_DIR / "scaler.pkl")
city_encoder = joblib.load(MODELS_DIR / "city_encoder.pkl")
feature_names = joblib.load(MODELS_DIR / "feature_names.pkl")

print("Air Quality Prediction System")
print("--------------------------------")

city = input("Enter City name: ").strip()
PM10 = float(input("Enter PM10 value: "))
NO = float(input("Enter NO value: "))
NO2 = float(input("Enter NO2 value: "))
NOx = float(input("Enter NOx value: "))
NH3 = float(input("Enter NH3 value: "))
CO = float(input("Enter CO value: "))
SO2 = float(input("Enter SO2 value: "))
O3 = float(input("Enter O3 value: "))
Benzene = float(input("Enter Benzene value: "))
Toluene = float(input("Enter Toluene value: "))
Xylene = float(input("Enter Xylene value: "))
AQI = float(input("Enter AQI value: "))

if city not in city_encoder.classes_:
    available_cities = ", ".join(city_encoder.classes_[:10])
    raise ValueError(
        f"Unknown city '{city}'. Try one of these known cities: {available_cities}"
    )

city_encoded = city_encoder.transform([city])[0]

input_map = {
    "City": city_encoded,
    "PM10": PM10,
    "NO": NO,
    "NO2": NO2,
    "NOx": NOx,
    "NH3": NH3,
    "CO": CO,
    "SO2": SO2,
    "O3": O3,
    "Benzene": Benzene,
    "Toluene": Toluene,
    "Xylene": Xylene,
    "AQI": AQI,
}
input_data = np.array([[input_map[name] for name in feature_names]], dtype=float)

input_scaled = scaler.transform(input_data)
input_scaled = input_scaled.reshape((1, 1, input_scaled.shape[1]))

prediction = model.predict(input_scaled)

print("\nPredicted PM2.5 Level:", prediction[0][0])
