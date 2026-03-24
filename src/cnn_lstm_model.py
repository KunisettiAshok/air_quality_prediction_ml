from pathlib import Path

import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, LSTM, Dense

from preprocessing import preprocess_data

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)

X, y, scaler, encoder, feature_names = preprocess_data("data/city_day.csv")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

X_train = X_train.reshape((X_train.shape[0], 1, X_train.shape[1]))
X_test = X_test.reshape((X_test.shape[0], 1, X_test.shape[1]))

model = Sequential()

model.add(Conv1D(
    filters=64,
    kernel_size=1,
    activation="relu",
    input_shape=(1, X_train.shape[2])
))

model.add(MaxPooling1D(pool_size=1))
model.add(LSTM(50))
model.add(Dense(25, activation="relu"))
model.add(Dense(1))

model.compile(
    optimizer="adam",
    loss="mse"
)

model.fit(
    X_train,
    y_train,
    epochs=20,
    batch_size=32,
    validation_split=0.2
)

pred = model.predict(X_test)

print("MAE:", mean_absolute_error(y_test, pred))
print("R2 Score:", r2_score(y_test, pred))

model.save(MODELS_DIR / "cnn_lstm_model.keras")

joblib.dump(scaler, MODELS_DIR / "scaler.pkl")
joblib.dump(encoder, MODELS_DIR / "city_encoder.pkl")
joblib.dump(feature_names, MODELS_DIR / "feature_names.pkl")
