import pandas as pd
import numpy as np

from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

df = pd.read_csv("data/city_day.csv")

data = df["PM2.5"].ffill().bfill().values

data = data.reshape(-1,1)

scaler = MinMaxScaler()

data_scaled = scaler.fit_transform(data)

X=[]
y=[]

sequence=10

for i in range(sequence,len(data_scaled)):
    X.append(data_scaled[i-sequence:i])
    y.append(data_scaled[i])

X=np.array(X)
y=np.array(y)

split=int(0.8*len(X))

X_train=X[:split]
X_test=X[split:]

y_train=y[:split]
y_test=y[split:]

model=Sequential()

model.add(LSTM(64,return_sequences=True,input_shape=(sequence,1)))

model.add(LSTM(32))

model.add(Dense(1))

model.compile(
    optimizer="adam",
    loss="mse"
)

model.fit(
    X_train,
    y_train,
    epochs=20,
    batch_size=32
)

model.save("../models/lstm_model.h5")