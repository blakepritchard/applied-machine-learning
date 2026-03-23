import os
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from keras.models import Sequential
from keras.layers import Dense, InputLayer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import joblib

# Determine base directory to correctly locate files
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, '..', '3DSinusoidalANN.csv')

print("Loading data from:", DATA_PATH)
data = pd.read_csv(DATA_PATH)
X = data[['x', 'z']]
y = data[['y']]

# Split Data (to match the notebook's approach)
X_train_full, X_test, y_train_full, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_train, X_valid, y_train, y_valid = train_test_split(X_train_full, y_train_full, random_state=42)

# Scale X
scaler_X = StandardScaler()
scaler_X.fit(X_train)
X_train_scaled = scaler_X.transform(X_train)
X_valid_scaled = scaler_X.transform(X_valid)
X_test_scaled = scaler_X.transform(X_test)

# Scale y
scaler_y = StandardScaler()
scaler_y.fit(y_train)
y_train_scaled = scaler_y.transform(y_train)
y_valid_scaled = scaler_y.transform(y_valid)
y_test_scaled = scaler_y.transform(y_test)

# Best Model Parameters from the Notebook
n_hidden = 8
n_neurons = 77
learning_rate = 0.03
epochs = 30

print(f"Building Keras model with {n_hidden} hidden layers and {n_neurons} neurons per layer...")

def build_model(n_hidden, n_neurons, learning_rate, input_shape=[2]):
    model = Sequential()
    model.add(InputLayer(input_shape=input_shape))
    for _ in range(n_hidden):
        model.add(Dense(n_neurons, activation='relu'))
    model.add(Dense(1))
    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(loss='mse', optimizer=optimizer)
    return model

model = build_model(n_hidden, n_neurons, learning_rate)

print("Training model...")
model.fit(
    X_train_scaled, 
    y_train_scaled, 
    epochs=epochs, 
    validation_data=(X_valid_scaled, y_valid_scaled),
    callbacks=[keras.callbacks.EarlyStopping(patience=10)],
    verbose=1
)

mse_test = model.evaluate(X_test_scaled, y_test_scaled)
print(f"Test MSE: {mse_test:.4f}")

# Save artifacts
model_path = os.path.join(BASE_DIR, 'model.keras')
scaler_X_path = os.path.join(BASE_DIR, 'scaler_X.pkl')
scaler_y_path = os.path.join(BASE_DIR, 'scaler_y.pkl')

print(f"Saving model to {model_path}...")
model.save(model_path)

print(f"Saving scalers to {scaler_X_path} and {scaler_y_path}...")
joblib.dump(scaler_X, scaler_X_path)
joblib.dump(scaler_y, scaler_y_path)

print("Training complete! Artifacts saved.")
