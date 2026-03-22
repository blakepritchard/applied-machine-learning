import os
import sys
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import joblib

print("Loading data...")
data = pd.read_csv('3DSinusoidalANN.csv')

X = data[['x','z']]
y = data[['y']]

# Split the Test and Training Set
X_train_full, X_test, y_train_full, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_train, X_valid, y_train, y_valid = train_test_split(X_train_full, y_train_full, random_state=42)

# Scale X
print("Scaling features...")
scaler_X = StandardScaler()
X_train_scaled = scaler_X.fit_transform(X_train)
X_valid_scaled = scaler_X.transform(X_valid)
X_test_scaled = scaler_X.transform(X_test)

# Scale y
scaler_y = StandardScaler()
y_train_scaled = scaler_y.fit_transform(y_train)
y_valid_scaled = scaler_y.transform(y_valid)
y_test_scaled = scaler_y.transform(y_test)

print("Building model...")
# Best parameters
n_hidden = 8
n_neurons = 77
learning_rate = 0.0021183673469387754

model = keras.models.Sequential()
model.add(keras.layers.InputLayer(input_shape=[2]))

for layer in range(n_hidden):
    model.add(keras.layers.Dense(n_neurons, activation='relu'))

model.add(keras.layers.Dense(1))

optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
model.compile(loss='mean_squared_error', optimizer=optimizer)

print("Training model...")
model.fit(
    X_train_scaled, 
    y_train_scaled, 
    epochs=50, 
    batch_size=24,
    validation_data=(X_valid_scaled, y_valid_scaled),
    callbacks=[keras.callbacks.EarlyStopping(patience=10)],
    verbose=1
)

# Evaluate
mse_test = model.evaluate(X_test_scaled, y_test_scaled)
print(f"Test MSE: {mse_test}")

print("Exporting model and scalers...")
model.save('model.keras')
joblib.dump(scaler_X, 'scaler_X.pkl')
joblib.dump(scaler_y, 'scaler_y.pkl')

print("Export complete!")
