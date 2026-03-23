import os
from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
import tensorflow as tf
from tensorflow import keras
import joblib
import logging

# Initialize FastAPI App
app = FastAPI(title="Keras 3D Sinusoidal API", version="1.0.0")
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Determine base directory to correctly locate files
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model_path = os.path.join(BASE_DIR, 'model.keras')
scaler_X_path = os.path.join(BASE_DIR, 'scaler_X.pkl')
scaler_y_path = os.path.join(BASE_DIR, 'scaler_y.pkl')

try:
    logger.info("Loading Keras Model from %s", model_path)
    model = keras.models.load_model(model_path)
    
    logger.info("Loading Scalers from %s and %s", scaler_X_path, scaler_y_path)
    scaler_X = joblib.load(scaler_X_path)
    scaler_y = joblib.load(scaler_y_path)
    
    logger.info("Successfully loaded model and scalers.")
except Exception as e:
    logger.error("Failed to load model or scalers. Did you run train.py first?")
    logger.exception(e)

class PredictionRequest(BaseModel):
    x: float
    z: float

class PredictionResponse(BaseModel):
    y: float

@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    # Prepare input
    input_data = np.array([[request.x, request.z]])
    
    # Scale input
    input_scaled = scaler_X.transform(input_data)
    
    # Predict
    prediction_scaled = model.predict(input_scaled, verbose=0)
    
    # Inverse scale prediction
    prediction = scaler_y.inverse_transform(prediction_scaled)
    
    return {"y": float(prediction[0][0])}

@app.get("/health")
def health():
    return {"status": "ok"}
