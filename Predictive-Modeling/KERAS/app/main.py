from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import tensorflow as tf
import numpy as np
import pandas as pd
import os

app = FastAPI(
    title="3D Sinusoidal ANN Inference API",
    description="API for predicting y values based on x and z coordinates using a Keras Neural Network",
    version="1.0.0"
)

# Global variables for model and scalers
model = None
scaler_X = None
scaler_y = None

class PredictionRequest(BaseModel):
    x: float
    z: float

class PredictionResponse(BaseModel):
    y: float

@app.on_event("startup")
async def load_model():
    global model, scaler_X, scaler_y
    try:
        model_path = os.getenv("MODEL_PATH", "model.keras")
        scaler_x_path = os.getenv("SCALER_X_PATH", "scaler_X.pkl")
        scaler_y_path = os.getenv("SCALER_Y_PATH", "scaler_y.pkl")
        
        print(f"Loading model from {model_path}...")
        model = tf.keras.models.load_model(model_path)
        
        print(f"Loading scalers from {scaler_x_path} and {scaler_y_path}...")
        scaler_X = joblib.load(scaler_x_path)
        scaler_y = joblib.load(scaler_y_path)
        
        print("Model and scalers loaded successfully.")
    except Exception as e:
        print(f"Error loading model or scalers: {e}")
        # Not raising an exception here allows the app to start but fail cleanly on prediction requests.
        # But for an inference server, it's better to fail fast. 
        raise e

@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    if model is None or scaler_X is None or scaler_y is None:
        raise HTTPException(status_code=500, detail="Model or scalers not loaded")
    
    try:
        # Prepare input data
        input_data = pd.DataFrame([[request.x, request.z]], columns=['x', 'z'])
        
        # Scale input
        scaled_input = scaler_X.transform(input_data)
        
        # Predict
        scaled_prediction = model.predict(scaled_input)
        
        # Inverse scale prediction
        prediction = scaler_y.inverse_transform(scaled_prediction)
        
        return PredictionResponse(y=float(prediction[0][0]))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    return {"status": "healthy", "model_loaded": model is not None}
