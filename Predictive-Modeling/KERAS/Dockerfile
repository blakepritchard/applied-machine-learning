FROM python:3.12-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements file and install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code and model artifacts
COPY app/ app/
COPY model.keras .
COPY scaler_X.pkl .
COPY scaler_y.pkl .

# Set environment variables for model paths
ENV MODEL_PATH=/app/model.keras
ENV SCALER_X_PATH=/app/scaler_X.pkl
ENV SCALER_Y_PATH=/app/scaler_y.pkl

# Expose the port the app runs on
EXPOSE 8000

# Command to run the application
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
