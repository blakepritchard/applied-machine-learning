# Azure Container Apps Deployment Plan

## Architecture Overview

We will take the Keras model trained in the Jupyter Notebook and deploy it as a highly scalable and serverless API using Azure Container Apps. The CI/CD pipeline will be managed via GitHub Actions.

```mermaid
graph TD
    A[Data Scientist] -->|Trains & Exports Model| B(KERAS_NeuralNetwork.ipynb)
    B -->|model.keras, scaler_X.pkl, scaler_y.pkl| C[FastAPI App]
    C -->|Containerized| D(Docker Image)
    
    E[GitHub Actions] -->|Builds Image| D
    E -->|Pushes to| F[(Azure Container Registry)]
    E -->|Deploys to| G[Azure Container Apps]
    
    F -.->|Pulls Image| G
    
    H[Client Request] -->|HTTP POST| G
    G -->|Inference Result| H
```

## Implementation Steps

1. **Update & Run Notebook**: Modify `KERAS_NeuralNetwork.ipynb` to save the trained model (`model.keras`) and the scikit-learn standard scalers (`scaler_X.pkl`, `scaler_y.pkl`) locally, then run the notebook to generate these artifacts.
2. **Create Requirements File**: Generate a `requirements.txt` for the API containing `fastapi`, `uvicorn`, `tensorflow`, `scikit-learn`, `pandas`, and `joblib`.
3. **Develop FastAPI Service**: Write the inference logic in `app/main.py`. This app will load the model and scalers on startup, accept a JSON payload with `x` and `z` values, scale them, run the prediction, and inverse-scale the output to return the final `y` prediction.
4. **Create Dockerfile**: Create a lightweight Docker image pulling a Python slim base, copying the artifacts and API script, installing dependencies, and exposing port 8000.
5. **Configure GitHub Actions**: Create a `.github/workflows/deploy-aca.yml` file to automate building the Docker container, pushing to Azure Container Registry (ACR), and updating the Azure Container App.
6. **Azure Setup Instructions**: Provide the necessary Azure CLI commands to provision the Azure Container Registry, Azure Container Apps Environment, and the App itself, as well as instructions for setting up the required GitHub Secrets.