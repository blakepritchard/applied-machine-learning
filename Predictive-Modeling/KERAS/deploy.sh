#!/bin/bash
set -eo pipefail

echo "=========================================================="
echo " Starting Deployment Pipeline for Keras 3D Sinusoidal API "
echo "=========================================================="

# 1. Prepare Environment & Train the Model
echo ">>> Step 1: Training the Keras Model Locally..."
# We create a temporary virtual environment to ensure dependencies are present
# for the training phase of the pipeline.
if [ ! -d "venv" ]; then
    echo "Creating python virtual environment..."
    python3 -m venv venv
fi

echo "Activating virtual environment..."
source venv/bin/activate

echo "Installing requirements..."
pip install -q --upgrade pip
pip install -q -r app/requirements.txt

echo "Running training script..."
python3 app/train.py

echo "Deactivating virtual environment..."
deactivate
echo ">>> Model Training Complete."

# 2. Deploy to OpenShift
echo ""
echo ">>> Step 2: Deploying to Local OpenShift Cluster..."

# Ensure the user is logged into OpenShift
if ! oc whoami &>/dev/null; then
    echo "ERROR: Not logged into an OpenShift cluster."
    echo "Please log in using 'oc login' before running this pipeline."
    exit 1
fi

PROJECT_NAME="keras-api"
APP_NAME="keras-3d-api"

echo "Setting up project: $PROJECT_NAME"
# Switch to project or create it
oc project "$PROJECT_NAME" 2>/dev/null || oc new-project "$PROJECT_NAME"

echo "Creating binary build configuration (if not exists)..."
# We use binary build so we can upload the current directory (including model) 
# straight to the cluster's internal registry.
if ! oc get bc/$APP_NAME &>/dev/null; then
    oc new-build --binary --name=$APP_NAME -l app=$APP_NAME
fi

echo "Starting Docker build in OpenShift..."
oc start-build $APP_NAME --from-dir=. --follow

echo "Deploying application (if not exists)..."
if ! oc get deployment/$APP_NAME &>/dev/null && ! oc get dc/$APP_NAME &>/dev/null; then
    oc new-app $APP_NAME -l app=$APP_NAME
fi

echo "Exposing Route..."
if ! oc get route/$APP_NAME &>/dev/null; then
    oc expose svc/$APP_NAME --port=8080
fi

ROUTE_URL=$(oc get route $APP_NAME -o jsonpath='{"http://"}{.spec.host}')

echo "=========================================================="
echo " Deployment Pipeline Finished Successfully! "
echo "=========================================================="
echo "Your API will be available at: $ROUTE_URL"
echo ""
echo "Test the health endpoint:"
echo "curl $ROUTE_URL/health"
echo ""
echo "Test a prediction:"
echo "curl -X POST \"$ROUTE_URL/predict\" -H \"Content-Type: application/json\" -d '{\"x\": 0.5, \"z\": -0.2}'"
echo "=========================================================="
