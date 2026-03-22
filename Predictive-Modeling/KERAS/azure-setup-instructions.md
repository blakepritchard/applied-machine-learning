# Azure Container Apps Setup Instructions

Follow these steps to configure your Azure environment and GitHub repository secrets to enable the CI/CD pipeline.

## Prerequisites
- Azure CLI installed and authenticated (`az login`)
- GitHub CLI installed and authenticated (`gh auth login`) or access to your repository settings on GitHub.

## 1. Set Environment Variables
```bash
export RESOURCE_GROUP="rg-keras-inference"
export LOCATION="eastus"
export ACR_NAME="acrkeras$(date +%s)" # ACR names must be globally unique
export ACA_ENV_NAME="aca-env-keras"
export APP_NAME="keras-inference-api"
export GITHUB_REPO="<your-github-username>/<your-repo-name>"
```

## 2. Create Resource Group
```bash
az group create --name $RESOURCE_GROUP --location $LOCATION
```

## 3. Create Azure Container Registry (ACR)
```bash
az acr create \
  --resource-group $RESOURCE_GROUP \
  --name $ACR_NAME \
  --sku Basic \
  --admin-enabled true

# Get ACR credentials
ACR_USERNAME=$(az acr credential show -n $ACR_NAME --query "username" -o tsv)
ACR_PASSWORD=$(az acr credential show -n $ACR_NAME --query "passwords[0].value" -o tsv)
```

## 4. Create Azure Container Apps Environment
```bash
az containerapp env create \
  --name $ACA_ENV_NAME \
  --resource-group $RESOURCE_GROUP \
  --location $LOCATION
```

## 5. Create Azure Service Principal for GitHub Actions
This creates an identity for GitHub Actions to deploy resources to your resource group.
```bash
SUBSCRIPTION_ID=$(az account show --query id -o tsv)

# Create service principal and output credentials
SP_CREDENTIALS=$(az ad sp create-for-rbac \
  --name "sp-github-actions" \
  --role contributor \
  --scopes /subscriptions/$SUBSCRIPTION_ID/resourceGroups/$RESOURCE_GROUP \
  --json-auth)
  
echo $SP_CREDENTIALS
```

## 6. Configure GitHub Secrets
Add the following secrets to your GitHub repository settings (Settings > Secrets and variables > Actions > New repository secret):

- `AZURE_CREDENTIALS`: Paste the entire JSON output from step 5.
- `AZURE_RESOURCE_GROUP`: Value of `$RESOURCE_GROUP` (e.g., `rg-keras-inference`)
- `AZURE_CONTAINER_REGISTRY`: Value of `$ACR_NAME` (just the name, not the .azurecr.io part)
- `ACR_USERNAME`: Value of `$ACR_USERNAME`
- `ACR_PASSWORD`: Value of `$ACR_PASSWORD`

You can also set these via the GitHub CLI:
```bash
gh secret set AZURE_CREDENTIALS -b "$SP_CREDENTIALS" -R $GITHUB_REPO
gh secret set AZURE_RESOURCE_GROUP -b "$RESOURCE_GROUP" -R $GITHUB_REPO
gh secret set AZURE_CONTAINER_REGISTRY -b "$ACR_NAME" -R $GITHUB_REPO
gh secret set ACR_USERNAME -b "$ACR_USERNAME" -R $GITHUB_REPO
gh secret set ACR_PASSWORD -b "$ACR_PASSWORD" -R $GITHUB_REPO
```

Once these secrets are set, push your code to the `main` branch to trigger the GitHub Actions deployment pipeline!
