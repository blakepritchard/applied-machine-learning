import json

with open('KERAS_NeuralNetwork.ipynb', 'r') as f:
    nb = json.load(f)

new_markdown_cell = {
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "### Export Model and Scalers for Deployment\n",
        "Save the best trained model and data scalers for use in our FastAPI inference container."
    ]
}

new_code_cell = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "import joblib\n",
        "\n",
        "# Save the trained model\n",
        "new_model.save('model.keras')\n",
        "\n",
        "# Save the scikit-learn scalers\n",
        "joblib.dump(scaler_X, 'scaler_X.pkl')\n",
        "joblib.dump(scaler_y, 'scaler_y.pkl')\n",
        "\n",
        "print(\"Model and scalers exported successfully!\")"
    ]
}

nb['cells'].append(new_markdown_cell)
nb['cells'].append(new_code_cell)

with open('KERAS_NeuralNetwork.ipynb', 'w') as f:
    json.dump(nb, f, indent=1)
