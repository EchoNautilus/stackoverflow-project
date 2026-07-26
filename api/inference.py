# Run model inference using the trained LightGBM model.

import lightgbm as lgb

# Call constants from config.py
from config import MODEL_PATH

"""
run_inference() runs inference on encoded feature matrix.

Args:
X: numeric feature matrix from encode_features.py

Returns:
probabilities: array of popularity probabilities
"""

def run_inference(X):
    # --------------------------------------------------
    # Load trained model
    # --------------------------------------------------
    model = lgb.Booster(model_file=MODEL_PATH)

    # --------------------------------------------------
    # Run prediction
    # --------------------------------------------------
    probabilities = model.predict(X)

    return probabilities
