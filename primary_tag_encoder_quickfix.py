# IGNORE

# This script adds "unknown" to the primary tag encoder if it's not already present to make it future-proof against unseen tags during inference. Run this once after training the encoder.

import joblib
import numpy as np

encoder_path = "artifacts/primary_tag_encoder.pkl"

le = joblib.load(encoder_path)

# If "unknown" not already present, add it
if "unknown" not in le.classes_:
    le.classes_ = np.append(le.classes_, "unknown")
    joblib.dump(le, encoder_path)
    print("Added 'unknown' to encoder.")
else:
    print("'unknown' already exists.")