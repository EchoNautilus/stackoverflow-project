# Encode preprocessed feature dictionaries into numeric matrices expected by the trained model.

import json
import joblib
import numpy as np

# Call constants from config.py
from config import (
    PRIMARY_TAG_ENCODER_PATH,
    TAGLIST_HASHER_PATH,
    MODELING_METADATA_PATH,
)

"""
encode_features() encodes preprocessed feature dictionaries into a numeric feature matrix.

Args:
preprocessed_questions: list of dicts produced by preprocess.py

Returns:
X: numpy array or sparse-compatible matrix for model inference
"""

def encode_features(preprocessed_questions):

    # --------------------------------------------------
    # Load artifacts from artifacts/
    # --------------------------------------------------
    primary_tag_encoder = joblib.load(PRIMARY_TAG_ENCODER_PATH)

    with open(MODELING_METADATA_PATH, "r") as f:
        metadata = json.load(f)

    numeric_features = metadata["numeric_features"]
    hash_dim = metadata["hash_dim"]

    # --------------------------------------------------
    # Build feature arrays for numeric features
    # --------------------------------------------------
    numeric_rows = []
    primary_tags = []
    tag_lists = []

    for q in preprocessed_questions:
        numeric_rows.append([q.get(f, 0) for f in numeric_features])
        primary_tags.append(q.get("primary_tag"))
        tag_lists.append(q.get("tag_list", []))

    X_numeric = np.array(numeric_rows, dtype=np.float32)

    # --------------------------------------------------
    # Encode categorical features (handles unknown tags by mapping to "unknown" category)
    # --------------------------------------------------
    encoder_classes = set(primary_tag_encoder.classes_)

    safe_tags = []
    for t in primary_tags:
        if t in encoder_classes:
            safe_tags.append(t)
        else:
            safe_tags.append("unknown")

    primary_tag_encoded = primary_tag_encoder.transform(safe_tags).reshape(-1, 1)
    
    
    # --------------------------------------------------
    # Encode tag lists using manual hashing (same as Phase 3)
    # --------------------------------------------------
    tag_hash_rows = []

    for tags in tag_lists:
        vec = np.zeros(hash_dim, dtype=np.float32)
        for tag in tags:
            idx = hash(tag) % hash_dim
            vec[idx] += 1
        tag_hash_rows.append(vec)

    taglist_encoded = np.vstack(tag_hash_rows)

    # --------------------------------------------------
    # Combine all features
    # --------------------------------------------------
    X = np.hstack([
        X_numeric,
        primary_tag_encoded,
        taglist_encoded,
    ])

    return X