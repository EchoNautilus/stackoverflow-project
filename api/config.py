# api/config.py
# Central configuration for the Stack Overflow API inference layer.
# Constants only. No logic.

# ==================================================
# Paths (relative to api/)
# ==================================================

ARTIFACTS_DIR = "../artifacts"

PRIMARY_TAG_ENCODER_PATH = f"{ARTIFACTS_DIR}/primary_tag_encoder.pkl"
TAGLIST_HASHER_PATH = f"{ARTIFACTS_DIR}/taglist_hasher.pkl"
MODELING_METADATA_PATH = f"{ARTIFACTS_DIR}/modeling_metadata.json"
MODEL_PATH = f"{ARTIFACTS_DIR}/lightgbm_final_model.txt"


# ==================================================
# Stack Exchange API configuration
# ==================================================

API_BASE_URL = "https://api.stackexchange.com/2.3"
QUESTIONS_ENDPOINT = "/questions"

SITE = "stackoverflow"

# 70 is bleeding edge; higher values may lead to errors and rate limiting
PAGE_SIZE = 70


# ==================================================
# Default feature values
# ==================================================

DEFAULT_VOTES_10MIN = 0
DEFAULT_VOTES_1H = 0
DEFAULT_SCORE_1H = 0

DEFAULT_COMMENTS_1H = 0
DEFAULT_AVG_COMMENT_LENGTH_1H = 0.0
DEFAULT_UNIQUE_COMMENTERS_1H = 0


# ==================================================
# Prediction settings
# ==================================================

PREDICTION_LABEL = "popular_7d"