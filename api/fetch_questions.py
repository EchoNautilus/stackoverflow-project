# Fetch recent questions from the Stack Exchange API

import time
import requests

# Call constants from config.py
from config import (
    API_BASE_URL,
    SITE,
    PAGE_SIZE,
)


"""
fetch_recent_questions() fetches a small batch (see PAGE_SIZE from config.py) of recent Stack Overflow questions.

Returns:
List of raw question dictionaries (as returned by the API)
"""

def fetch_requests():
    """
    Fetch Stack Overflow questions for popularity prediction (7-day horizon).

    Snapshot modes:
    - cold : newest questions immediately after creation
    - warm : questions created 30–120 minutes ago
    - hot  : questions created 4-6 hours ago

    The snapshot mode only affects which questions are selected.
    """

    # --------------------------------------------------
    # Snapshot mode selection
    # --------------------------------------------------
    SNAPSHOT_MODE = "cold"   # options: "cold", "warm", "hot"

    NOW = int(time.time())

    if SNAPSHOT_MODE == "cold":
        MIN_AGE = 0
        MAX_AGE = None

    elif SNAPSHOT_MODE == "warm":
        MIN_AGE = 30 * 60       # 30 minutes
        MAX_AGE = 120 * 60      # 2 hours

    elif SNAPSHOT_MODE == "hot":
        MIN_AGE = 4 * 3600     # ~4 hours
        MAX_AGE = 6 * 3600     # ~6 hours

    else:
        raise ValueError("Invalid SNAPSHOT_MODE")

    # --------------------------------------------------
    # API request
    # --------------------------------------------------
    params = {
        "order": "desc",
        "sort": "creation",
        "site": SITE,
        "pagesize": PAGE_SIZE,
        "filter": "default",
    }

    response = requests.get(
        f"{API_BASE_URL}/questions",
        params=params,
        timeout=10,
    )

    response.raise_for_status()
    items = response.json().get("items", [])

    # --------------------------------------------------
    # Filter questions by age window
    # --------------------------------------------------
    filtered_questions = []

    for q in items:
        creation_time = q.get("creation_date")
        if creation_time is None:
            continue

        age = NOW - creation_time

        if age < MIN_AGE:
            continue
        if MAX_AGE is not None and age > MAX_AGE:
            continue

        filtered_questions.append(q)

    return filtered_questions