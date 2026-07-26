# Convert raw Stack Exchange API question data into feature dictionaries aligned with the historical schema.

from datetime import datetime, timezone

# Call constants from config.py
from config import (
    DEFAULT_VOTES_10MIN,
    DEFAULT_VOTES_1H,
    DEFAULT_SCORE_1H,
    DEFAULT_COMMENTS_1H,
    DEFAULT_AVG_COMMENT_LENGTH_1H,
    DEFAULT_UNIQUE_COMMENTERS_1H,
)

"""
preprcoess_questions() preprocess raw API question dictionaries into
feature-aligned dictionaries expected by the model.

Args:
raw_questions: list of dicts from Stack Exchange API

Returns:
list of dicts with aligned feature keys
"""

def preprocess_questions(raw_questions):

    processed = []

    for q in raw_questions:
        # ------------------------------
        # Basic fields
        # ------------------------------
        title = q.get("title", "")
        tags = q.get("tags", [])
        creation_date = q.get("creation_date")

        # ------------------------------
        # Time features
        # ------------------------------
        if creation_date is not None:
            dt = datetime.fromtimestamp(creation_date, tz=timezone.utc)
            hour_posted = dt.hour
            weekday_posted = dt.weekday()
        else:
            hour_posted = None
            weekday_posted = None

        # ------------------------------
        # Tag features
        # ------------------------------
        primary_tag = tags[0] if tags else None
        tag_list = tags
        tag_count = len(tags)

        # ------------------------------
        # Title features
        # ------------------------------
        title_length = len(title)
        title_word_count = len(title.split())

        # ------------------------------
        # Early engagement (unavailable for new questions)
        # ------------------------------
        votes_10min = DEFAULT_VOTES_10MIN
        votes_1h = DEFAULT_VOTES_1H
        score_1h = DEFAULT_SCORE_1H

        comments_1h = DEFAULT_COMMENTS_1H
        avg_comment_length_1h = DEFAULT_AVG_COMMENT_LENGTH_1H
        unique_commenters_1h = DEFAULT_UNIQUE_COMMENTERS_1H

        # Assemble processed question dict
        processed.append({
            "title_length": title_length,
            "title_word_count": title_word_count,

            "tag_count": tag_count,
            "primary_tag": primary_tag,
            "tag_list": tag_list,

            "hour_posted": hour_posted,
            "weekday_posted": weekday_posted,

            "votes_10min": votes_10min,
            "votes_1h": votes_1h,
            "score_1h": score_1h,

            "comments_1h": comments_1h,
            "avg_comment_length_1h": avg_comment_length_1h,
            "unique_commenters_1h": unique_commenters_1h,
        })

    return processed