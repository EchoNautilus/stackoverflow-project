# Entry point for the Stack Overflow API inference pipeline.

"""
NOTE: Set question parameters at fetch_questions.py
"""

from fetch_questions import fetch_requests
from preprocess import preprocess_questions
from encode_features import encode_features
from inference import run_inference


def main():
    # --------------------------------------------------
    # 1. Fetch recent questions from the API
    # --------------------------------------------------
    raw_questions = fetch_requests()

    if not raw_questions:
        print("No questions retrieved from the API.")
        return

    # --------------------------------------------------
    # 2. Preprocess raw questions into feature dicts
    # --------------------------------------------------
    preprocessed_questions = preprocess_questions(raw_questions)

    # --------------------------------------------------
    # 3. Encode features into numeric matrix
    # --------------------------------------------------
    X = encode_features(preprocessed_questions)

    # --------------------------------------------------
    # 4. Run model inference
    # --------------------------------------------------
    probabilities = run_inference(X)

    # --------------------------------------------------
    # 5. Output results
    # --------------------------------------------------
    print("Predicted popularity probabilities:\n")

    for q, p in zip(raw_questions, probabilities):
        title = q.get("title", "<no title>")
        print(f"[{p:.3f}] {title}")


if __name__ == "__main__":
    main()