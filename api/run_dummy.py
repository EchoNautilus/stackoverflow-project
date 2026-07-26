# Temporary sanity check using dummy data (NO API calls)

from preprocess import preprocess_questions
from encode_features import encode_features
from inference import run_inference


def main():
    # --------------------------------------------------
    # Dummy API-like questions
    # --------------------------------------------------
    dummy_questions = [
        {
            "title": "Why does LEFT JOIN return NULL values?",
            "tags": ["sql", "join", "database"],
            "creation_date": 1700000000,  # fake Unix timestamp
        },
        {
            "title": "How to fix indentation error in Python?",
            "tags": ["python", "syntax", "error"],
            "creation_date": 1700003600,
        },
        {
            "title": "Segmentation fault when using pointers in C",
            "tags": ["c", "pointers", "memory"],
            "creation_date": 1700007200,
        },
    ]

    print("Running dummy pipeline...\n")

    # --------------------------------------------------
    # 1. Preprocess
    # --------------------------------------------------
    preprocessed = preprocess_questions(dummy_questions)
    print("Preprocessed OK")

    # --------------------------------------------------
    # 2. Encode
    # --------------------------------------------------
    X = encode_features(preprocessed)
    print(f"Encoded feature matrix shape: {X.shape}")

    # --------------------------------------------------
    # 3. Inference
    # --------------------------------------------------
    probs = run_inference(X)

    # --------------------------------------------------
    # 4. Output
    # --------------------------------------------------
    print("\nDummy predictions:\n")
    for q, p in zip(dummy_questions, probs):
        print(f"[{p:.3f}] {q['title']}")


if __name__ == "__main__":
    main()
