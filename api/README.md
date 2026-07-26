# Stack Overflow API Inference Layer

This directory contains the **real-time inference component** of the thesis project  
**“Predicting Emerging Trends on Stack Overflow Using Web Scraping and Machine Learning.”**

This is the *application layer* built on top of the completed historical data and modeling pipeline.

---

## What this folder (api/) IS

This folder implements a **lightweight, on-demand prediction system** that:

- fetches recently posted Stack Overflow questions via the Stack Exchange API
- preprocesses them to match the historical training schema
- reuses frozen preprocessing artifacts and a trained LightGBM model
- outputs probabilities of short-term popularity (e.g. 7-day horizon)

This code performs **inference only**.

No training happens here.  
No fitting happens here.  
No historical data is modified here.

---

## What this folder is NOT

This folder is **not**:

- an experimental environment
- a notebook-based analysis
- a retraining pipeline
- a production web service
- a separate project or repository

All learning, feature engineering, and model selection were completed earlier  
and are treated as **frozen inputs** in this phase.

---

## High-level flow

The inference pipeline follows a simple, linear process:

1. Fetch recent questions from the Stack Exchange API  
2. Preprocess raw API data into the same schema used during training  
3. Encode categorical features using saved artifacts  
4. Run the trained model to obtain popularity probabilities  
5. Output ranked predictions

Each step is implemented as a small, single-purpose module.

---

## File structure and responsibilities

- `config.py`  
  Central configuration: API parameters, file paths, default values.

- `fetch_questions.py`  
  Handles communication with the Stack Exchange API.  
  Returns raw question data (no preprocessing).

- `preprocess.py`  
  Transforms raw API data into aligned feature dictionaries.  
  Handles missing values safely.

- `encode_features.py`  
  Loads frozen encoders and converts features into model-ready arrays.

- `inference.py`  
  Loads the trained LightGBM model and runs the prediction pointing to `lightgbm_final_model.txt`.

- `run.py`  
  Entry point (equivalent to `main`).  
  Orchestrates the full pipeline and prints results.

---

## Design principles

This layer is intentionally:

- modular (each file has one responsibility)
- procedural (no classes, no frameworks)
- reproducible (uses frozen artifacts)
- minimal (only what is needed for inference)

---

## Why this exists (thesis context)

This API inference layer demonstrates that the trained model can be:

- reused without retraining
- applied to unseen, real-time data
- integrated into a simple predictive system

It serves as a **proof-of-concept** for a hybrid historical + real-time approach,
not as a production deployment.
