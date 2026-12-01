# Project Specification: Multi-Class Arabic Reviews Sentiment Analysis (LABR)

## 1. Objective
Build a clean, reproducible, end-to-end NLP academic project for 3-class Arabic book reviews sentiment classification using the `mohamedadaly/labr` dataset from Hugging Face:
- Class 0: Negative (1–2 stars)
- Class 1: Neutral (3 stars)
- Class 2: Positive (4–5 stars)
(Code must also support switching to 5-class via a single config flag `num_classes=5`.)

## 2. Environment & Safety Constraints (CRITICAL)
- OS: Windows 11 (PowerShell). Always use `utf-8` / `utf-8-sig` encoding when reading/writing Arabic CSV/JSON files, and set `PYTHONUTF8=1` when running scripts.
- NEVER run full Transformer fine-tuning locally on CPU or without explicit user approval. Local validation of training code MUST use a `--dry-run` flag (e.g., 200 samples, 1 epoch, CPU-safe or small batch).
- Full fine-tuning will be executed on Google Colab T4 GPU via a generated self-contained notebook `notebooks/train_colab.ipynb`.
- NEVER fabricate or hardcode evaluation metrics in README or reports. All reported metrics must come strictly from saved JSON outputs of actual runs.

## 3. Strict NLP & ML Engineering Rules
- **Data Leakage Prevention:**
  1. Inspect actual column names and raw rating values (0..4 vs 1..5) dynamically before mapping.
  2. Drop nulls and deduplicate cleaned texts BEFORE splitting.
  3. Use stratified 80% Train / 10% Validation / 10% Test split with `seed=42`, and persist `data/test_split.csv`.
  4. Fit TF-IDF strictly inside `sklearn.pipeline.Pipeline` on Train only.
  5. Compute `class_weight="balanced"` strictly on Train labels only.
- **Arabic Preprocessing Rules:**
  - Apply light normalization only: remove HTML, URLs, diacritics, tatweel, collapse repeated chars (>2 -> 2), normalize Alef (`إأآا` -> `ا`).
  - DO NOT remove Arabic stopwords (negation words like مش، لا، لم، لن، ليس، غير are essential).
  - DO NOT apply aggressive stemming for Transformers.
  - Reuse the exact same `clean_arabic_text` function across training, evaluation, and Streamlit inference.
- **Evaluation & Plots:**
  - Primary metric: `Macro-F1` (never rely on Accuracy alone due to class imbalance). Also report `Weighted-F1`, `Accuracy`, and per-class Precision/Recall/F1.
  - Use clean English labels (`Negative`, `Neutral`, `Positive`) in `matplotlib`/`seaborn` plots to avoid broken Arabic glyph rendering on Windows.
- **Target Models for Comparison:**
  1. Baseline 1: Word TF-IDF (1-2 n-grams) + Balanced LogisticRegression
  2. Baseline 2: Word + Char_wb (3-5) TF-IDF + Balanced LinearSVC
  3. Transformer 1: `aubmindlab/bert-base-arabertv02`
  4. Transformer 2: `UBC-NLP/MARBERTv2` (with and without Weighted Cross-Entropy Loss)

## 4. Target Directory Structure
arabic-reviews-sentiment/
├── PROJECT_SPEC.md
├── requirements.txt
├── data/
├── results/
├── notebooks/
│   └── train_colab.ipynb
├── src/
│   ├── config.py
│   ├── preprocessing.py
│   ├── eda.py
│   ├── baseline.py
│   ├── train_transformer.py
│   └── evaluate.py
├── saved_model/
├── app.py
└── README.md