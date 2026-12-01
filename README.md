# Multi-Class Arabic Reviews Sentiment Analysis (LABR)

End-to-end, leak-free NLP pipeline for 3-class Arabic book review sentiment classification (**Negative**, **Neutral**, **Positive**) on the [`mohamedadaly/labr`](https://huggingface.co/datasets/mohamedadaly/labr) dataset, comparing classical TF-IDF baselines against fine-tuned Arabic Transformers (**AraBERTv02** and **MARBERTv2** with class-weighted loss) and deployed via an interactive RTL **Streamlit** app.

---

## 1. Project Overview & Dataset Summary

- **Dataset:** `mohamedadaly/labr` (Large-Scale Arabic Book Reviews)
- **Raw Schema:** `train` (`11,760` rows) + `test` (`2,935` rows) = **`14,695` raw reviews** with columns `['text', 'label']` and 0-indexed star ratings `0..4` (`2,939` rows per rating, mapped dynamically via `+1` offset to `1..5` stars).
- **Target Mapping (`num_classes = 3`, configurable to `5` in `src/config.py`):**
  - `0` — **Negative** (1–2 stars)
  - `1` — **Neutral** (3 stars)
  - `2` — **Positive** (4–5 stars)

### Leak-Free Preprocessing & Splitting
1. **Null & Empty Filtering:** `14,695` raw rows retained after dropping nulls and empty cleaned strings.
2. **Pre-Split Deduplication:** Removed **`311` duplicate cleaned reviews** strictly on `clean_text` *before* splitting, leaving **`14,384` unique reviews** and guaranteeing zero train/validation/test text overlap.
3. **Stratified 80 / 10 / 10 Split (`seed = 42`):**
   - **Train:** `11,507` reviews (`data/train_split.csv`)
   - **Validation:** `1,438` reviews (`data/val_split.csv`)
   - **Test (unseen):** `1,439` reviews (`data/test_split.csv`)
4. **Class Distribution (`N = 14,384`):**
   - `Negative`: `5,704` (`39.66%`)
   - `Neutral`: `2,898` (`20.15%`)
   - `Positive`: `5,782` (`40.20%`)
5. **Review Word-Length Justification (`max_length = 128`):**
   - Cleaned word count: `min = 1`, `median = 32.0`, `mean = 61.3`, `P90 = 137.0`, `P95 = 211.0`, `P99 = 485.0`, `max = 2,912`.
   - `89.11%` of reviews contain `<= 128` words, making `max_length = 128` a balanced compute/coverage choice for T4 GPU fine-tuning.

### Arabic Light-Normalization Rationale (`src/preprocessing.py`)
The shared `clean_arabic_text` function is reused identically across EDA, baseline training, Transformer fine-tuning, evaluation, and Streamlit inference:
- Unescapes HTML entities and strips HTML tags and URLs.
- Removes Arabic diacritics (tashkeel) and tatweel (`ـ`).
- Collapses character elongations (`> 2` repetitions $\rightarrow 2$).
- Normalizes Alef variants (`إأآا` $\rightarrow$ `ا`) and collapses extra whitespace.
- **Preserves Arabic stopwords and negation particles** (`مش`, `لا`, `لم`, `لن`, `ليس`, `غير`), and avoids aggressive stemming so Transformer subword context remains intact.

---

## 2. Exploratory Data Analysis Plots

### Class Distribution & Stratified Splits
![Class Distribution](results/class_distribution.png)

### Review Word-Count Distribution
![Review Length Distribution](results/review_length_distribution.png)

---

## 3. Experimental Results

All metrics below are taken strictly from saved JSON outputs: `results/baseline_metrics.json`, `results/transformer_metrics.json` (Colab T4 GPU: `max_length=128`, `batch_size=16`, `grad_accum=2`, `epochs=3`, `lr=2e-5`, `fp16=True`, `EarlyStoppingCallback(2)`), and `results/test_metrics.json`.

**Primary Metric:** `Macro-F1` (due to the 20.15% `Neutral` minority class). Balanced class weights computed strictly on Train labels: `Negative = 0.8406`, `Neutral = 1.6547`, `Positive = 0.8292`.

| # | Model | Val Macro-F1 | Val Weighted-F1 | Val Accuracy | Test Macro-F1 | Test Weighted-F1 | Test Accuracy | Test Neutral F1 |
| :-: | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | Word TF-IDF (1–2) + Balanced `LogisticRegression` | 0.6026 | 0.6468 | 0.6453 | 0.5734 | 0.6203 | 0.6199 | 0.3362 |
| 2 | Word (1–2) + `char_wb` (3–5) TF-IDF + Balanced `LinearSVC` | 0.5870 | 0.6417 | 0.6530 | 0.5609 | 0.6175 | 0.6289 | 0.2744 |
| 3 | `aubmindlab/bert-base-arabertv02` (Unweighted CE) | 0.6324 | 0.6905 | 0.7010 | 0.6372 | 0.6959 | 0.7095 | 0.3401 |
| 4 | `UBC-NLP/MARBERTv2` (Unweighted CE) | 0.6487 | 0.7040 | 0.7093 | 0.6612 | 0.7098 | **0.7158** | 0.4157 |
| 5 | `UBC-NLP/MARBERTv2` (**Balanced Weighted CE**) | **0.6551** | 0.7006 | 0.6892 | **0.6764** | **0.7163** | 0.7095 | **0.4744** |

### Best Model Test Per-Class Breakdown (`saved_model/` — Exp 5)
From `results/test_metrics.json` (`N = 1,439`):

| Class | Precision | Recall | F1-Score | Support |
| --- | :---: | :---: | :---: | :---: |
| `Negative` | 0.8228 | 0.7320 | 0.7748 | 571 |
| `Neutral` | 0.4310 | 0.5276 | 0.4744 | 290 |
| `Positive` | 0.7812 | 0.7785 | 0.7799 | 578 |

- **Key Takeaway:** Switching from MSA-oriented `AraBERTv02` to dialect-aware `MARBERTv2` with Train-only balanced Cross-Entropy weights improved **Test Macro-F1 by `+0.1030`** over the best TF-IDF baseline (`0.5734` $\rightarrow$ `0.6764`) and lifted **`Neutral` F1 from `0.3362` to `0.4744`**. Extreme polarity reversals (`Negative` $\leftrightarrow$ `Positive`) account for only `42 + 37 = 79 / 1,439` (`5.49%`) of test samples.

### Test Confusion Matrix & Model Comparison (`saved_model/`)
![Model Comparison](results/model_comparison.png)

![Test Confusion Matrix](results/confusion_matrix.png)

---

## 4. Error Analysis

Inspection of the top 30 highest-confidence misclassifications in `data/error_analysis.csv` highlights five representative failure modes:

1. **Explicit 3-star cue drowned by negative critique (`true_label=Neutral`, `pred_label=Negative`, `confidence=0.9715`):**
   > *"على الشهرة اللي حققتها الرواية الا انني ارى انها , الرواية, لا تستحق الا ثلاث نجمات في احسن الاحوال الخاتمة لم تكن على نفس مستوى الرواية"*
   - The reviewer explicitly rates it "three stars at best", but negative phrasing about the ending triggers a confident `Negative` prediction.
2. **Negated praise / rhetorical understatement (`true_label=Positive`, `pred_label=Negative`, `confidence=0.9593`):**
   > *"لا تعليق. فأي تعليق يقلل منقيمة الكتاب"*
   - Idiomatic praise ("No comment; any comment would lessen the book's value") uses negation (`لا`) and diminishing wording (`يقلل`), causing a polarity flip.
3. **Goodreads rating/text mismatch (`true_label=Neutral`, `pred_label=Positive`, `confidence=0.9511`):**
   > *"رااااااااااااائعه جدا من أجمل ماقرأت"*
   - Purely enthusiastic praise assigned 3 stars (`Neutral`) by the original reviewer — inherent label noise in user-star ratings.
4. **Praise-then-rejection pivot (`true_label=Negative`, `pred_label=Positive`, `confidence=0.9442`):**
   > *"رآآآئعة استمعتُ بها كثيرا لأ أنصح أحداً بقرائتها لإحتوائها على مقاطع جنسية خادشة ولا ابتاعها لأنها معيبة في مكتبتي"*
   - Opens with strong praise ("wonderful, enjoyed it a lot") before pivoting to strong rejection on moral grounds.
5. **Mixed long review truncated at 128 tokens (`true_label=Neutral`, `pred_label=Positive`, `confidence=0.9400`):**
   > *"أسلوب ، و تعبيرات ، و ( وصــف طــبـيـعــة ) ! ... عجبني الصيغة / القالب ... بس القصـــــــة بأه :: عاااادية ... حسيت اني ضيعت وقتي..."*
   - Praises the literary style in the opening half (within `max_length=128`) and criticizes the plot later in the review.

---

## 5. Project Structure

```text
Multi-Class Arabic Reviews Sentiment/
├── PROJECT_REPORT.md                   # Technical defense report & Q&A
├── requirements.txt
├── .gitignore
├── app.py                              # Streamlit RTL inference app
├── notebooks/
│   └── train_colab.ipynb               # Self-contained Colab T4 GPU training notebook
├── src/
│   ├── config.py                       # Paths, seed=42, max_length=128, 3/5-class config
│   ├── preprocessing.py                # Shared light Arabic normalization & rating mapping
│   ├── eda.py                          # Schema inspection, dedup, stratified split, EDA plots
│   ├── baseline.py                     # Leak-free TF-IDF + LogReg / LinearSVC pipelines
│   ├── train_transformer.py            # CLI Transformer trainer (supports --dry_run)
│   └── evaluate.py                     # Unseen test evaluation, confusion matrix, error export
├── data/
│   ├── train_split.csv
│   ├── val_split.csv
│   ├── test_split.csv
│   └── error_analysis.csv
├── results/
│   ├── baseline_metrics.json
│   ├── transformer_metrics.json
│   ├── transformer_val_metrics.json
│   ├── test_metrics.json
│   ├── class_distribution.png
│   ├── review_length_distribution.png
│   ├── model_comparison.png
│   └── confusion_matrix.png
└── saved_model/                        # Best Colab checkpoint (MARBERTv2 Weighted CE)
```

---

## 6. Windows PowerShell Setup & Usage

### 1. Create Environment & Install Dependencies
```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Run EDA, Stratified Splitting & TF-IDF Baselines
```powershell
$env:PYTHONUTF8=1
.venv\Scripts\python.exe -m src.eda
.venv\Scripts\python.exe -m src.baseline
```

### 3. Evaluate Saved Transformer on Unseen Test Split
*(Expects fine-tuned model weights inside `saved_model/`, trained via `notebooks/train_colab.ipynb` on Google Colab T4 GPU.)*
```powershell
$env:PYTHONUTF8=1
.venv\Scripts\python.exe -m src.evaluate
```

### 4. Launch the Streamlit Arabic RTL App
```powershell
$env:PYTHONUTF8=1
.venv\Scripts\streamlit.exe run app.py
```

*(For safe local CPU smoke-testing of training code without full fine-tuning, run `.venv\Scripts\python.exe -m src.train_transformer --dry_run --use_class_weights`.)*
