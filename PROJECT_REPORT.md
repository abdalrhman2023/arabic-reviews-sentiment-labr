# Technical Report & Defense Brief: Multi-Class Arabic Reviews Sentiment Analysis (LABR)

> **Prepared for Academic Review & Project Discussion**  
> **Dataset:** `mohamedadaly/labr` (14,695 raw $\rightarrow$ 14,384 deduplicated Arabic book reviews)  
> **Best Model:** `UBC-NLP/MARBERTv2` with Train-Only Balanced Weighted Cross-Entropy  
> **Unseen Test Performance:** **Macro-F1 = `0.6764`** | **Weighted-F1 = `0.7163`** | **Accuracy = `0.7095`**

---

## 1. Executive Summary & Problem Statement

Sentiment analysis on Arabic book reviews presents three core NLP challenges:
1. **Morphological & Dialectal Diversity:** Reviews on Goodreads (`LABR`) freely mix Modern Standard Arabic (MSA) with regional dialects (especially Egyptian Arabic, e.g., *"مش حلو خالص"*).
2. **Negation Sensitivity:** Short negation particles (`مش`, `لا`, `لم`, `لن`, `ليس`, `غير`) completely invert sentence polarity; standard stopword lists would destroy sentiment signal.
3. **Class Imbalance & 3-Star Ambiguity:** In the 3-class formulation (`Negative`, `Neutral`, `Positive`), the `Neutral` (3-star) class accounts for only **20.15%** of reviews and often combines praise and criticism within the same review.

This project builds a **reproducible, zero-leakage NLP pipeline** comparing two classical TF-IDF baselines against three fine-tuned Arabic Transformer experiments (`AraBERTv02`, unweighted `MARBERTv2`, and class-weighted `MARBERTv2`), evaluated on a strictly held-out test set and deployed in an interactive Arabic RTL **Streamlit** application (`app.py`).

### Key Achievements
- **+0.1030 Macro-F1 gain** over the strongest classical baseline (`0.5734` $\rightarrow$ **`0.6764`**).
- **+0.1382 F1 improvement on the minority `Neutral` class** (`0.3362` baseline $\rightarrow$ `0.4157` unweighted MARBERTv2 $\rightarrow$ **`0.4744`** balanced weighted MARBERTv2).
- **Low severe-reversal rate:** Extreme polarity flips (`Negative` $\leftrightarrow$ `Positive`) occur in only **5.49% (`79 / 1,439`)** of test predictions; the vast majority of errors are adjacent boundary disagreements involving `Neutral`.
- **Verified Cross-Platform Reproducibility:** Stratified splits (`seed=42`) and evaluation metrics match identically (`0.0` difference) between Google Colab T4 GPU and local Windows CPU evaluation.

---

## 2. System Architecture & Repository Organization

```mermaid
flowchart LR
    A["HF Dataset: mohamedadaly/labr (14,695)"] --> B["clean_arabic_text (Light Normalization)"]
    B --> C["Pre-Split Deduplication (14,384)"]
    C --> D["Stratified 80/10/10 Split (seed=42)"]
    D --> E["Train (11,507)"]
    D --> F["Val (1,438)"]
    D --> G["Test (1,439)"]
    E --> H["Baselines: TF-IDF Pipelines (CPU)"]
    E --> I["Transformers: AraBERTv02 & MARBERTv2 (Colab T4)"]
    F --> H
    F --> I
    I --> J["Best Checkpoint: saved_model/ (MARBERTv2 Weighted)"]
    G --> K["src/evaluate.py -> test_metrics.json & error_analysis.csv"]
    J --> K
    J --> L["app.py (Streamlit Arabic RTL UI)"]
```

| Module / File | Role & Key Engineering Safeguards |
| --- | --- |
| `src/config.py` | Centralizes `seed=42`, `max_length=128`, paths, and `ProjectConfig(num_classes=3)` (supports switching to `5`-class mapping cleanly). |
| `src/preprocessing.py` | Implements `clean_arabic_text` (shared across EDA, baselines, Transformers, evaluation, and Streamlit) and dynamic `0..4` / `1..5` star detection (`infer_star_offset`, `map_ratings_series`). |
| `src/eda.py` | Inspects raw HF schema, drops nulls/empty strings, deduplicates on `clean_text` **before** splitting, writes `utf-8-sig` CSV splits, and saves 300-DPI English-labeled plots. |
| `src/baseline.py` | Fits `sklearn.pipeline.Pipeline` models (`LogisticRegression` and `LinearSVC` with `class_weight="balanced"`) strictly on `train_split.csv`. |
| `src/train_transformer.py` | CLI Trainer supporting `--model_name`, `--use_class_weights` (`WeightedTrainer`), `--dry_run`, and Transformers 4.x/5.x API compatibility. |
| `notebooks/train_colab.ipynb` | Self-contained Google Colab T4 GPU notebook (`fp16=True`, `EarlyStoppingCallback(2)`) reproducing exact splits and running Experiments 3–5. |
| `src/evaluate.py` | Evaluates `saved_model/` on unseen `data/test_split.csv`, exports `results/test_metrics.json`, `results/confusion_matrix.png`, and top-30 errors (`data/error_analysis.csv`). |
| `app.py` | High-contrast RTL Streamlit web interface with `@st.cache_resource`, 3 quick-test examples, confidence card, probability bar chart, and cleaned-text inspection. |

---

## 3. Dataset Audit, Leak-Free Engineering & EDA

### 3.1 Raw Schema Inspection
Dynamic inspection of `mohamedadaly/labr` via `src/eda.py` showed:
- **HF Splits:** `train` (`11,760` rows) + `test` (`2,935` rows) = **`14,695` raw rows**.
- **Columns & Features:** `['text', 'label']` where `label` is `ClassLabel(names=['1', '2', '3', '4', '5'])` encoded as integers `0..4` (`2,939` rows per rating).
- **Dynamic Rating Mapping:** Detected `0..4` scale $\rightarrow$ applied `+1` offset to recover `1..5` stars, then mapped to 3 classes:
  - `0` (`Negative`): 1–2 stars
  - `1` (`Neutral`): 3 stars
  - `2` (`Positive`): 4–5 stars

### 3.2 Data Leakage Prevention Audit (Verified)
Five strict ML engineering safeguards were audited and verified across the workspace:
1. **Mitigating Built-In Hugging Face Split Overlap:** Auditing the raw `mohamedadaly/labr` HF `train` (`11,760`) and `test` (`2,935`) splits revealed **`65` exact `raw_text` overlaps (`68` after normalization)** between HF's built-in `train` and `test` splits. Merging all HF splits, cleaning, and deduplicating **before** splitting prevented all `68` cross-split leaks and removed **`311` duplicate cleaned texts** (`14,695` $\rightarrow$ **`14,384`** across `272` duplicate groups, with only `14` 3-class label conflicts).
2. **Disjoint Stratified 80 / 10 / 10 Split (`seed=42`):**
   - `data/train_split.csv`: **11,507** (`Negative: 39.65%`, `Neutral: 20.14%`, `Positive: 40.20%`)
   - `data/val_split.csv`: **1,438** (`Negative: 39.64%`, `Neutral: 20.17%`, `Positive: 40.19%`)
   - `data/test_split.csv`: **1,439** (`Negative: 39.68%`, `Neutral: 20.15%`, `Positive: 40.17%`)
   - Verified `0` overlapping `clean_text` entries across Train, Validation, and Test.
3. **Train-Only Vectorizer Fitting:** TF-IDF (`TfidfVectorizer` / `FeatureUnion`) is encapsulated inside `sklearn.pipeline.Pipeline` and fit solely on `train_split.csv`.
4. **Train-Only Class Weights:** `compute_class_weight("balanced", ...)` is computed strictly on `train_split.csv` labels:
   - `Negative`: **`0.8406`** | `Neutral`: **`1.6547`** | `Positive`: **`0.8292`**
5. **Single Shared Cleaner:** `clean_arabic_text` is imported identically by EDA, baselines, Transformer training, test evaluation, and Streamlit inference.

### 3.3 Class Balance, Script Audit & Sequence-Length Justification (`max_length = 128`)
- **Cleaned Dataset Counts (`N = 14,384`):** `Negative = 5,704 (39.66%)`, `Neutral = 2,898 (20.15%)`, `Positive = 5,782 (40.20%)`.
- **Script & Length Sanity Audit:** `0` reviews lack Arabic characters; only `14` rows (`0.10%`) have `<= 3` characters (mostly valid short opinions such as `"حلو"`, `"ملل"`, `"وحش"`).
- **Cleaned Word-Count Statistics:** `min = 1`, `median = 32.0`, `mean = 61.3`, `P90 = 137.0`, `P95 = 211.0`, `P99 = 485.0`, `max = 2,912`, with **`89.11% <= 128` words**.
- **Actual `MARBERTv2` WordPiece Subword Token Lengths:** Because Arabic is morphologically rich, `128` words expand slightly into subwords: `min = 3`, `median = 39.0`, `mean = 75.25`, `P90 = 167.0`, **`P95 = 256.0`**, `max = 3,558` (**`85.82% <= 128` subword tokens**; **`95.03% <= 256` subword tokens**).
- **Class-Conditional Length Pattern:** `Neutral` reviews are the longest on average (`64.31` words / `78.70` tokens mean; `35` words / `43` tokens median) compared to `Negative` (`58.93` words / `72.28` tokens) and `Positive` (`62.13` words / `76.45` tokens), reflecting mixed pros-and-cons commentary.

![Class Distribution](results/class_distribution.png)

![Review Length Distribution](results/review_length_distribution.png)

---

## 4. Arabic Light Normalization Design (`src/preprocessing.py`)

`clean_arabic_text` applies reversible, non-destructive normalization tailored for Arabic Transformers:
1. Unescapes HTML entities (`html.unescape`) and strips HTML tags (`<[^>]+>`) and URLs (`http://`, `https://`, `www.`).
2. Removes Arabic diacritics / tashkeel (`[\u0610-\u061A\u064B-\u065F\u0670]`) and tatweel (`\u0640`).
3. Collapses excessive character repetition (`> 2` identical consecutive chars $\rightarrow 2$, preserving emphasis like `جدااا` $\rightarrow$ `جداا` without distorting normal gemination).
4. Normalizes Alef variants (`إأآا` $\rightarrow$ `ا`) and normalizes whitespace.

**Quantitative Cleaning Impact on `N = 14,384` Unique Reviews:**
- Alef variants (`إأآ`) normalized: **`10,378` reviews (`72.15%`)**
- Diacritics / tashkeel removed: **`4,446` reviews (`30.91%`)**
- Excessive character elongations (`> 2`) collapsed: **`1,351` reviews (`9.39%`)**
- Tatweel (`ـ`) removed: **`709` reviews (`4.93%`)**
- HTML tags / URLs: `0` in this dataset slice (handled defensively for real-world inference)

**Verified Behavior Examples:**
- `"<b>الكتاب</b> مش حلو خالص https://example.com واللهِ جميييييل أوي إإإ"` $\rightarrow$ `"الكتاب مش حلو خالص والله جمييل اوي اا"`
- `"لا، لم، لن، ليس، غير مفيــد"` $\rightarrow$ `"لا، لم، لن، ليس، غير مفيد"`

**Why Stopwords & Stemming Are Excluded (Measured on `train_split.csv`, `N = 11,507`):**  
Standard Arabic stopword lists remove negation particles that strongly shift review polarity toward `Negative`:
- `لا`: **`3,099` reviews (`26.93%`)** — `45.6%` Negative vs `34.1%` Positive
- `لم`: **`2,714` reviews (`23.59%`)** — `51.8%` Negative vs `29.3%` Positive
- `غير`: **`1,080` reviews (`9.39%`)** — `48.9%` Negative vs `31.2%` Positive
- `مش` (Egyptian colloquial): **`736` reviews (`6.40%`)** — `50.7%` Negative vs `27.0%` Positive
- `ليس`: **`661` reviews (`5.74%`)** — `47.2%` Negative vs `34.0%` Positive

Similarly, aggressive root stemming destroys inflectional/dialectal cues expected by `AraBERTv02`/`MARBERTv2` WordPiece subwords, and normalizing `ة` $\rightarrow$ `ه` or `ى` $\rightarrow$ `ي` was intentionally avoided so BERT preserves lexical distinctions (e.g., `على` vs `علي`).

---

## 5. Experimental Setup & Models Evaluated

| Exp | Model | Features / Architecture | Loss / Weighting | Environment |
| :-: | --- | --- | --- | --- |
| 1 | `LogisticRegression` | Word TF-IDF `(1, 2)`, `sublinear_tf=True`, `min_df=2`, `max_features=100k` | `class_weight="balanced"` | Local CPU |
| 2 | `LinearSVC` | `FeatureUnion`: Word `(1, 2)` + `char_wb` `(3, 5)`, `max_features=100k` each | `class_weight="balanced"` | Local CPU |
| 3 | `aubmindlab/bert-base-arabertv02` | BERT Base (MSA-focused pretraining) | Unweighted Cross-Entropy | Colab T4 (`fp16`) |
| 4 | `UBC-NLP/MARBERTv2` | BERT Base (MSA + Arabic dialects) | Unweighted Cross-Entropy | Colab T4 (`fp16`) |
| 5 | `UBC-NLP/MARBERTv2` | BERT Base (MSA + Arabic dialects) | **Balanced Weighted Cross-Entropy** | Colab T4 (`fp16`) |

**Transformer Hyperparameters (Experiments 3–5):** `max_length = 128`, `batch_size = 16`, `grad_accum = 2` (effective batch size `32`), `epochs = 3`, `lr = 2e-5`, `weight_decay = 0.01`, `warmup_steps` (`10%` of training steps), `EarlyStoppingCallback(patience=2)`, best checkpoint chosen strictly by **Validation `Macro-F1`**.

---

## 6. Quantitative Results & Analysis

### 6.1 Overall Benchmark Comparison
All values are verified directly from `results/baseline_metrics.json`, `results/transformer_metrics.json`, and `results/test_metrics.json`.

| # | Model | Val Macro-F1 | Val Weighted-F1 | Val Accuracy | Test Macro-F1 | Test Weighted-F1 | Test Accuracy |
| :-: | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | Word TF-IDF (1–2) + Balanced `LogisticRegression` | 0.6026 | 0.6468 | 0.6453 | 0.5734 | 0.6203 | 0.6199 |
| 2 | Word (1–2) + `char_wb` (3–5) + Balanced `LinearSVC` | 0.5870 | 0.6417 | 0.6530 | 0.5609 | 0.6175 | 0.6289 |
| 3 | `aubmindlab/bert-base-arabertv02` (Unweighted) | 0.6324 | 0.6905 | 0.7010 | 0.6372 | 0.6959 | 0.7095 |
| 4 | `UBC-NLP/MARBERTv2` (Unweighted) | 0.6487 | **0.7040** | **0.7093** | 0.6612 | 0.7098 | **0.7158** |
| 5 | `UBC-NLP/MARBERTv2` (**Balanced Weighted CE**) | **0.6551** | 0.7006 | 0.6892 | **0.6764** | **0.7163** | 0.7095 |

![Model Comparison](results/model_comparison.png)

### 6.2 Test Per-Class Breakdown (`N = 1,439`)

| Model | Negative F1 (`n=571`) | Neutral F1 (`n=290`) | Positive F1 (`n=578`) |
| --- | :---: | :---: | :---: |
| Baseline 1 (`LogisticRegression`) | 0.6947 | 0.3362 | 0.6893 |
| Baseline 2 (`LinearSVC`) | 0.7133 | 0.2744 | 0.6949 |
| Exp 3 (`AraBERTv02` Unweighted) | **0.7822** | 0.3401 | **0.7893** |
| Exp 4 (`MARBERTv2` Unweighted) | 0.7805 | 0.4157 | 0.7874 |
| Exp 5 (`MARBERTv2` Balanced Weighted CE) | 0.7748 | **0.4744** | 0.7799 |

**Detailed Test Metrics for Selected Best Model (`saved_model/` — Exp 5):**
- **Negative (`n=571`):** Precision `0.8228`, Recall `0.7320`, F1 `0.7748`
- **Neutral (`n=290`):** Precision `0.4310`, Recall `0.5276`, F1 `0.4744`
- **Positive (`n=578`):** Precision `0.7812`, Recall `0.7785`, F1 `0.7799`

### 6.3 Confusion Matrix Analysis (`saved_model/`)
From `results/test_metrics.json` and `results/confusion_matrix.png`:
- **Negative (`571`):** `418` (`73.2%`) predicted `Negative`, `111` (`19.4%`) predicted `Neutral`, `42` (`7.4%`) predicted `Positive`.
- **Neutral (`290`):** `153` (`52.8%`) predicted `Neutral`, `53` (`18.3%`) predicted `Negative`, `84` (`29.0%`) predicted `Positive`.
- **Positive (`578`):** `450` (`77.9%`) predicted `Positive`, `91` (`15.7%`) predicted `Neutral`, `37` (`6.4%`) predicted `Negative`.
- **Observation:** Only **`79 / 1,439` (`5.49%`)** of test reviews suffer severe polarity reversal (`Negative` $\leftrightarrow$ `Positive`). Class weighting trades a small drop in raw Accuracy (`0.7158` $\rightarrow$ `0.7095`) for a **+14.5 percentage-point jump in `Neutral` Recall (`0.3828` $\rightarrow$ `0.5276`)** and higher overall **Macro-F1** and **Weighted-F1**.

![Test Confusion Matrix](results/confusion_matrix.png)

---

## 7. Error Analysis & Interactive Inference Verification

### 7.1 Top Error Modes (`data/error_analysis.csv`)
1. **Explicit 3-Star Cue Drowned by Negative Critique** (`Neutral` $\rightarrow$ `Negative`, conf `0.9715`):  
   *"على الشهرة اللي حققتها الرواية الا انني ارى انها , الرواية, لا تستحق الا ثلاث نجمات في احسن الاحوال الخاتمة لم تكن على نفس مستوى الرواية"*  
   The negative tone regarding the ending overrides the literal mention of *"ثلاث نجمات"* (three stars).
2. **Negated Praise / Idiomatic Understatement** (`Positive` $\rightarrow$ `Negative`, conf `0.9593`):  
   *"لا تعليق. فأي تعليق يقلل منقيمة الكتاب"*  
   Rhetorical praise containing negation (`لا`) and diminishing phrasing (`يقلل`) causes polarity inversion.
3. **Dataset Star/Text Mismatch (Label Noise)** (`Neutral` $\rightarrow$ `Positive`, conf `0.9511`):  
   *"رااااااااااااائعه جدا من أجمل ماقرأت"*  
   Purely positive text rated 3 stars by the original Goodreads reviewer.
4. **Praise-Then-Rejection Pivot** (`Negative` $\rightarrow$ `Positive`, conf `0.9442`):  
   *"رآآآئعة استمعتُ بها كثيرا لأ أنصح أحداً بقرائتها لإحتوائها على مقاطع جنسية خادشة ولا ابتاعها لأنها معيبة في مكتبتي"*  
   Strong praise in the opening clause outweighs the subsequent moral rejection.
5. **Long Mixed Review Truncated at `max_length = 128`** (`Neutral` $\rightarrow$ `Positive`, conf `0.9400`):  
   *"أسلوب ، و تعبيرات ، و ( وصــف طــبـيـعــة ) ! ... عجبني الصيغة / القالب ... بس القصـــــــة بأه :: عاااادية ... حسيت اني ضيعت وقتي..."*  
   Positive remarks on style appear in the first 128 tokens, while negative judgment on plot appears later.

### 7.2 Live Streamlit App (`app.py`) Verification
`app.py` was audited with `streamlit.testing.v1.AppTest` (`0` exceptions, `0` deprecation warnings) and HTTP health probe (`200 ok`), plus verified inference on the 3 quick-test examples:
- **Positive example:** Predicted `Positive` (`2`) with **`95.12%`** confidence (`[0.0108, 0.0381, 0.9512]`).
- **Neutral/Mixed example:** Predicted `Neutral` (`1`) with **`83.18%`** confidence (`[0.1192, 0.8318, 0.0490]`).
- **Negative with Egyptian negation (`"الكتاب مش حلو خالص ومضيعه للوقت، ما انصحش حد يشتريه أبدا."`):** Predicted `Negative` (`0`) with **`97.57%`** confidence (`[0.9757, 0.0168, 0.0075]`).

---

## 8. Limitations & Future Work

1. **Sequence Truncation (`128` tokens):** `10.89%` of reviews exceed `128` words (`P95 = 211`). Fine-tuning with `max_length = 256` or head+tail truncation would preserve late-review sentiment pivots.
2. **Ordinal Nature of Star Ratings:** Treating 1–2, 3, and 4–5 stars as independent nominal classes ignores ordinal distance; exploring ordinal regression or temperature-scaled / square-root class weights ($\sqrt{w_c}$) could refine `Neutral` precision (`0.4310`) without sacrificing recall.
3. **5-Class Fine-Grained Evaluation:** The pipeline already supports `num_classes = 5` via `src/config.py` and `--num_classes 5` in `src/train_transformer.py` as an immediate future experiment.

---

## 9. Defense / Oral Discussion Q&A

**Q1. Why is `Macro-F1` your primary metric instead of `Accuracy`?**  
Because `Neutral` represents only `20.15%` (`290` test samples) compared to ~`40%` each for `Negative` and `Positive`. Accuracy can look high simply by favoring the two larger classes (for instance, `AraBERTv02` gets `0.7095` Accuracy while scoring only `0.3401` F1 on `Neutral`), whereas `Macro-F1` weights all 3 classes equally.

**Q2. Why did `MARBERTv2` outperform `AraBERTv02` (`0.6612` vs `0.6372` unweighted Test Macro-F1)?**  
`AraBERTv02` is pretrained primarily on Modern Standard Arabic news/encyclopedic corpora, whereas `MARBERTv2` is pretrained on both MSA and large-scale Arabic social/dialectal text. LABR book reviews frequently contain Egyptian and colloquial expressions (e.g., `"مش حلو"`, `"بأه"`, `"شوية"`), giving `MARBERTv2` a clear advantage—especially on nuanced `Neutral` reviews (`0.4157` vs `0.3401` F1).

**Q3. Weighted `MARBERTv2` achieved `0.7095` Test Accuracy compared to `0.7158` for unweighted `MARBERTv2`. Why is it still the better model?**  
Balanced class weighting (`Neutral` weight `1.6547` vs `~0.83–0.84`) forces the model to stop under-predicting the minority `Neutral` class. `Neutral` Recall jumped from `0.3828` to `0.5276` (`+14.5%`) and `Neutral` F1 jumped from `0.4157` to `0.4744`, raising both **Test Macro-F1 (`0.6612` $\rightarrow$ `0.6764`)** and **Test Weighted-F1 (`0.7098` $\rightarrow$ `0.7163`)**.

**Q4. How did you guarantee there was zero data leakage?**  
We merged the raw HF splits, cleaned texts, and deduplicated strictly on `clean_text` (`311` duplicates removed) *before* stratified `80/10/10` splitting (`seed=42`), asserted disjoint `clean_text` sets across splits, fit TF-IDF strictly inside `sklearn` `Pipeline` on Train only, and computed `class_weight="balanced"` strictly on Train labels.

**Q5. Why didn't you remove Arabic stopwords or apply stemming?**  
Negation particles (`مش`, `لا`, `لم`, `لن`, `ليس`, `غير`) appear in standard Arabic stopword lists yet reverse sentiment polarity. Stemming removes prefixes/suffixes and distorts subword tokens expected by BERT models. Light normalization removes noise (HTML, URLs, diacritics, tatweel, Alef variants, elongations) while preserving semantic structure.

**Q6. Why are `Macro-F1 ~ 0.68` and `Neutral F1 ~ 0.47` realistic for 3-class LABR?**  
Published LABR benchmarks reporting `85–90%` typically evaluate **binary** sentiment (dropping 3-star reviews altogether). Keeping 3-star `Neutral` reviews introduces genuine boundary overlap with 2-star and 4-star reviews and occasional user rating/text mismatch, as confirmed by our error analysis and the low `5.49%` extreme Neg$\leftrightarrow$Pos confusion rate.

**Q7. Why did you choose `max_length = 128`?**  
Our EDA on all `14,384` cleaned reviews showed a median of `32` words (`39` `MARBERTv2` subword tokens) and `89.11%` full coverage by words (`85.82%` by actual `MARBERTv2` subword tokens). Extending to `256` tokens (`P95 = 256.0`, `95.03%` coverage) doubles attention memory/time on a T4 GPU for only ~`9.2%` additional full-length coverage, making `128` a practical efficiency/coverage trade-off and `256` a clear next step.

**Q8. Why did you avoid normalizing `ة -> ه` or `ى -> ي` and why keep emojis/punctuation?**  
Over-normalizing `ة`/`ه` and `ى`/`ي` collapses distinct Arabic lemmas (`على` vs `علي`) that pretrained Transformer vocabularies (`MARBERTv2` / `AraBERTv02`) already distinguish cleanly. Likewise, `MARBERTv2` was pretrained on social/user text where punctuation and emoticons (e.g., `!!!`, `:)`) carry real sentiment cues.

**Q9. How did you verify that Colab training and local inference match completely?**  
Comparing `data/test_split.csv` generated locally and in Colab showed `100%` row-for-row parity (`1,439` rows, identical `clean_text` and `label`), and re-evaluating the downloaded `saved_model/` locally via `src/evaluate.py` reproduced Colab's exact test `Macro-F1` (`0.6764`) and `Accuracy` (`0.7095`) with `0.0` discrepancy.
