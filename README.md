# ArvyaX ML Internship Assignment

**Team ArvyaX · RevoltronX**
*Theme: From Understanding Humans → To Guiding Them*

---

## Overview

An end-to-end ML system that processes post-immersive-session reflections and contextual signals to:

1. **Understand** the user's emotional state and intensity
2. **Decide** a meaningful next action (what to do + when)
3. **Communicate** uncertainty and supportive guidance

The pipeline handles real-world challenges: noisy text, missing data, conflicting signals, and imperfect labels.

---

## Project Structure

```
ArvyaX/
├── ArvyaX_Notebook1_EDA_Preprocessing.ipynb   # EDA + feature engineering + preprocessing pipeline
├── ArvyaX_Notebook2_RoBERTa_Finetune.ipynb     # RoBERTa text-only model (fine-tuning)
├── ArvyaX_Notebook3_Fusion_Model.ipynb          # Text + metadata fusion model
├── ArvyaX_Notebook4_Decision_Engine.ipynb       # Decision engine (what_to_do / when_to_do)
├── ArvyaX_Notebook5_Ablation_ErrorAnalysis.ipynb # Ablation study + error analysis
├── app_api.py                                    # Flask REST API
├── app_ui.py                                     # Streamlit interactive UI
├── cleanup_notebooks.py                          # Notebook comment cleanup utility
├── requirements.txt                              # Python dependencies
├── data/
│   ├── Sample_arvyax_reflective_dataset.xlsx     # Training set (1200 samples)
│   ├── arvyax_test_inputs_120.xlsx               # Test inputs (120 samples)
│   ├── train_clean.csv                           # Preprocessed training data
│   ├── test_clean.csv                            # Preprocessed test data
│   ├── predictions.csv                           # Final predictions output
│   ├── predictions_extended.csv                  # Extended predictions with details
│   └── ERROR_ANALYSIS.md                         # 10 detailed failure cases
├── artifacts/                                     # Saved models, arrays, plots
│   ├── label_encoder.pkl
│   ├── preprocessor.pkl
│   ├── feature_config.json
│   └── *.png / *.npy                             # Plots and prediction arrays
├── EDGE_PLAN.md                                   # Edge deployment plan
└── README.md                                      # This file
```

---

## Approach

### Feature Engineering (Notebook 1)
- **Text features:** word count, character count, sentiment polarity, subjectivity, lexical diversity
- **Metadata cleaning:** typo correction in `face_emotion_hint` (`tnse_face → tense_face`), missing value imputation (median for numerical, mode for categorical)
- **Encoding:** ordinal encoding for `time_of_day`, one-hot for categorical features
- **Train/val split:** stratified 85/15 on `emotional_state`
- All preprocessing saved via `sklearn` Pipeline + `joblib` for reproducibility

### Model Architecture (Notebooks 2 & 3)
- **Text encoder:** RoBERTa-base (`roberta-base`) fine-tuned on journal text
- **Fusion model:** RoBERTa text embeddings concatenated with metadata features, fed through a classification head (emotional state) + ordinal regression head (intensity)
- **Uncertainty:** MC Dropout — run multiple stochastic forward passes at inference, compute prediction variance as uncertainty signal
- **Training:** AdamW optimizer, linear warmup + cosine schedule, class-weighted cross-entropy loss

### Intensity Prediction
Treated as **ordinal regression** (not standard classification or pure regression) since intensity is on a 1–5 ordered scale but the gaps between levels are not necessarily uniform. The ordinal head uses cumulative threshold logits.

### Decision Engine (Notebook 4)
Rule-based system using:
- `predicted_state` → activity recommendations (e.g., overwhelmed → box_breathing)
- `intensity`, `stress_level`, `energy_level` → urgency signals
- `time_of_day` → timing preferences (e.g., night → tonight)

Activities: `box_breathing`, `journaling`, `grounding`, `deep_work`, `yoga`, `sound_therapy`, `light_planning`, `rest`, `movement`, `pause`

Timing: `now`, `within_15_min`, `later_today`, `tonight`, `tomorrow_morning`

### Uncertainty Modeling (Notebooks 2, 3, 5)
- **Confidence score:** mean softmax probability from MC Dropout (10 forward passes)
- **Uncertain flag:** `1` if confidence < 0.60, else `0`
- Short texts (≤ 3 words) automatically flagged as uncertain

---

## Setup Instructions

### Prerequisites
- Python 3.9+
- pip
- (Optional) Google Colab account for GPU-based notebook execution

### Install Dependencies
```bash
pip install -r requirements.txt
```

### Run Notebooks (on Colab)
1. Upload the `data/` folder contents to Google Drive under `MyDrive/ArvyaX/data/`
2. Open each notebook in Colab and run cells sequentially (Notebook 1 → 2 → 3 → 4 → 5)
3. Artifacts and predictions will be saved to Drive

### Run the Local API
```bash
python app_api.py
```
The Flask API starts at `http://localhost:5000`.

**Endpoints:**
| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Health check |
| `/predict` | POST | Full pipeline: text + metadata → prediction + recommendation |
| `/decide` | POST | Decision-only: state + signals → activity + timing |

**Example request:**
```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "journal_text": "The ocean session helped calm my racing thoughts.",
    "stress_level": 4,
    "energy_level": 2,
    "time_of_day": "evening"
  }'
```

### Run the Streamlit UI
```bash
# Start Flask API first (in a separate terminal)
python app_api.py

# Then start the UI
streamlit run app_ui.py
```

---

## Evaluation Results

| Metric | Text-Only Model | Fusion Model (Text + Metadata) |
|---|---|---|
| Val Accuracy | ~60% | ~66% |
| Val F1-macro | ~0.58 | ~0.67 |

- **Most confused pairs:** calm↔focused, neutral↔focused, overwhelmed↔restless
- **Short text error rate:** ~3× higher than longer texts
- **Intensity prediction:** ordinal regression clusters near mid-range (3); intensity diversity in training data is limited

See `ERROR_ANALYSIS.md` for 10 detailed failure cases with diagnoses and proposed fixes.

---

## Key Constraints
- **No hosted LLMs** (OpenAI, Gemini, Claude APIs) — all models run locally
- RoBERTa-base selected for strong text understanding within local compute constraints
- Decision engine is rule-based (not ML-driven) for interpretability and auditability

---

## Files Delivered
1. ✅ **Code** — 5 notebooks + Flask API + Streamlit UI
2. ✅ **predictions.csv** — 120 test predictions with all required columns
3. ✅ **README.md** — this file
4. ✅ **ERROR_ANALYSIS.md** — 10 failure cases with insights
5. ✅ **EDGE_PLAN.md** — edge deployment strategy
