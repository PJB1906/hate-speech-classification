# Hate Speech vs. Offensive Language Classifier

An NLP text classification study and interactive application that distinguishes between **hate speech**, **offensive language**, and **neutral language** using classical machine learning baselines (TF-IDF + Logistic Regression, Linear SVM) and fine-tuned transformer architectures (**DistilBERT**).

> **Content warning:** the dataset and some examples contain slurs and other offensive language.

---

##  Motivation & Problem Statement

Automated content moderation systems frequently conflate **hate speech** (language targeting protected groups based on race, religion, gender, etc.) with generic **offensive/profane language** (crude language without targeted discriminatory intent). 

Conflating these two categories leads to critical issues:
- **Over-censorship**: Legitimate colloquial expressions and non-targeted profanity get flagged and removed.
- **Under-detection**: Covert or non-profane hate speech slips through keyword-based filters.

This project empirically benchmarks classical ML models against fine-tuned transformers on a three-class formulation to evaluate classification boundaries and analyze minority class detection performance.

---

##  Dataset

The project uses the benchmark **Davidson et al. (2017)** dataset (*"Automated Hate Speech Detection and the Problem of Offensive Language"*), consisting of **24,783** tweets annotated by crowd-sourced workers into three categories:

| Class ID | Class Label | Count | Percentage |
| :---: | :--- | :---: | :---: |
| `0` | **Hate Speech** | 1,430 | ~5.8% |
| `1` | **Offensive Language** | 19,190 | ~77.4% |
| `2` | **Neither** (Neutral) | 4,163 | ~16.8% |

---

##  Performance & Results

Evaluated on an **80/20 stratified test split** (4,957 samples):

| Model | Overall Accuracy | Hate Speech F1 | Offensive Language F1 | Neither F1 | Macro F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** (TF-IDF, balanced) | 87.5% | 0.45 | 0.92 | 0.86 | 0.74 |
| **Linear SVM** (TF-IDF, balanced) | 89.7% | 0.42 | 0.94 | 0.86 | 0.74 |
| **DistilBERT** (Fine-tuned, 3 epochs) | **91.8%** | **0.45** | **0.95** | **0.90** | **0.77** |

### Hate speech is mostly missed

Overall accuracy is driven by the large offensive class. On the 286 hate-speech tweets in the
test set, recall (the share actually caught) is:

| Model | Hate speech precision | Hate speech recall |
| :--- | :---: | :---: |
| Logistic Regression | 0.36 | 0.58 |
| Linear SVM | 0.44 | 0.40 |
| DistilBERT | 0.54 | 0.38 |

The best model by accuracy misses about 62% of hate speech, so none of these is suitable for
moderation without human review.

### Confusion Matrices

| Logistic Regression | Linear SVM | DistilBERT |
| :---: | :---: | :---: |
| <img src="results/confusion_matrix_logistic_regression.png" width="260"/> | <img src="results/confusion_matrix_linear_svc.png" width="260"/> | <img src="results/confusion_matrix_distilbert.png" width="260"/> |

---

##  Interactive Web Interface (Streamlit)

A minimalist dark-themed Streamlit interface for live text classification and probability breakdown.

<p align="center">
  <img src="results/screenshots/app_hate_speech_example.jpg" width="550" alt="Hate Speech Example"/>
</p>

### Minimal-Pair Sensitivity Demonstration
The model distinguishes between neutral phrasing and profane language on minimal pairs:

| Neutral Phrasing (`neither` - 94%) | Profanity Added (`offensive language` - 99%) |
| :---: | :---: |
| <img src="results/screenshots/app_neither_minimal_pair.png" width="380"/> | <img src="results/screenshots/app_offensive_minimal_pair.png" width="380"/> |

---

##  Project Structure

```text
├── data/
│   └── labeled_data.csv        # Davidson et al. annotated dataset
├── results/
│   ├── confusion_matrix_*.png  # Model confusion matrices
│   ├── metrics.json            # Baseline evaluation metrics
│   ├── metrics_bert.json       # DistilBERT evaluation metrics
│   └── screenshots/            # App screenshots & minimal pair evaluations
├── src/
│   ├── app.py                  # Streamlit classification web application
│   ├── preprocess.py           # Text cleaning and data loader utilities
│   ├── train.py                # Baseline training pipeline (TF-IDF + LR/SVM)
│   └── train_bert.py           # DistilBERT fine-tuning pipeline
├── .gitignore
├── requirements.txt
└── README.md
```

---

##  Getting Started

### 1. Installation

Clone the repository and install the dependencies:

```bash
git clone https://github.com/PJB1906/hate-speech-classification.git
cd hate-speech-classification
pip install -r requirements.txt
```

### 2. Run the Streamlit Application

```bash
streamlit run src/app.py
```

*The app needs model weights in `results/distilbert_model/`. They are not included in this repository, so run step 3 (DistilBERT) first.*

### 3. Training Models

**Train Classical Baselines (TF-IDF + Logistic Regression & Linear SVM):**
```bash
python src/train.py
```

**Fine-tune DistilBERT:**
```bash
python src/train_bert.py
```

---

##  References

- **Davidson, T., Warmsley, D., Macy, M., & Weber, I. (2017).** *Automated Hate Speech Detection and the Problem of Offensive Language.* Proceedings of the 11th International AAAI Conference on Web and Social Media (ICWSM).
- **Sanh, V., Debut, L., Chaumond, J., & Wolf, T. (2019).** *DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter.* arXiv:1910.01108.
