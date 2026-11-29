# AI-Talent-Acquisition-System 

An AI-powered resume screening system that evaluates resumes against job descriptions, classifies candidate suitability, ranks candidates, and provides explainability for predictions.

## Overview

Recruitment teams often receive a large number of resumes for a single job opening. Manually reviewing each application can be time-consuming, while traditional keyword-based screening systems may fail to identify candidates whose experience is relevant but expressed using different terminology.

This project aims to automate resume screening using Natural Language Processing (NLP) and Machine Learning techniques. It combines TF-IDF and Sentence-BERT (SBERT) representations to evaluate the relevance of resumes against job descriptions.

The system classifies candidates into three categories:

- Good Fit
- Potential Fit
- No Fit

It also provides candidate ranking and SHAP-based explanations to improve the transparency of model predictions.

## Key Features

- Resume and job description processing.
- Text preprocessing and normalization.
- TF-IDF-based keyword representation.
- SBERT-based semantic representation.
- Candidate suitability classification.
- Candidate ranking using a weighted scoring approach.
- SHAP-based model explainability.
- Interactive Streamlit application.

## Technology Stack

| Category             | Technologies                               |
| -------------------- | ------------------------------------------ |
| Programming Language | Python                                     |
| Frontend             | Streamlit                                  |
| Machine Learning     | Logistic Regression,Random Forest ,XGBoost |
| NLP                  | TF-IDF, Sentence-BERT                      |
| Explainable AI       | SHAP                                       |
| Data Processing      | Pandas, NumPy                              |

## System Workflow

1. **Input:** Upload resumes and provide a job description.
2. **Preprocessing:** Clean and normalize resume and job description text.
3. **Feature Extraction:** Generate TF-IDF features and SBERT embeddings.
4. **Semantic Matching:** Calculate semantic similarity between resumes and job descriptions.
5. **Classification:** Apply trained machine learning models to classify candidate suitability.
6. **Ranking:** Calculate candidate scores using semantic similarity, keyword similarity and confidence.
7. **Explainability:** Use SHAP to identify features influencing XGBoost predictions.
8. **Output:** Display candidate classifications, ranking results and explanations through the Streamlit interface.

## Dataset Description

Initially, the system used only the publicly available Hugging Face resume–job description dataset. During development, synthetic resume–job description records were subsequently incorporated to increase the dataset size and improve the representation of the three candidate suitability categories.

The final combined dataset contains **20,199 records**, comprising 7,999 retained Hugging Face records and 12,200 synthetic records.

Each record contains a resume, a job description, and a fit label:

- Good Fit
- Potential Fit
- No Fit

## Feature Extraction

### TF-IDF

TF-IDF converts resume and job description text into numerical vectors based on word and phrase importance. It helps capture explicit keyword overlap between candidate resumes and job requirements.

### Sentence-BERT (SBERT)

The pretrained `all-MiniLM-L6-v2` model generates 384-dimensional embeddings for resumes and job descriptions. These embeddings capture semantic information beyond exact keyword matching.

### Combined Feature Representation

The combined feature vector consists of:

- 5,000 resume TF-IDF features.
- 5,000 job description TF-IDF features.
- 384 resume SBERT embedding dimensions.
- 384 job description SBERT embedding dimensions.
- 1 SBERT cosine similarity feature.

**Total: 10,769 features.**

## Machine Learning Models

Three classification algorithms were evaluated:

- **Logistic Regression:** Used as a baseline classification model.
- **Random Forest:** An ensemble learning algorithm that combines multiple decision trees.
- **XGBoost:** A gradient boosting algorithm that builds successive trees to improve predictions.

XGBoost was selected based on its overall performance in the experiments.

### Model Evaluation

| Metric            | Result |
| ----------------- | -----: |
| Accuracy          | 79.63% |
| Macro F1-score    | 78.32% |
| Weighted F1-score | 79.37% |

## Candidate Ranking

Candidates are ranked using a weighted scoring formula:

[
\text{Final Score} =
0.55 \times \text{BERT Similarity} 

+ 0.30 \times \text{TF-IDF Cosine Similarity}
+ 0.15 \times \text{Confidence}
  ]

The formula combines semantic relevance, keyword similarity and confidence to calculate the final candidate ranking score.

## Explainable AI

SHAP (SHapley Additive exPlanations) is used to explain predictions made by the trained XGBoost classifier.

The explainability module:

- Calculates feature contributions for an individual prediction.
- Identifies features with positive contributions.
- Identifies features with negative contributions.
- Helps understand the factors influencing the predicted candidate category.

SHAP explanations apply to the XGBoost classification output and do not directly explain the separate candidate ranking formula.

## Project Structure

```text
AI-Talent-Acquisition-System/
│
├── app/
│   ├── 01_data_loader.py
│   ├── 02_preprocessing.py
│   ├── 02_preprocessing_combined.py
│   ├── 03_feature_extraction.py
│   ├── 03_feature_extraction_combined.py
│   ├── 04_semantic_matching.py
│   ├── 04_semantic_matching_combined.py
│   ├── 05_training.py
│   ├── 05_training_combined.py
│   ├── 06_evaluate_combined_sources.py
│   ├── 06_ranking.py
│   ├── 07_skill_gap.py
│   ├── 08_explainability.py
│   ├── app.py
│   ├── file_reader.py
│   └── fix_features.py
│
├── data/
│   ├── combined/
│   │   ├── combined_resume_jd_dataset.csv
│   │   ├── combined_train.csv
│   │   └── combined_test.csv
│   ├── X_train.npz
│   ├── X_test.npz
│   ├── train_resume_embeddings.npy
│   ├── train_jd_embeddings.npy
│   ├── test_resume_embeddings.npy
│   ├── test_jd_embeddings.npy
│   └── ...
│
├── models/
│   ├── bert_model.pkl
│   ├── best_model.pkl
│   ├── label_encoder.pkl
│   └── tfidf_vectorizer.pkl
│
├── notebooks/
│   ├── 01_load_dataset.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_features.ipynb
│   ├── 04_sentence_bert.ipynb
│   ├── 05_training.ipynb
│   └── 06_ranking.ipynb
│
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

## Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/nmit-1NT23CS130/AI-Talent-Acquisition-System.git
cd AI-Talent-Acquisition-System
```

### 2. Switch to the development branch

```bash
git checkout dev
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the application

```bash
streamlit run app/app.py
```

## Future Enhancements

- Improve generalization using more representative real-world datasets.
- Conduct ranking-weight sensitivity analysis.
- Improve classification performance for the Potential Fit category.
- Incorporate more comprehensive soft-skill evaluation.
- Explore fairness and bias evaluation techniques.
- Deploy the application online.

## Repository Information

- **GitHub Repository:** [https://github.com/nmit-1NT23CS130/AI-Talent-Acquisition-System/](https://github.com/nmit-1NT23CS130/AI-Talent-Acquisition-System/)
- **Owner:** `nmit-1NT23CS130`
- **Development Branch:** `dev`
