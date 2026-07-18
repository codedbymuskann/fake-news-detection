# Project: Fake News Detection using Machine Learning
### (IBM Project Submission)

## 1. Problem Statement
Build a machine learning system that classifies a given news article or headline as **REAL** or **FAKE**. The system should take raw text as input, clean/preprocess it, convert it into numerical features, and use a trained classifier to predict the label with a confidence score.

## 2. Objective
- Detect misinformation automatically using NLP + ML.
- Provide a simple web interface where a user can paste a news article/headline and get an instant prediction.
- Keep the solution lightweight, explainable, and fast to train (no deep learning required).

## 3. Dataset
- **Source:** Kaggle "Fake and Real News Dataset" (files: `Fake.csv`, `True.csv`)
- **Columns used:** `title`, `text`, `label` (0 = Fake, 1 = Real)
- Combine both CSVs, add a `label` column, shuffle, and split into train/test (80/20).

## 4. Tech Stack
| Layer | Technology |
|---|---|
| Language | Python 3.10+ |
| Data handling | pandas, numpy |
| NLP / Feature extraction | scikit-learn (TF-IDF Vectorizer), nltk (stopwords, optional stemming) |
| Model | Logistic Regression (baseline) or PassiveAggressiveClassifier |
| Model persistence | joblib / pickle |
| Web UI | Streamlit |
| Version control | Git |

## 5. System Architecture (Layered)
```
fake-news-detector/
│
├── data/                     # raw & processed datasets
│   ├── Fake.csv
│   ├── True.csv
│   └── processed_data.csv
│
├── src/                      # core logic layer
│   ├── preprocess.py         # text cleaning functions
│   ├── train.py              # trains model, saves to /models
│   └── predict.py            # loads model, returns prediction
│
├── models/                   # persisted trained artifacts
│   ├── model.pkl
│   └── vectorizer.pkl
│
├── app/
│   └── app.py                # Streamlit UI
│
├── requirements.txt
└── README.md
```

## 6. Functional Requirements
1. **Data Preprocessing**
   - Lowercase text, remove punctuation/URLs/numbers, remove stopwords.
2. **Feature Extraction**
   - TF-IDF vectorization (max_features=5000, ngram_range=(1,2)).
3. **Model Training**
   - Train/test split (80/20), train Logistic Regression, evaluate with accuracy, precision, recall, F1, confusion matrix.
   - Target accuracy: ≥ 90% (typically easily achieved on this dataset).
4. **Prediction Module**
   - Function `predict_news(text) -> (label, confidence)`.
5. **User Interface**
   - Text box for input, "Check News" button, displays REAL/FAKE with confidence %.

## 7. Non-Functional Requirements
- Prediction latency < 1 second.
- Code split cleanly into layers (data / logic / presentation) — no business logic inside the UI file.
- Reproducible: running `train.py` once regenerates `model.pkl` and `vectorizer.pkl`.

## 8. Deliverables
- Trained model + vectorizer files
- Source code (preprocessing, training, prediction, UI)
- README with setup/run instructions
- (Optional) short report/slide with accuracy metrics and confusion matrix screenshot

## 9. Evaluation Metrics to Report
- Accuracy, Precision, Recall, F1-score
- Confusion Matrix
- Sample predictions (2-3 real headlines, 2-3 fake ones)

---

## AI Prompt Version (copy-paste this to any AI assistant if you need code regenerated/extended)

> Build a Python machine learning project for **Fake News Detection**. Use pandas to load and merge Fake.csv and True.csv (columns: title, text, label), clean the text (lowercase, remove punctuation/URLs/stopwords), vectorize with TF-IDF (max_features=5000, ngram_range=(1,2)), train a Logistic Regression classifier with an 80/20 train-test split, and print accuracy, precision, recall, F1-score, and a confusion matrix. Save the trained model and vectorizer using joblib. Then build a Streamlit app where a user pastes a news headline/article into a text box, clicks "Check News", and the app loads the saved model + vectorizer to predict whether the news is REAL or FAKE, showing a confidence percentage. Structure the code into separate files: `src/preprocess.py` (cleaning functions), `src/train.py` (training script), `src/predict.py` (prediction function), and `app/app.py` (Streamlit UI). Keep the code simple, well-commented, and beginner-friendly.
