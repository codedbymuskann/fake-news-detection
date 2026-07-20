# Fake News Detection using Machine Learning

## Setup

1. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

2. Download the dataset:
   - Get **"Fake and Real News Dataset"** from Kaggle:
     https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset
   - Place `Fake.csv` and `True.csv` inside the `data/` folder.

3. Train the model:
   ```
   cd src
   python train.py
   ```
   This prints accuracy/precision/recall/F1 and saves `model.pkl` and
   `vectorizer.pkl` into the `models/` folder.

4. Run the web app:
   ```
   streamlit run app/app.py
   ```
   Open the local URL Streamlit gives you, paste in a headline/article,
   and click "Check News".

## Project Structure
```
fake-news-detector/
├── data/               # Fake.csv, True.csv go here
├── src/
│   ├── preprocess.py   # text cleaning
│   ├── train.py        # trains + saves model
│   └── predict.py      # loads model, makes predictions
├── models/              # saved model.pkl, vectorizer.pkl (generated)
├── app/
│   └── app.py           # Streamlit UI
├── requirements.txt
└── README.md
```

## Model & Approach
- **Features:** TF-IDF vectorization (max_features=5000, ngram_range=(1,2))
- **Classifier:** Logistic Regression
- **Preprocessing:** lowercasing, URL removal, punctuation/number removal, stopword removal

## Results
Achieved on an 80/20 train-test split:

| Metric | Score |
|---|---|
| Accuracy | 99.22% |
| Precision | 98.89% |
| Recall | 99.49% |
| F1-score | 99.19% |

Confusion Matrix:
```
[[4648   48]
 [  22 4262]]
```

## Demo Screenshots
<img width="883" height="754" alt="Screenshot 2026-07-19 010538" src="https://github.com/user-attachments/assets/4a83c8fa-b9e1-4d93-87be-ef2484071ddf" />
<img width="960" height="760" alt="Screenshot 2026-07-19 011034" src="https://github.com/user-attachments/assets/07662776-149e-469f-89be-52ffce13ea0b" />
## Limitations
- The dataset's "Real" articles are almost entirely Reuters wire stories, which follow a
  distinctive format (e.g. `WASHINGTON (Reuters) - ...`). The model partly relies on this
  structural pattern rather than content alone, so plain sentences without that format
  (even if factually true) can be misclassified as Fake.
- The dataset is dominated by 2016–2017 US political news, so the model performs best on
  political content and may be less reliable on out-of-domain topics (e.g. science, sports).
- Very short inputs (a few words) give the model little signal, leading to lower-confidence,
  less reliable predictions compared to full headlines or article text.

## Notes
- See `PROJECT_REQUIREMENTS.md` for the full requirements doc / AI prompt used to build this.
