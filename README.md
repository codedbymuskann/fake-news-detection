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

## Notes
- Model: TF-IDF + Logistic Regression (fast to train, no GPU needed).
- Typically achieves 90%+ accuracy on this dataset.
- See `PROJECT_REQUIREMENTS.md` for full requirements doc / AI prompt.
