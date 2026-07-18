"""
preprocess.py
Simple text cleaning utilities for the Fake News Detection project.
"""

import re
import string

try:
    import nltk
    from nltk.corpus import stopwords
    nltk.download('stopwords', quiet=True)
    STOPWORDS = set(stopwords.words('english'))
except Exception:
    # Fallback minimal stopword list if nltk/data isn't available
    STOPWORDS = {
        "the", "is", "in", "and", "to", "of", "a", "for", "on", "with",
        "as", "at", "by", "an", "be", "this", "that", "it", "from", "was"
    }


def clean_text(text: str) -> str:
    """
    Cleans a single piece of text:
    - lowercases
    - removes URLs
    - removes punctuation and numbers
    - removes stopwords
    """
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)          # remove URLs
    text = re.sub(r'\d+', ' ', text)                              # remove numbers
    text = text.translate(str.maketrans('', '', string.punctuation))  # remove punctuation
    text = re.sub(r'\s+', ' ', text).strip()                     # remove extra whitespace

    words = [w for w in text.split() if w not in STOPWORDS]
    return " ".join(words)


def clean_dataframe(df, text_column="text"):
    """
    Applies clean_text() to a dataframe column and returns the dataframe
    with a new 'clean_text' column.
    """
    df["clean_text"] = df[text_column].apply(clean_text)
    return df
