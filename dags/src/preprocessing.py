# Data cleaning pipeline extracted directly from the BERT notebook.

import re
import string

import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)

STATUS_MAP = {"Normal": 0, "Negative": 1, "Very Negative": 2, "Suicidal": 3}
SEED = 42

_stop_words = set(stopwords.words("english"))
_tmp = list(filter(lambda x: x.endswith(("'t", "'nt")), stopwords.words("english"))) + ["can't"]
_negate_aux = (
    list(map(lambda x: x.replace("'", ""), _tmp)) + list(map(lambda x: x[:-2], _tmp))
)


def clean_text(text: str) -> str:
    """Exact replica of the notebook's clean_text function."""
    text = str(text)
    text = text.lower()
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = text.replace("'", "")
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = " ".join(["not" if w in _negate_aux else w for w in text.split()])
    text = " ".join([w for w in text.split() if w not in _stop_words or w == "not"])
    text = re.sub(r"\d+", "", text)
    lemmatizer = WordNetLemmatizer()
    text = " ".join([lemmatizer.lemmatize(w) for w in text.split()])
    return text


def cleaning_pipeline(df: pd.DataFrame) -> pd.DataFrame:
    """Exact replica of the notebook's cleaning_pipeline function."""
    df = df.copy()
    if "Unique_ID" in df.columns:
        df = df.drop("Unique_ID", axis=1)
    df["status"] = df["status"].astype(str).str.strip()
    df["status_id"] = df["status"].map(STATUS_MAP)
    df = df.dropna(subset=["status_id"])
    df["status_id"] = df["status_id"].astype(int)
    df = df.drop("status", axis=1)
    df["text"] = df["text"].apply(clean_text)
    return df
