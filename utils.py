import pandas as pd
from pathlib import Path
import nltk
import re
import numpy as np

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
CLEAN_DIR = DATA_DIR / "clean"
CHARTS_DIR = BASE_DIR / "charts"

LABELS = {"hawkish", "dovish", "neutral"}

# Normalize look-alike characters so diffs and classifiers don't treat
# them as real wording changes:
#   U+00A0 (non-breaking space)  -> regular space
#   U+2011 (non-breaking hyphen) -> regular hyphen
#   U+2013 (en dash) -> regular hyphen
NORMALIZATION_TABLE = str.maketrans({0x00A0: " ", 0x2011: "-", 0x2013: "-"})

def update_nltk():
    nltk.download("punkt_tab")

def normalize_text(text):
    translated = text.translate(NORMALIZATION_TABLE)
    cleaned = " ".join(translated.split())
    return cleaned

def load_gold(path = DATA_DIR/"gold.csv"):
    gold = pd.read_csv(path)
    gold['date'] = pd.to_datetime(gold['date'])
    gold['date'] = gold['date'].dt.strftime('%Y-%m-%d')
    gold['label'] = gold['label'].str.strip().str.lower()
    gold['sentence'] = gold['sentence'].apply(normalize_text)
    gold['confidence'] = gold['confidence'].str.strip().str.lower()
    gold['rationale'] = gold['rationale'].str.strip()
    gold['low_reason'] = gold['low_reason'].fillna("")
    gold['low_reason'] = gold['low_reason'].str.strip()
    return gold

def check_gold(path=DATA_DIR / "gold.csv"):
    gold = load_gold(path)
    dates = list(gold['date'])
    sentences = list(gold['sentence'])
    failures = []
    for i in range(len(dates)):
        statement = load_statement(dates[i])
        statement_sentences = split_sentences(statement)
        if sentences[i] not in statement_sentences:
            failures.append((dates[i], sentences[i][:60]))
    if failures == []:
        print(f"Success: {len(gold)}/{len(gold)} {path.stem} sentences found")
    else:
        raise ValueError(f"Following dates failed: {failures}")

def tone_summary(labels):
    if labels == []:
        raise ValueError("Labels list is empty")
    n_dovish = labels.count("dovish")
    n_hawkish = labels.count("hawkish")
    n_neutral = labels.count("neutral")
    n_sentences = len(labels)
    avg_tone = (n_hawkish - n_dovish) / n_sentences
    if n_hawkish+n_dovish != 0:
        net_tone = (n_hawkish - n_dovish) / (n_hawkish + n_dovish)
    else:
        net_tone = np.nan
    summary = {"n_dovish":n_dovish, "n_hawkish":n_hawkish, "n_neutral":n_neutral, "n_sentences":n_sentences, "avg_tone":avg_tone, "net_tone":net_tone}
    return summary

def get_statement_dates():
    index = pd.read_csv(DATA_DIR / "index.csv")
    statements = index[index["is_statement"] == True]
    statements = statements.sort_values("date")
    dates = list(statements['date'])
    return dates

def load_statement(date):
    file_path = CLEAN_DIR / f"{date}.txt"
    statement = file_path.read_text(encoding="utf-8")
    return statement

def split_sentences(statement):
    sentences = []
    paragraphs = re.split(r"\r?\n", statement)
    paragraphs = [p for p in paragraphs if p.strip()]
    for p in paragraphs:
        sentences.extend(nltk.sent_tokenize(p))
    return sentences