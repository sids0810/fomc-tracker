from utils import get_statement_dates, load_statement, tone_summary, split_sentences, DATA_DIR
from roberta import load_classifier, classify
import pandas as pd
import time
from llm import get_llm_labels
import anthropic

SCORER = 'haiku'
TAG = 'v5_run2'

def score_statement(label_fn, date):
    statement = load_statement(date)
    sentences = split_sentences(statement)
    labels = label_fn(date, sentences) 
    summary = {'date': date, **tone_summary(labels)}
    return summary

def make_roberta_labeler(classifier):
    def roberta_labels(sentences):
        labels, _ = classify(classifier, sentences)
        return labels
    return roberta_labels

def make_llm_labeler(client, model, tag):
    def llm_labels(date,sentences):
        _, labels, _ = get_llm_labels(client, date, model, tag)
        return labels
    return llm_labels

if __name__ == "__main__":
    dates = get_statement_dates()
    tone_data = []
    if SCORER=='roberta':
        classifier = load_classifier()
        label_fn = make_roberta_labeler(classifier)
    elif SCORER=='haiku':
        client = anthropic.Anthropic()
        label_fn = make_llm_labeler(client, 'claude-haiku-5-5', TAG)
    else: 
        raise ValueError(f"Incorrect Scorer: {SCORER} | Expected: haiku or roberta")

    start_time = time.time()
    for i, date in enumerate(dates, start = 1):
        summary = score_statement(label_fn, date)
        tone_data.append(summary)
        print(f"Scored {date} ({i}/{len(dates)})")
    end_time = time.time()
    print(f"It took {end_time - start_time:.1f} seconds to run {SCORER}.")
    tone_df = pd.DataFrame(tone_data)
    tone_df.to_csv(DATA_DIR / f'tone_{SCORER}.csv', index=False)