from utils import get_statement_dates, load_statement, tone_summary, split_sentences, DATA_DIR
from roberta import load_classifier, classify
import pandas as pd
import time

def score_statement(label_fn, date):
    statement = load_statement(date)
    sentences = split_sentences(statement)
    labels = label_fn(sentences) 
    summary = {'date': date, **tone_summary(labels)}
    return summary

def make_roberta_labeler(classifier):
    def roberta_labels(sentences):
        labels, scores = classify(classifier, sentences)
        return labels
    return roberta_labels

if __name__ == "__main__":
    classifier = load_classifier()
    dates = get_statement_dates()
    tone_data = []
    label_fn = make_roberta_labeler(classifier)
    start_time = time.time()
    for i, date in enumerate(dates, start = 1):
        summary = score_statement(label_fn, date)
        tone_data.append(summary)
        print(f"Scored {date} ({i}/{len(dates)})")
    end_time = time.time()
    print(f"It took {end_time - start_time:.1f} seconds to run the model.")
    tone_df = pd.DataFrame(tone_data)
    tone_df.to_csv(DATA_DIR / 'tone_roberta.csv', index=False)