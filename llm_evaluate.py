from evaluate import accuracy, report
from utils import load_gold, check_gold, load_statement, split_sentences, DATA_DIR
from llm import PROMPT_VERSION, llm_classify
import json
import anthropic

MODEL = "claude-haiku-5-5"
CACHE_DIR = DATA_DIR / "llm_cache"

def get_llm_labels(client, date, model, tag):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"{date}_{model}_{tag}.json"
    if cache_path.exists():
        with open(cache_path, "r", encoding="utf-8") as f:
            cached_response = json.load(f)
        if cached_response['sentences'] != split_sentences(load_statement(date)):
            raise ValueError(f"Outdated cache file. Please delete: {cache_path}")
    else:
        sentences = split_sentences(load_statement(date))
        labels, reasons = llm_classify(client, sentences, model=model)
        cached_response = {'date': date, "model": model, "tag": tag, "sentences": sentences, 'labels': labels, 'reasons': reasons}
        with open(cache_path, "w", encoding="utf-8") as file:
            json.dump(cached_response, file, indent=2)
    return cached_response['sentences'], cached_response['labels'], cached_response['reasons']

def label_gold_dates(client, gold, model, tag):
    dates = list(gold['date'].unique())
    results = {}
    for i, date in enumerate(dates, start=1):
        sentences, labels, reasons = get_llm_labels(client, date, model, tag)
        lookup = dict(zip(sentences, zip(labels, reasons)))
        if len(lookup) != len(sentences):
            raise ValueError(f"{date}: duplicate sentence | found ({len(sentences)} sentences, {len(lookup)} unique)")
        results[date] = lookup
        print(f"labelled {date} ({i}/{len(dates)})")
    return results

def attach_llm_labels(gold, results):
    llm_labels = []
    llm_reasons = []
    for row in gold.itertuples():
        lookup = results[row.date]
        if row.sentence not in lookup:
            raise ValueError(f"date: {row.date} | sentence: {row.sentence[:80]}")
        else:
            label, reason = lookup[row.sentence]
        llm_labels.append(label)
        llm_reasons.append(reason)
    return gold.assign(llm_label=llm_labels, llm_reason=llm_reasons)

if __name__ == "__main__":
    check_gold()
    gold = load_gold()
    client = anthropic.Anthropic()
    tag = f"{PROMPT_VERSION}_run2"
    results = label_gold_dates(client, gold, MODEL, tag)
    gold = attach_llm_labels(gold, results)
    total_accuracy, high_confidence_accuracy = accuracy(gold, 'llm_label')
    print("Accuracy:")
    print(f"Total Accuracy: {total_accuracy:.1%}")
    print(f"High Confidence Accuracy: {high_confidence_accuracy:.1%}")
    report(gold, 'llm_label', reason_col='llm_reason')
    gold.to_csv(DATA_DIR / f"gold_predictions_llm_{tag}.csv", index=False)
