from evaluate import accuracy, report
from llm import PROMPT_VERSION, get_llm_labels
from utils import load_gold, check_gold, DATA_DIR
import anthropic

MODEL = "claude-haiku-5-5"
EVAL_SET = 'gold'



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
    path = DATA_DIR / f"{EVAL_SET}.csv"
    check_gold(path)
    gold = load_gold(path)
    client = anthropic.Anthropic()
    tag = f"{PROMPT_VERSION}_run2"
    results = label_gold_dates(client, gold, MODEL, tag)
    gold = attach_llm_labels(gold, results)
    total_accuracy, high_confidence_accuracy = accuracy(gold, 'llm_label')
    print("Accuracy:")
    print(f"Total Accuracy: {total_accuracy:.1%}")
    print(f"High Confidence Accuracy: {high_confidence_accuracy:.1%}")
    report(gold, set_name=EVAL_SET, pred_col='llm_label', reason_col='llm_reason')
    gold.to_csv(DATA_DIR / f"{EVAL_SET}_predictions_llm_{MODEL}_{tag}.csv", index=False)
