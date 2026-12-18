import pandas as pd
from utils import load_gold, check_gold, DATA_DIR
from roberta import load_classifier, classify

EVAL_SET = 'holdout'

def accuracy(gold, pred_col):
    matches = (gold['label'] == gold[pred_col])
    total_accuracy = matches.mean()
    high_confidence_accuracy = matches[gold['confidence']=='high'].mean()
    return total_accuracy, high_confidence_accuracy

def report(gold, pred_col, set_name, score_col = None, reason_col = None):
    print(f"=== Results of {pred_col} for {set_name} ===")
    confusion_matrix = pd.crosstab(gold['label'],gold[pred_col])
    print("Confusion Matrix:")
    print(confusion_matrix)
    matches = (gold['label'] == gold[pred_col])
    accuracy_by_label = matches.groupby(gold['label']).mean()
    print("Accuracy by Label:")
    print(accuracy_by_label)
    print(f"{(~matches).sum()} disagreements out of {len(gold)}")
    print(f"The model labeled {((gold["label"] == "hawkish") & (gold[pred_col] == "dovish")).sum()} hawkish sentences as dovish")
    print(f"The model labeled {((gold["label"] == "dovish") & (gold[pred_col] == "hawkish")).sum()} dovish sentences as hawkish")
    for row in gold[~matches].sort_values('confidence').itertuples():
        pred_label = getattr(row, pred_col)
        print(f"Date: {row.date}")
        print(f"Sentence: {row.sentence[:80]}")
        print(f"My Label: {row.label}")
        print(f"My label Confidence: {row.confidence}")
        print(f"Model's prediction: {pred_label}")
        if score_col is not None:
            score = getattr(row, score_col)
            print(f"Model Score: {score:.1%}")
        if reason_col is not None:
            reason = getattr(row, reason_col)
            print(f"Model Reason: {reason}")
        print("------------------------------------------------------------------------------------")
   
if __name__ == "__main__":
    path = DATA_DIR / f"{EVAL_SET}.csv"
    check_gold(path)
    gold = load_gold(path)
    classifier = load_classifier()
    labels, scores = classify(classifier, list(gold["sentence"]))
    gold["roberta_label"] = labels
    gold["roberta_score"] = scores
    total_accuracy, high_confidence_accuracy = accuracy(gold, "roberta_label")
    print(f"Overall Accuracy: {total_accuracy:.1%}")
    print(f"High Confidence Accuracy: {high_confidence_accuracy:.1%}")
    report(gold, set_name=EVAL_SET, pred_col="roberta_label", score_col="roberta_score")
    gold.to_csv(DATA_DIR / f"{EVAL_SET}_predictions.csv", index=False)