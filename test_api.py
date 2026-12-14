import anthropic
from utils import load_statement, split_sentences, tone_summary
from llm import llm_classify

def print_results(sentences, labels, reasons):
    for s, label, reason in zip(sentences, labels, reasons):
        print(s)
        print(label)
        print(reason)
        print("_________________________________________________________________________________________")

    summary = tone_summary(labels)
    print(f"No. of dovish sentences: {summary['n_dovish']}")
    print(f"No. of hawkish sentences: {summary['n_hawkish']}")
    print(f"No. of neutral sentences: {summary['n_neutral']}")
    print(f"Total no. of sentences: {summary['n_sentences']}")
    print(f"Average tone: {summary['avg_tone']:+.2f}")
    print(f"Net tone: {summary['net_tone']:+.2f}")

if __name__ == "__main__":
    client = anthropic.Anthropic()
    statement = load_statement("2024-09-18")
    sentences = split_sentences(statement)
    labels, reasons = llm_classify(client, sentences)
    print_results(sentences, labels, reasons)
