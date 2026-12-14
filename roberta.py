from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification, AutoConfig

LABEL_MAP = {'LABEL_0':'dovish', 'LABEL_1': 'hawkish', 'LABEL_2': 'neutral'}
MODEL_NAME = "gtfintechlab/FOMC-RoBERTa"

def load_classifier():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, do_basic_tokenize=True)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=3)
    config = AutoConfig.from_pretrained(MODEL_NAME)
    classifier = pipeline('text-classification', model=model, tokenizer=tokenizer, config=config, device=-1, framework="pt")
    return classifier

def classify(classifier, sentences):
    results = classifier(sentences, batch_size=32, truncation="only_first")
    labels = []
    scores = []
    for result in results:
        result_label = result['label']
        result_score = result['score']
        translated_label = LABEL_MAP[result_label]
        labels.append(translated_label)
        scores.append(result_score)
    return labels, scores
