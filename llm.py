import json
from utils import LABELS, load_statement, split_sentences, DATA_DIR

CACHE_DIR = DATA_DIR / "llm_cache"

LABEL_SCHEMA = {
    "type": "object",                       # the outer { }
    "properties": {
        "labels": {                         # it has one field, "labels"...
            "type": "array",                # ...which is a list [ ]
            "items": {                      # each item in the list is:
                "type": "object",           #   a { }
                "properties": {             #   with these three fields:
                    "index":  {"type": "integer"},
                    "reason": {"type": "string"},
                    "label":  {"type": "string",
                               "enum": ["hawkish", "dovish", "neutral"]},  # only these 3 values allowed
                },
                "required": ["index", "reason", "label"],   # all three must appear 
                "additionalProperties": False,              # and no other fields
            },
        },
    },
    "required": ["labels"],                 # the outer object must have "labels"
    "additionalProperties": False,          # and nothing else
}
PROMPT_VERSION = "v5"
SYSTEM_PROMPT = """You are the head of rates strategy at a bulge-bracket sales and trading desk. Your job is to read FOMC policy statements and judge what each sentence signals about the direction of the Federal Reserve's next interest rate move.

TASK
You will receive one FOMC statement, already split into a numbered list of sentences. Label every sentence as exactly one of: "hawkish", "dovish", or "neutral". Return exactly one entry per sentence, using the same index numbers you were given. Do not skip, merge, split, or reorder sentences.

LABEL DEFINITIONS
- hawkish: the sentence points toward higher rates, or toward keeping policy tighter for longer.
- dovish: the sentence points toward lower rates, or toward easier policy.
- neutral: the sentence carries no directional signal about rates.

The label reflects what the sentence signals about the Fed's next rate move. It does not reflect how markets might react. Label each sentence by its own content. A sentence can point the opposite way from the overall statement.

RULES
1. Boilerplate, procedure, and plain data dependence are neutral. This includes the Committee's standing statement of its goals, any restatement of its commitment to those goals (for example, being "strongly committed to supporting maximum employment and returning inflation to its 2 percent objective"), generic commitments to monitor incoming information, two-sided readiness to adjust policy, and lists of voting members.
2. Rate decisions: a decision to raise rates, or guidance that further increases are likely, is hawkish. A decision to lower rates, or guidance that cuts are likely, is dovish. Holding rates steady is neutral unless the sentence adds a directional bias.
3. Dissents are judged relative to the Committee's decision in the same statement. A member who wanted a larger hike, or a smaller cut, or no cut, is hawkish. A member who wanted a smaller hike, no hike, or a larger cut, is dovish.
4. Balance sheet: starting or continuing to reduce securities holdings (quantitative tightening) leans hawkish. Slowing the pace of reduction, ending it, or buying securities leans dovish. Purely technical reserve-management language with no stated policy intent is neutral.
5. Descriptions of the economy: strong or expanding activity, a strong or tight labor market, and elevated or rising inflation lean hawkish. Slowing activity, a softening labor market, and easing or declining inflation lean dovish. This applies to plain factual descriptions too: a sentence describing economic conditions is not neutral just because it is descriptive, and it is not boilerplate under rule 1.
6. Progress toward the inflation goal: further progress, or greater confidence that inflation is returning to 2 percent, is dovish. A lack of further progress is hawkish.
7. Risk balance: risks to the employment and inflation goals moving into better balance, or being roughly in balance, after a period of tightening, is dovish.
8. Mixed sentences: when a sentence contains signals in both directions, choose the signal that matters most for the next policy decision.
9. Use context only to interpret a sentence that is unclear on its own, such as a dissent. Do not change a sentence's label because of the statement's overall direction or the rate decision it accompanies.

OUTPUT FORMAT
For each sentence, write the reason first, then the label that follows from it. The label must agree with the reason.

Return only a JSON object in exactly this shape, with no other text before or after it:
{"labels": [{"index": 1, "reason": "short explanation", "label": "neutral"}, {"index": 2, "reason": "short explanation", "label": "hawkish"}]}

Each "reason" must be one short sentence. Each "label" must be one of "hawkish", "dovish", or "neutral", in lowercase."""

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

def llm_classify(client, sentences, model="claude-haiku-5-5"):

    indexed_sentences = []
    for i, s in enumerate(sentences, start=1):
        line = f"{i}. {s}"
        indexed_sentences.append(line)
    indexed_sentences = "\n".join(indexed_sentences)

    response = client.messages.create(
        model=model,
        max_tokens=10000,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": indexed_sentences}],
        cache_control={"type": "ephemeral"},
        output_config={
            "format": {
            "type": "json_schema",
            "schema": LABEL_SCHEMA,
            }
        }
    )

    if response.stop_reason != "end_turn":
        raise ValueError(f"Response Interrupted: {response.stop_reason}")
    text_block = next((block for block in response.content if block.type == 'text'),None)
    if text_block is None:
        raise ValueError("No text block returned")

    print(f"Caching Analytics:")
    print(f"input_tokens: {response.usage.input_tokens}")
    print(f"cache_creation_input_tokens: {response.usage.cache_creation_input_tokens}")
    print(f"cache_read_input_tokens: {response.usage.cache_read_input_tokens}")

    json_output = text_block.text
    try:
        parsed_output = json.loads(json_output)
    except json.JSONDecodeError as e:
        raise ValueError(f"Could not parse model output. Raw text was: {json_output}") from e

    sentence_labels = parsed_output["labels"]
    labels = []
    reasons = []
    for entry in sentence_labels:
        pred_label = entry['label'].strip().lower()
        if pred_label not in LABELS:
            raise ValueError(f"Index {entry['index']}: unexpected label {entry['label']!r}")
        labels.append(pred_label)
        reasons.append(entry['reason'])

    if len(sentence_labels) != len(sentences):
        raise ValueError(f"Expected {len(sentences)} labels, got {len(sentence_labels)}")
    indexes = [l['index'] for l in sentence_labels]
    if indexes != list(range(1, len(sentences)+1)):
        raise ValueError(f"Some indexes are missing, got {indexes}")
    return labels, reasons