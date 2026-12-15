# FOMC Statement Tracker

A Python pipeline that scrapes Federal Reserve FOMC policy statements, tracks how their wording changes from meeting to meeting, and scores each statement's tone as hawkish or dovish.

I built it as a learning project: to get hands-on with web scraping, text processing, NLP models and LLM APIs, applied to a problem I care about from the rates desk, which is reading the Fed.

---

## What it does

| Stage | Script | What happens | Output |
|---|---|---|---|
| 1. Scrape | `scrape.py` | Finds every statement link on the Fed's FOMC calendar page and downloads each page once (cached on disk) | `data/raw/YYYY-MM-DD.html` |
| 2. Clean | `scrape.py` | Extracts the statement text, normalizes look-alike characters, and classifies each release by its title (policy statement or other release) | `data/clean/YYYY-MM-DD.txt`, `data/index.csv` |
| 3. Diff | `diff.py` | Compares consecutive statements: a two-level redline (sentence matching, then word-level diffs) and a "share of statement changed" score | `data/change.csv` |
| 4. Chart | `plot.py` | Bar chart of how much each statement changed, with key events labelled | `charts/fomc_change.png` |
| 5. Evaluate | `evaluate.py` | Tests a tone model against a hand-labelled gold set of sentences | `data/gold_predictions.csv` |
| 6. Score | `score.py` | Labels every sentence of every statement and rolls them up into statement-level tone scores | `data/tone_roberta.csv` |

Current coverage: all FOMC releases on the Fed's main calendar page, **January 2021 to December 2026**.

---

## How the tone score works

Each sentence is labelled **hawkish**, **dovish** or **neutral**, meaning what it signals about the direction of the Fed's next rate move (not how markets might react). Each statement then gets two scores:

- **Average tone** = (hawkish − dovish) ÷ all sentences. It runs from −1 to +1 and reflects both direction and how much of the statement is directional.
- **Net tone** = (hawkish − dovish) ÷ (hawkish + dovish). It ignores neutral boilerplate, so it isn't diluted by vote lists or standard language. It's left empty when a statement has no directional sentences.

Two labelling approaches are implemented:

1. **FOMC-RoBERTa** (`roberta.py`): a pretrained hawkish/dovish/neutral classifier from the "Trillion Dollar Words" paper (citation below). It labels one sentence at a time.
2. **Claude via the Anthropic API** (`llm.py`): labels a whole statement at once, using a written rulebook in the system prompt. Seeing the full statement means it can read context, for example judging a dissent relative to the Committee's decision.

---

## Results so far

**Statement changes (Stage 3).** The change score lines up with the Fed's real turning points:

| Meeting | Share changed | What happened |
|---|---|---|
| 2022-03-16 | 46% | Liftoff: first hike of the cycle |
| 2024-01-31 | 36% | Tightening bias dropped |
| 2026-06-17 | 89% | Statement format rewritten under Chair Warsh |
| 2026-09-16 | 36% | 25bp hike, 12-0 vote |

The latest meeting (2026-12-09, another hike) changed 21% from October.

**FOMC-RoBERTa on my gold set (30 hand-labelled sentences):**

- 67% accuracy overall, and only 65% on the sentences I labelled with high confidence, so it does no better on clear-cut sentences than on ambiguous ones
- 43% accuracy on dovish sentences (3 of 7), its weakest label
- 5 of its 10 errors point the opposite way (hawkish read as dovish, or the reverse), which flips a sentence's contribution to the tone score
- The errors are systematic, not random. The model:
  - reads "further progress toward 2 percent" (dovish) as hawkish, and "lack of further progress" (hawkish) as dovish
  - gets balance sheet language backwards ("reducing holdings" read as dovish)
  - can't judge dissents, since it never sees the decision they disagree with
  - changed several confident predictions when only the capitalization of the input changed
- Because the errors lean one way, they don't cancel out when averaged.

**FOMC-RoBERTa statement tones (`tone_roberta.csv`, 49 statements, about 3 minutes on a CPU).** Checked against what the Fed actually did:

- **Tracks:** strongly dovish in early 2021 (−0.53 avg tone), hawkish through every 2022–2023 hike (+0.29 to +0.41), dovish for the September–December 2025 cuts (−0.20 to −0.25), and hawkish for the 2026 hikes (+0.40).
- **Misses the 2024 easing cycle:** the January 2024 pivot scored *more* hawkish than December 2023 (+0.27 vs +0.18), and the three 2024 cuts scored +0.07, 0.00 and 0.00. That's the same weakness the gold set exposed: easing language ("further progress", "better balance") isn't recognized.
- Warsh-era statements have only 8–11 sentences (14–22 before), so each sentence moves average tone more. Net tone is the fairer comparison across the June 2026 format change.

**Claude on the gold set (prompt v5).** Same 30 sentences, same metrics:

| | FOMC-RoBERTa | Claude Haiku 5.5 | Claude Sonnet 5.5 |
|---|---|---|---|
| Overall accuracy | 66.7% | 90.0–93.3% (3 runs) | 93.3% |
| High-confidence accuracy | 65.0% | 95–100% | 95.0% |
| Dovish accuracy | 43% | 86–100% | 100% |
| Opposite-direction errors | 5 | 0 | 0 |

- **No opposite-direction errors.** Claude never read a hawkish sentence as dovish or the reverse, so its mistakes can soften a statement's tone but never flip its direction.
- **Consistent:** across repeated Haiku runs, 29 of 30 labels were identical. The one sentence that flipped ("financial conditions remain accommodative") is a borderline case the rules don't clearly cover, so accuracy is reported as a range rather than the best run.
- **The remaining misses are about definitions, not reading ability.** They're sentences I had marked low-confidence myself (reserve-management purchases, plain data dependence) or that fall between rules (a *steady* labor market: strong, or neutral?).
- **Haiku vs Sonnet:** indistinguishable on this set (a one-sentence difference, within run-to-run noise), and Sonnet costs about 20 times as much, so Haiku is the default unless the holdout set shows otherwise.
- **The score is flattered.** Several prompt rules were written from what this gold set taught me, so a holdout set of new sentences is needed for a fair number.

On a single statement (2024-09-18, a 50bp cut), Claude labels every one of RoBERTa's problem sentences correctly, including reading Bowman's dissent as hawkish because she wanted a *smaller* cut: avg tone −0.07 and net tone −0.14 (dovish), against RoBERTa's +0.07 / +0.14 (hawkish).

**How the prompt got there (five versions):**
- **v2:** a "use context" rule let the model label sentences by the statement's overall direction, so context was limited to unclear sentences only.
- **v3:** a borderline sentence ("strongly committed to... returning inflation to its 2 percent objective") flipped between neutral and hawkish across runs, so the boilerplate rule was made explicit.
- **v4:** one run gave Bowman's dissent the label "dovish" while its own reason said "hawkish". The fix was asking for the reason *before* the label, so the label follows from the reasoning. Factual economic descriptions were also confirmed to count.
- **v5:** Sonnet once returned invalid JSON (a stray quote). The API's structured outputs now enforce a JSON schema, so the reply always parses and labels are limited to the three allowed values. Haiku's labels were unchanged by the switch.

---

## Project structure

```
fomc-tracker/
├── utils.py        # shared paths, constants and helpers (loading, sentence splitting, normalization, tone summary, gold set)
├── scrape.py       # Stages 1-2: links → raw HTML → clean text → index.csv
├── diff.py         # Stage 3: redline and change.csv
├── plot.py         # Stage 4: change chart
├── roberta.py      # FOMC-RoBERTa loading and classification
├── llm.py          # Claude prompt, prompt version and classification with output validation
├── evaluate.py     # gold-set evaluation, reusable for any model (runs FOMC-RoBERTa)
├── llm_evaluate.py # Claude on the gold set, with cached responses per date, model and prompt version
├── score.py        # statement-level tone scores
├── test_api.py     # quick single-statement check of the Claude labeller
├── data/
│   ├── raw/        # cached HTML, exactly as downloaded
│   ├── clean/      # extracted statement text
│   ├── index.csv   # one row per release: date, title, is_statement, length
│   ├── change.csv  # meeting-to-meeting change scores
│   ├── events.csv  # hand-written chart labels
│   └── gold.csv    # hand-labelled test sentences with rationales and confidence
└── charts/
```

---

## Setup

Requires Python 3.13. Commands are for Windows PowerShell.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -c "import nltk; nltk.download('punkt_tab')"
```

**FOMC-RoBERTa** is a gated model on Hugging Face. Accept its terms on the model page, create a read token, then log in:

```powershell
python -c "from huggingface_hub import login; login()"
```

**Claude** needs an Anthropic API key, which is billed separately from a Claude subscription. Store it as an environment variable, never in code:

```powershell
setx ANTHROPIC_API_KEY "your-key"
```

Open a new terminal afterwards so the variable is picked up.

## Running

```powershell
python scrape.py      # download new statements, rebuild clean text and index
python diff.py        # rebuild change.csv
python plot.py        # redraw the change chart
python evaluate.py    # test FOMC-RoBERTa on the gold set
python score.py       # tone scores for every statement
```

Downloads are cached, so rerunning `scrape.py` only fetches new meetings.

---

## Design decisions

- **Keep raw data untouched.** Raw HTML is saved byte-for-byte, and all cleaning happens in a separate step. When a cleaning rule changes, everything reruns from disk in seconds without hitting the Fed's server again.
- **Classify releases by title, not by content.** Not every FOMC release is a policy statement (the August 2025 framework update, for example). Non-statements are flagged in `index.csv`, not silently dropped.
- **One normalization function for everything.** Statement text and gold sentences go through the same `normalize_text`, so they can't drift apart.
- **Fail loudly.** Missing pages, unparseable model output, wrong label counts and unknown labels all raise errors with details, instead of being skipped quietly.
- **Test the measurement before trusting it.** The gold set came before scoring, and its rationales became the rules in the Claude prompt.
- **Models are interchangeable.** `score_statement` takes a labelling function, so the same scoring and evaluation code works with either model.

## Limitations

- **Small gold set.** 30 sentences gives noisy accuracy estimates, especially per label (only 7 dovish examples, so the 43% dovish accuracy is a rough figure).
- **The gold set flatters the Claude prompt.** Several prompt rules were written from the gold set's errors, so a separate holdout set of new sentences is needed for a fair score.
- **LLM output varies between runs.** On the gold set, 1 of 30 labels flipped between runs. Responses are cached, so a scored run is reproducible, but a rerun with fresh calls can differ slightly on borderline sentences.
- **Every sentence counts equally.** The rate decision is the most important sentence but weighs the same as boilerplate.
- **Coverage starts in 2021.** The 2010-2020 archive pages use a different layout and haven't been added yet.

## Next steps

- [x] Claude gold-set evaluation, with a run-to-run consistency check
- [x] Haiku vs Sonnet comparison on the gold set
- [ ] More dovish gold sentences (only 7 so far)
- [ ] Holdout test set of new, unseen sentences
- [ ] Haiku vs Sonnet on the holdout set, with token costs
- [ ] Score all statements with the chosen model, and plot tone over time
- [ ] Event study: does statement tone move the 2-year Treasury yield on announcement day?
- [ ] Add the 2010-2020 archive
- [ ] Extend to minutes, press conferences and speeches

---

## Learning journey

I started this knowing Python, Pandas and NumPy, but nothing about web scraping or NLP. The rule for the project was to learn by building: work out each step myself, with an AI tutor explaining concepts, setting tasks and reviewing my code rather than writing it for me.

What I learned along the way, roughly in order:

- **Environment setup:** virtual environments, Visual Studio's interpreter selection, and Windows execution policies and Application Control blocks on compiled packages
- **Web scraping:** HTML structure, choosing stable anchors (`id` over layout classes), regex link matching, `urljoin`, and polite, cached downloading
- **Text encoding:** a real UTF-8 vs Latin-1 bug where `requests` guessed the wrong encoding, fixed by saving raw bytes, and normalizing look-alike characters so diffs don't flag invisible differences
- **Diffing:** `difflib` sequence matching, why word-level diffs produce false matches on short words, and a two-level sentence-then-word design with confidence bands
- **Data validation:** reading summary statistics to catch problems, and why a chart that silently drops data is as bad as a script that drops files
- **Evaluation:** building a gold set, label definitions, confidence ratings, class imbalance, confusion matrices, and the difference between random and systematic errors
- **Pretrained models:** Hugging Face pipelines, tokenizers, label maps and batching
- **LLM APIs:** the Messages API, thinking blocks and stop reasons, writing a rulebook prompt, structured outputs with a JSON schema, validation, prompt caching, prompt versioning, response caching, and measuring non-determinism across runs
- **Code structure:** refactoring into shared modules, functions that measure without side effects, passing functions as arguments, and keeping secrets out of code

The most useful lesson was methodological: **define what "correct" means and measure against it before trusting any model.** The gold set is what showed that a model with high confidence scores was still systematically wrong on the sentences that matter most.

---

## Data and licenses

- **FOMC statements** are published by the Board of Governors of the Federal Reserve System at federalreserve.gov.
- **FOMC-RoBERTa** is released under CC BY-NC 4.0 (non-commercial use with attribution).

## Citation

This project uses the FOMC-RoBERTa model from:

```bibtex
@inproceedings{shah-etal-2023-trillion,
    title = "Trillion Dollar Words: A New Financial Dataset, Task {\&} Market Analysis",
    author = "Shah, Agam  and
      Paturi, Suvan  and
      Chava, Sudheer",
    booktitle = "Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)",
    month = jul,
    year = "2023",
    address = "Toronto, Canada",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2023.acl-long.368",
    doi = "10.18653/v1/2023.acl-long.368",
    pages = "6664--6679",
}
```

Model: [gtfintechlab/FOMC-RoBERTa](https://huggingface.co/gtfintechlab/FOMC-RoBERTa) on Hugging Face.