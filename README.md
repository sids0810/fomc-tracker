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
| 4. Chart | `plot.py` | Bar chart of how much each statement changed, and a line chart of each model's tone over time, with key events labelled | `charts/fomc_change.png`, `charts/fomc_tone.png` |
| 5. Evaluate | `evaluate.py`, `llm_evaluate.py` | Tests FOMC-RoBERTa and Claude against hand-labelled sentences: the gold set, and a separate, randomly drawn holdout set | `data/{set}_predictions*.csv` |
| 6. Score | `score.py` | Labels every sentence of every statement and rolls them up into statement-level tone scores | `data/tone_roberta.csv`, `data/tone_haiku.csv` |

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
- **Haiku vs Sonnet:** indistinguishable on this set (a one-sentence difference, within run-to-run noise), and Sonnet costs about 20 times as much, so Haiku is the default.
- **The score is flattered.** Several prompt rules were written from what this gold set taught me, which is why the holdout set below exists.
- The Haiku run used for the tone scores (`v5_run2`) scores 93.3% overall and 100% high-confidence on gold. Its two misses are both sentences I marked low-confidence: reserve-management purchases (read as dovish) and "the accumulation of more information…" (read as plain data dependence).

**Holdout set (15 new sentences).** To get a fair number, the holdout sentences were drawn at random from sentences the prompt was never tuned on:

- **Pool:** all 48 policy statements (750 sentences), minus gold sentences, exact repeats and standard vote lines ("Voting for…", "…approved the following statement…"), leaving 207 unique sentences. Dissents were kept because they carry direction. The vote-line rule was set before the final draw.
- **Draw:** a stratified random sample of 3 sentences from each of five rate eras (2021 zero rates, 2022–23 hikes, 2024 cuts, 2025 cuts, 2026 Warsh era), using a fixed random seed. Sampling by era keeps the set from being mostly boilerplate or skipping a cycle, and random selection means neither I nor the tutor picked sentences that would be easy (or hard) to label.
- I labelled all 15 (12 high confidence, 3 low) before running any model.

| | FOMC-RoBERTa | Claude Haiku 5.5 |
|---|---|---|
| Holdout accuracy | 80.0% (12/15) | 100% (15/15) |
| Holdout high-confidence accuracy | 83.3% (10/12) | 100% (12/12) |
| Opposite-direction errors | 3 | 0 |
| **Gold + holdout combined (45 sentences)** | **71.1% (32/45)** | **95.6% (43/45)** |
| **Combined opposite-direction errors** | **8** | **0** |

- **RoBERTa's three misses are all balance-sheet sentences** (starting QT, the taper, late-taper purchases), the same weakness the gold set showed, and all three are direction flips. Its higher holdout score reflects an easier draw, not a better model: each sentence is worth 6.7 points.
- **Haiku's 15/15 shows the prompt rules carry over to new sentences**, but with only 15 sentences, a perfect score is consistent with a true accuracy anywhere from about 80% up.
- **Haiku's most important result is the last row:** across 45 sentences it never flipped a sentence's direction. RoBERTa did 8 times.

**Statement tones over time (`tone_roberta.csv`, `tone_haiku.csv`, 48 statements each).** Average tone for both models:

![Average tone per statement, RoBERTa vs Claude Haiku](charts/fomc_tone.png)

- **Both track the big cycle:** strongly dovish in early 2021 (both −0.53), hawkish through the 2022–23 hikes (RoBERTa +0.29 to +0.41, Haiku +0.22 to +0.59), dovish for the September–December 2025 cuts (both about −0.20), and hawkish for the 2026 hikes. The two lines are closely correlated overall (0.92).
- **They disagree in direction at only 4 meetings**, and two of those are the 2024 easing cycle, the one stretch RoBERTa misses:

| Meeting | RoBERTa avg tone | Haiku avg tone |
|---|---|---|
| 2024-07-31 (signal before the first cut) | +0.24 | −0.18 |
| 2024-09-18 (50bp cut) | +0.07 | −0.07 |
| 2024-11-07 (25bp cut) | 0.00 | −0.14 |
| 2024-12-18 (25bp cut) | 0.00 | −0.07 |

  Haiku scores July 2024 as the most dovish statement of the year, one meeting *before* the first cut, when "further progress" and risks to the employment goal entered the statement. RoBERTa doesn't recognize that easing language, the same weakness the gold set exposed.
- **December 2023 vs January 2024.** Both models score December 2023 as more dovish than January 2024 (RoBERTa +0.18 vs +0.27, Haiku −0.06 vs +0.20). I first counted this as a RoBERTa miss, because January 2024 is where the tightening bias was formally dropped (and where the statement changed most, so it stays marked on the charts). But the statement text supports the models: December 2023 added "economic activity has slowed" and "inflation has eased", and softened the tightening bias, while January 2024 added that the Committee did not expect it would be appropriate to cut until it had greater confidence on inflation. The event study will be the referee: which of the two days moved the 2-year yield more?
- **2022-01-26 shows the cost of equal weighting.** Haiku scores this meeting slightly dovish (−0.05) even though it said a hike would "soon be appropriate" (liftoff came 7 weeks later). Each sentence label is defensible under the rules, but the one forward-guidance sentence counts the same as the last taper-era purchase sentences and two virus-risk sentences, which outvote it 6 dovish to 5 hawkish.
- **Use average tone for Haiku, not net tone.** Haiku rarely labels anything against the statement's direction, so its net tone sits at exactly ±1.0 for 14 of 48 statements and can't separate them. Average tone still varies.
- Warsh-era statements have only 8–11 sentences (14–22 before), so each sentence moves average tone more.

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
├── plot.py          # Stage 4: change chart and tone chart
├── roberta.py       # FOMC-RoBERTa loading and classification
├── llm.py           # Claude prompt, JSON schema, classification with output validation, and the response cache
├── evaluate.py      # evaluation metrics and report, reusable for any model (runs FOMC-RoBERTa)
├── llm_evaluate.py  # Claude on the gold or holdout set
├── score.py         # statement-level tone scores for either model
├── test_api.py      # quick single-statement check of the Claude labeller
├── data/
│   ├── raw/                # cached HTML, exactly as downloaded
│   ├── clean/              # extracted statement text
│   ├── llm_cache/          # Claude responses per date, model and prompt version (not committed)
│   ├── index.csv           # one row per release: date, title, is_statement, length
│   ├── change.csv          # meeting-to-meeting change scores
│   ├── events.csv          # hand-written chart labels
│   ├── gold.csv            # 30 hand-labelled sentences with rationales and confidence
│   ├── holdout.csv         # 15 randomly drawn sentences, labelled the same way
│   ├── *_predictions*.csv  # model labels next to mine, per set and model
│   ├── tone_roberta.csv    # statement tone scores, FOMC-RoBERTa
│   └── tone_haiku.csv      # statement tone scores, Claude Haiku
└── charts/
    ├── fomc_change.png
    └── fomc_tone.png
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
python scrape.py        # download new statements, rebuild clean text and index
python diff.py          # rebuild change.csv
python evaluate.py      # test FOMC-RoBERTa on a labelled set
python llm_evaluate.py  # test Claude on a labelled set
python score.py         # tone scores for every statement
python plot.py          # redraw the change and tone charts
```

Settings are constants at the top of each script: `EVAL_SET` (`"gold"` or `"holdout"`) in the two evaluation scripts, and `SCORER` (`"roberta"` or `"haiku"`) in `score.py`. Input and output file names are built from these, so switching sets or models is a one-line change.

Downloads and Claude responses are cached, so rerunning only fetches new meetings or calls the API for statements it hasn't labelled yet.

---

## Design decisions

- **Keep raw data untouched.** Raw HTML is saved byte-for-byte, and all cleaning happens in a separate step. When a cleaning rule changes, everything reruns from disk in seconds without hitting the Fed's server again.
- **Classify releases by title, not by content.** Not every FOMC release is a policy statement (the August 2025 framework update, for example). Non-statements are flagged in `index.csv`, not silently dropped.
- **One normalization function for everything.** Statement text and gold sentences go through the same `normalize_text`, so they can't drift apart.
- **Fail loudly.** Missing pages, unparseable model output, wrong label counts and unknown labels all raise errors with details, instead of being skipped quietly.
- **Test the measurement before trusting it.** The gold set came before scoring, and its rationales became the rules in the Claude prompt.
- **Models are interchangeable.** Every labeller takes the same inputs, `(date, sentences)`, so `score_statement` works with either model. RoBERTa ignores the date. Claude needs it to find its cached response.
- **Test on data nobody chose.** Holdout sentences are drawn by a seeded random sample with written rules, decided before the draw, so the test set isn't tilted toward easy (or hard) sentences.

## Limitations

- **Small test sets.** 30 gold and 15 holdout sentences give noisy accuracy estimates, especially per label. One holdout sentence is worth 6.7 points.
- **The gold set flatters the Claude prompt.** Several prompt rules were written from the gold set's errors. The holdout set is the fairer test.
- **The holdout set isn't fully independent.** Before I locked my holdout labels, my AI tutor (also a Claude model) reviewed them, and I changed one label and some confidence ratings to match my own gold-set rules. Next time, labels should be locked before anyone reviews them.
- **One procedural sentence got through the vote-line rule.** An alternate-member line ("…voted as an alternate member…") doesn't start with "Voting for", so it was drawn. I kept it rather than changing the rule after seeing the draw.
- **LLM output varies between runs.** On the gold set, 1 of 30 labels flipped between runs. Responses are cached, so a scored run is reproducible, but a rerun with fresh calls can differ slightly on borderline sentences.
- **Every sentence counts equally.** The most important sentence weighs the same as boilerplate or a backward-looking description. 2022-01-26 is the clearest case (see above).
- **Haiku's net tone saturates** at ±1.0 for 14 of 48 statements, so average tone is the measure to use for Haiku.
- **Coverage starts in 2021.** The 2010-2020 archive pages use a different layout and haven't been added yet.

## Next steps

- [x] Claude gold-set evaluation, with a run-to-run consistency check
- [x] Haiku vs Sonnet comparison on the gold set
- [x] Holdout test set of new, unseen sentences
- [x] Score all statements with the chosen model, and plot tone over time
- [ ] Event study: does statement tone move the 2-year Treasury yield on announcement day? It should also settle December 2023 vs January 2024.
- [ ] Sentence weighting: test whether weighting forward guidance and decisions more, or scoring only policy sentences, explains yield moves better than equal weights
- [ ] Haiku vs Sonnet on the holdout set, with token costs
- [ ] More dovish gold sentences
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
- **Test design:** why a holdout set is needed when rules were tuned on the gold set, stratified random sampling with a fixed seed, deciding rules *before* seeing the draw, and how small samples limit what a perfect score can prove
- **Pretrained models:** Hugging Face pipelines, tokenizers, label maps and batching
- **LLM APIs:** the Messages API, thinking blocks and stop reasons, writing a rulebook prompt, structured outputs with a JSON schema, validation, prompt caching, prompt versioning, response caching, and measuring non-determinism across runs
- **Code structure:** refactoring into shared modules, functions that measure without side effects, passing functions as arguments, factory functions with a common interface, driving file names from one setting, keyword arguments to avoid silent mix-ups, and keeping secrets out of code
- **pandas details:** comparisons work row by row, so checks need `.equals()` or `.all()` to give one answer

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