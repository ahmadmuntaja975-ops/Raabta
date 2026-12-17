# Raabta | When should a Roman Urdu review go to a human?

**Ahmad Muntaja Zubair · Logic Fast AI internship · Variant B**

The classifier suggests a support queue. On 84 held-out texts it routed 38, got 33 right and sent 46 to review. **Five mistakes still passed the confidence check.** Use this prototype to study triage with a human operator. It is too early to route live tickets automatically.

## Interactive classifier

Open index.html after extracting the entire archive. No install or local server is needed for the browser demo. Try Original, Misspelled, Uncertain and Mixed, or type your own message. The Evaluation filters change the test slice and matrix method. Expand any failure to replay it. The browser runs the trained weights locally and sends no messages to a server.

For GitHub Pages, put index.html, app.js, style.css, model.js, report.txt and the rest of the extracted project at the root of the published branch. Keep the results folder intact. Upload the files themselves, not the ZIP or an enclosing folder. The page uses relative paths.

## Reproduce the experiment

Extract the ZIP and open a terminal in the folder containing this file. Tested with Python 3.12.16. Package installation needs internet unless the dependencies are cached. Training requires no external data, API or GPU.

~~~sh
python -m pip install -r requirements.txt
python run.py
python run.py "samajh nahi aa raha"
~~~

Training also exports model.js with the fitted vocabulary, IDF, coefficients, intercepts, threshold and dashboard data. Optional verification with Node.js using **node check.cjs** compares JavaScript decisions and scores with the Python test outputs. All 84 decisions matched within a score tolerance of 0.000001.

The last command retrains and prints REVIEW for the example. The script regenerates all seven CSV reports in [results](results/). To rebuild the included reviews.csv from originals.txt and the spelling dictionary, run python generate.py before training. The report below describes the included dataset and settings.

## 1 · Data audit before modelling

I used an AI-assisted synthetic dataset written for this exercise. There are no customer records. The 120 original messages have one assigned topic each, with no independent second annotation. There are 30 originals per queue. Labels follow the problem that needs attention. If praise is followed by a complaint, the complaint takes priority.

| Queue | What belongs here | Originals |
|---|---|---:|
| Billing | Payments, discounts, charges, refunds | 30 |
| Delivery | Dispatch, courier, tracking, arrival | 30 |
| Product | Condition, wrong item, size, functionality | 30 |
| Support | Staff conduct, contact, unanswered requests | 30 |

The median original contains six words and the range is four to nine. All 360 texts are nonempty and unique after lowercasing and trimming. Short reviews often omit the subject. “do dafa ghar pe koi nahi aya” implies a missed visit, but never mentions a courier. “rider ne extra paise maange” mentions a rider while disputing a charge. English terms like tracking and wallet occur inside Urdu sentences. A sentiment label would miss which team should respond.

**Spelling experiment.** Each original has two deterministic rewrites using the token map in generate.py. The alternate form includes common transliterations such as nahi → nai. The noisy form includes abbreviations, repeated characters and numerals such as nahi → nhi and acha → a6a. These are controlled perturbations. Roman Urdu has legitimate spelling alternatives, so “misspelled” below is an operational label for both rewrites. Replacing many tokens at once may exaggerate real noise. The exact acha / achha / a6a trio occurs outside the test families. A separate [post-evaluation demonstration](results/demo.csv) holds all other words fixed and sends all three versions to review.

## 2 · Split, baseline and uncertainty

Seed 42 shuffles original IDs separately within each topic. Every spelling of one message stays in its family. The script checks this and only passes text to the pipeline.

| Split | Families per topic | Families | Texts used | Purpose |
|---|---:|---:|---:|---|
| Training | 18 | 72 | 144 | Original + alternate only |
| Validation | 5 | 20 | 60 | Select confidence threshold |
| Test | 7 | 28 | 84 | Final evaluation across all three forms |

The 72 noisy training rows remain unused so the most aggressive transformation is unseen during fitting. The dictionary generates examples only. It is never used to correct predictions. The paired test rows share meaning, so the evidence comes from just **28 independent source messages**. A balanced sample also makes the baseline easier to beat than a skewed live queue might.

1. Fit a most-frequent baseline first. All four classes tie, so the implementation chooses Billing.
2. Fit word-boundary character TF-IDF (3–5 characters, sublinear term frequency) and logistic regression (C = 6) on the same training rows. Short fragments can survive spelling changes. The vectorizer learns its vocabulary and IDF exclusively from training.
3. Use the highest model probability as a ranking score. On validation, choose the lowest threshold from 0.30 to 0.95 in 0.05 steps with at least 90% accuracy on at least 12 accepted rows. This maximizes coverage under those trial constraints. If none qualifies, review everything. At 0.45, 17/21 were right. At **0.50**, 11/12 were right, so that threshold was frozen. See [validation sweep](results/validation.csv).

Scores are uncalibrated. The validation target rested on only 12 decisions and did not carry over to test.

## 3 · Held-out results

Accuracy for the baseline and unrestricted model counts every text. Coverage is the fraction accepted for automatic routing. Routed accuracy counts only accepted texts. The misspelled row combines the next two spelling groups and should not be counted twice.

| Slice | Texts | Baseline | Unrestricted | Coverage | Routed accuracy | Review |
|---|---:|---:|---:|---:|---:|---:|
| All | 84 | 25.00% | 66.67% | 45.24% | 33/38 (86.84%) | 46 |
| Original | 28 | 25.00% | 67.86% | 50.00% | 12/14 (85.71%) | 14 |
| Misspelled | 56 | 25.00% | 66.07% | 42.86% | 21/24 (87.50%) | 32 |
| Alternate | 28 | 25.00% | 75.00% | 46.43% | 12/13 (92.31%) | 15 |
| Noisy | 28 | 25.00% | 57.14% | 39.29% | 9/11 (81.82%) | 17 |

The combined spelling result hides a 10.71 percentage point drop from originals to heavy noise (three fewer correct decisions out of 28). Abstention intercepted 23 of 28 wrong predictions, but also referred 23 correct ones. Only 33/84 texts were correctly routed without help. Unrestricted macro F1 was 0.661 versus 0.100 for the baseline.

### Per-class results and confusion matrix

Each row has 21 ground-truth texts. Columns B, D, P and S count unrestricted predictions. Precision and recall also use unrestricted predictions. The last column shows how many the threshold withheld.

| Actual | B | D | P | S | Precision | Recall | Review |
|---|---:|---:|---:|---:|---:|---:|---:|
| Billing | 19 | 1 | 0 | 1 | 73.08% | 90.48% | 13 |
| Delivery | 3 | 11 | 4 | 3 | 47.83% | 52.38% | 13 |
| Product | 1 | 9 | 10 | 1 | 71.43% | 47.62% | 11 |
| Support | 3 | 2 | 0 | 16 | 76.19% | 76.19% | 9 |

Product → Delivery accounts for nine mistakes. Reviewers should inspect this boundary first. [Summary](results/summary.csv), [class metrics](results/per_class.csv) and [matrices](results/confusion.csv) cover every method and slice. Selective precision and recall condition on accepted rows. Undefined class metrics are recorded as zero. The selective matrix includes REVIEW explicitly.

## 4 · Five observed test failures

These are actual model errors on synthetic reviews. The nearest training texts by cosine similarity provide clues, not causal explanations. See [all predictions](results/predictions.csv) and [all errors](results/errors.csv).

| Family and text | Truth → top guess | Score and action | Likely explanation and follow-up |
|---|---|---|---|
| D04 · trkng number kaammmmmm nhi kr rhaa | Delivery → Product | 0.584 routed | The tracking cue shrank to trkng. The nearest training example describes a broken button using the same failure phrase. Add tracking failures paired with device faults. |
| D22 · support ne kaha tha aaj ghar aa jayega | Delivery → Billing | 0.425 review | The closest example starts with the same support promise but ends in a refund. Add contrasting arrival and repayment promises. |
| D24 · do dafa ghar pe koi nahi aya | Delivery → Support | 0.559 routed | The ending resembles an unanswered complaint. There is no explicit courier. Ask who was expected before routing. |
| P21 · delivery jaldi hui magar phone kharab hai | Product → Delivery | 0.691 routed | Delivery praise dominates the defect after magar. Collect paired reviews reversing which clause contains the complaint. |
| P28 · order mein neela manga tha kala mila | Product → Delivery | 0.399 review | Order overlaps shipping queries. The colour mismatch requires comparing requested and received items. Add wrong-colour and wrong-size pairs. |

All five wrong automatic decisions come from three families, D04 noisy, D24 original and noisy, and P21 original and alternate. D04 is especially concerning because stronger noise moved a wrong guess above the threshold.

## 5 · Model card and operating decision

**Intended use.** A support agent can use the proposed queue for a short Roman Urdu shopping review. This model does not determine sentiment, authorize refunds, close tickets or send customer replies.

**Human review.** The code returns REVIEW below 0.50. During a pilot, agents should verify every suggestion. Always escalate disputed payments, multiple unresolved issues, unsupported languages, missing context and unfamiliar topics regardless of score. These additional checks are operator instructions. The classifier cannot reliably detect those cases itself.

**Limitations.** Four closed classes can force unrelated messages into a known queue. Synthetic vocabulary, a single labelling convention, shared spelling rules and a tiny validation sample limit generalization. The model can ignore negation or the second clause. No claims are made about real customers, dialect fairness or Urdu script.

**Next decision.** Keep automatic routing off. Collect consented, de-identified tickets with natural typos, regional variants, mixed scripts and out-of-scope messages. Have two agents label difficult cases and resolve disagreements. Split by customer or thread and reserve a later time period for evaluation. Calibrate on separate data. Agree on tolerable misroutes and staffing capacity with the support lead. Audit weekly by queue and spelling group, tracking coverage, wrong routes and review backlog before expanding the pilot.
