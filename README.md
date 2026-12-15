# Swiggy Care Copilot

## Overview

One Python repository that helps a food-delivery care team act before customers complain:

- **Part A**: audits, cleans and feature-engineers 4,000 synthetic orders (`src/data.py`, `src/features.py`).
- **Part B**: groups customers into 3 segments and predicts which orders will end in a refund request, with a cost-based decision threshold (`src/segments.py`, `src/train.py`, `src/predict.py`).
- **Part C**: routes care tickets into 6 queues with TF-IDF + logistic regression and with sentence embeddings + a PyTorch network (`src/text.py`).
- **Part D**: answers care-policy questions only from the 12-policy handbook, with citations and refusals (`src/rag.py`, `src/llm.py`).
- **Part E**: a tool-using care agent with conversation memory (`src/tools.py`, `src/memory.py`, `src/agent.py`).
- **Part F**: a local FastAPI service (`app.py`), batch and real-time scoring, and this model card.

Each Part imports the earlier ones: the agent calls the Part A cleaning and features, the Part B model, the Part C classifier and the Part D retrieval.
All data is synthetic, produced by `src/generate_data.py` with a fixed seed. It imitates a food-delivery care operation; it is not Swiggy's data and contains no real customer information.
The "LLM" is a deterministic mock (`mock_llm`); no API key, paid service or network call is needed after the one-time embedding-model download.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# macOS only, before XGBoost:  brew install libomp
```

The sentence-embedding model all-MiniLM-L6-v2 is downloaded once from the public Hugging Face hub on first use and then cached.
To use a copy already on disk instead, set `SWIGGY_EMBED_MODEL=/path/to/all-MiniLM-L6-v2` before running.

## How to reproduce

Run from the repository root, in this order (each step only reads files written by the steps above it):

```bash
python src/generate_data.py     # data/raw/ (committed; re-running writes identical files)
python -m src.data              # Part A: audit + cleaning -> docs/data_audit.md, data/processed/orders_clean.csv
python -m src.eda               # Part A: docs/eda_findings.md
python -m src.features          # Part A: data/processed/orders_features.csv
python -m src.segments          # Part B: customer segments, orders_model.csv, models/segmenter.pkl
python -m src.train             # Part B: models v1/v2, docs/modelling_report.md, models/model_registry.md (about 2 minutes)
python -m src.text_train        # Part C: ticket classifiers, docs/text_report.md
python -m src.rag               # Part D: policy vector stores (JSONL)
python -m src.rag_eval          # Part D: docs/rag_report.md
python -m src.agent_eval        # Part E: docs/agent_report.md
python -m src.api_log           # Part F: starts the API on localhost, docs/api_log.md, data/processed/risk_predictions.csv
uvicorn app:app --host 127.0.0.1 --port 8000    # Part F: serve the API yourself
python tests/check_acceptance.py                # re-checks every acceptance criterion of Parts A to F (189 checks)
```

## Repository layout

```
.
├── README.md                     this file (overview, results, model card)
├── requirements.txt              pinned versions
├── app.py                        Part F: FastAPI app (/health, /predict-risk, /triage, /ask)
├── data/
│   ├── raw/                      orders.csv, tickets.csv, policies.md (generator output, never edited)
│   └── processed/                orders_clean.csv, orders_features.csv, orders_model.csv, customer_segments.csv,
│                                 cleaning_params.json, segment_summary.json, ticket_embeddings.npy,
│                                 policy_store_sections.jsonl, policy_store_fixed.jsonl, risk_predictions.csv
├── notebooks/                    (optional exploration; not used)
├── src/
│   ├── generate_data.py          the brief's generator, unchanged
│   ├── data.py                   Part A: read_orders, read_tickets, audit_orders, clean_orders
│   ├── eda.py                    Part A: EDA findings
│   ├── features.py               Part A: build_features (+ model_matrix used in Part B)
│   ├── segments.py               Part B: K-Means segments
│   ├── train.py, report_b.py     Part B: training, tuning, threshold, fairness, versioning, report
│   ├── predict.py                Parts B and F: RISK_THRESHOLD, load_model, predict_one, predict_batch
│   ├── text.py                   Part C: clean_text, preprocess, tfidf_manual, classify_ticket
│   ├── text_train.py             Part C: classifiers and report
│   ├── embeddings.py             shared all-MiniLM-L6-v2 loader (Parts C, D, E)
│   ├── rag.py                    Part D: chunkers, cosine_sim, store, retrieve, keyword baseline
│   ├── llm.py                    Part D: build_prompt, mock_llm, MIN_SCORE, answer
│   ├── rag_eval.py               Part D: evaluation and report
│   ├── tools.py                  Part E: the four agent tools
│   ├── memory.py                 Part E: Memory (buffer, key facts, vector memory, 150-token guard)
│   ├── agent.py                  Part E: run_agent and its rule table
│   ├── agent_eval.py             Part E: scripted session, scenarios, report
│   └── api_log.py                Part F: request log and batch vs real-time timing
├── models/                       model_v1.pkl, model_v2.pkl, segmenter.pkl, ticket_tfidf_v1.pkl, ticket_mlp_v1.pt,
│                                 model_registry.md, *_results.json (numbers behind the reports)
├── prompts/system_prompt.md      Part D: static prompt sections (Goal, Constraint, Format, Example)
├── tests/check_acceptance.py     acceptance-criteria checks for Parts A to F
└── docs/                         data_audit.md, eda_findings.md, modelling_report.md, text_report.md,
                                  rag_report.md, agent_report.md, api_log.md
```

## Versions used

Python 3.13.18, NumPy 2.5.3, pandas 3.0.5, scikit-learn 1.9.1, XGBoost 3.4.1, PyTorch 2.15.0 (CPU), sentence-transformers 6.3.0; every package is pinned in `requirements.txt`.
The brief's reference run used NumPy 2.5.5 and pandas 3.1.1; with the versions above the generator reproduces the brief's reference counts exactly
(4,080 rows, 80 duplicates, 4,000 unique orders, 1,048 customers, 169 / 195 missing ratings / ages, 427 refunds, 900 tickets, 12 policies).
The reports were produced with a local copy of all-MiniLM-L6-v2 (loaded through `SWIGGY_EMBED_MODEL`) whose output for "Hello world" matches the published reference embedding of the model to about 1e-7.

## Results summary

| Part | measure (test set unless stated) | value | source |
|---|---|---|---|
| B | champion model | tuned XGBoost (RandomizedSearchCV), saved as `models/model_v2.pkl` | `docs/modelling_report.md` s5 |
| B | champion cross-validated average precision (5-fold, train part) | 0.4086 | s5 |
| B | champion ROC AUC | 0.7875 | s5 |
| B | champion precision / recall / F1 at threshold 0.5 | 0.9444 / 0.2000 / 0.3301 | s5 |
| B | `RISK_THRESHOLD` (cheapest of 0.2 to 0.5; FP INR 15, FN INR 120) | 0.2 | s6 |
| B | champion precision / recall / F1 at 0.2 | 0.3486 / 0.4471 / 0.3918 (test cost INR 6,705) | s6 |
| B | always-"no refund" accuracy (for contrast) | 0.8938 | s3 |
| C | TF-IDF + logistic regression macro-F1 | 0.9500 | `docs/text_report.md` s4 |
| C | MiniLM embeddings + PyTorch MLP macro-F1 (chosen for routing) | 0.9722 | s5 |
| D | semantic retrieval, section chunks: hit@1 / hit@3 | 10 / 12 (83.3%) / 11 / 12 (91.7%) | `docs/rag_report.md` s4 |
| D | semantic retrieval, fixed-size chunks: hit@1 / hit@3 | 10 / 12 (83.3%) / 11 / 12 (91.7%) | s4 |
| D | keyword baseline: hit@1 / hit@3 | 5 / 12 (41.7%) / 8 / 12 (66.7%) | s4 |
| D | grounded answers: correct policy ID / out-of-scope refused (MIN_SCORE 0.22) | 10 / 12, 3 / 3 (0 in-scope wrongly refused) | s6 |
| E | agent scenarios matching the expected result | 8 / 8 | `docs/agent_report.md` s6 |

## Model card

**Model.** Refund-risk classifier v2: XGBoost (200 trees of depth 2, learning rate 0.05, `min_child_weight=5`, `reg_lambda=5`) inside a scikit-learn pipeline,
trained on 3,200 orders and tested on 800 (stratified, `random_state=42`). Operating threshold 0.2. Companion models: ticket router (MiniLM + MLP), policy retriever (MiniLM, section chunks).

**Intended use.** Rank delivered orders by the chance that the customer will ask for a refund, so care can make a proactive check (apology, credit check, follow-up) before a complaint.
It is decision support for care staff, not an automatic decision about any customer's refund. It is not intended for pricing, credit, fraud or account decisions.

**Data.** Entirely synthetic: 4,000 unique orders, 1,048 customers, 900 tickets and a 12-policy handbook made by `src/generate_data.py` (seed 2604).
The target `refund_requested` was generated from delay, restaurant rating, item count, wallet payment and tenure, so the model learns the generator's rules, not real customer behaviour.
Missing ratings and ages were filled with medians; 80 duplicate rows were removed; high order values were flagged, not deleted (`docs/data_audit.md`).

**Metrics.** Test ROC AUC 0.7875; at threshold 0.2: precision 0.3486, recall 0.4471, F1 0.3918 (38 of 85 refunds caught, 71 false alarms).
Cross-validated average precision 0.4086 (`docs/modelling_report.md`).

**Fairness findings (city tier, threshold 0.2).** Share of orders flagged: Metro 0.1183, Tier-2 0.2048 (gap 0.0865); recall: Metro 0.4328, Tier-2 0.5000 (gap 0.0672);
precision: Metro 0.3867, Tier-2 0.2647 (gap 0.1220). Tier-2 orders are flagged more because they are delivered later on average; the gaps are judged acceptable for a proactive-help use
but are indicative only (Tier-2 has 18 positive test orders). Mitigation if needed: per-tier thresholds chosen on a validation set.

**Known limitations.** Synthetic data only; precision at the chosen threshold is low (about 1 in 3 flags is a real refund); the threshold was chosen on the test set, so its cost is optimistic;
the model uses `actual_delivery_min`, so it can only score an order after delivery; segments and cleaning statistics were computed on all rows (a stated simplification);
the policy retriever misses 2 of 12 labelled questions at top-1 and the mock LLM answers only from the first chunk, so a retrieval miss becomes a wrong (but real, cited) policy;
the ticket router struggles with tickets containing two complaints.

**Human-oversight rule.** The model may only trigger help (a proactive check or a credit that policy P01 grants automatically). Any refund rejection, account action, or decision on an order
flagged as high risk must be reviewed and approved by a care executive (policy P12), and the agent hands any case unresolved for 48 hours to a senior executive.
The agent's trace (thought, action, observation for every step) is kept so a reviewer can see why it answered as it did.

## Monitoring and retraining

| signal | how it is measured | trigger that starts retraining (or a review) |
|---|---|---|
| refund rate | weekly share of delivered orders with a refund request (training data: 10.675%) | weekly rate outside 8% to 13.5% for two consecutive weeks |
| delivery-delay distribution | weekly mean and 90th percentile of `delay_min`; population stability index (PSI) of `delay_min` against the training data | mean delay moves by more than 5 minutes, or PSI above 0.2 |
| ticket category mix | weekly share of each of the 6 routed categories (training: 16.7% each) | any category's share changes by more than 10 percentage points, or the average routing confidence falls below 0.8 |
| live model quality | precision and recall of flagged orders once refund outcomes arrive (two-week lag) | recall at the threshold falls below 0.35, or precision below 0.25, for a month |
| fairness gap | monthly recall and flag-rate gap between Metro and Tier-2 | recall gap above 0.15 on at least 50 positives per group |
| policy changes | any edit to `data/raw/policies.md` | re-embed the policy store immediately (no retraining needed; that is the point of retrieval) |

## Versioning

**Under Git:** all code (`src/`, `app.py`), the prompt (`prompts/system_prompt.md`), `requirements.txt`, the reports in `docs/`, `models/model_registry.md`, and small files that define the data
(the generator and, here, the small raw CSVs, because the brief asks for them to be committed).
**Under a data-and-model version control system such as DVC:** the raw and processed data files, the embedding store, and the trained artefacts (`models/*.pkl`, `models/*.pt`):
they are binary or large, change with every retraining, and need their own version history linked to the exact data that produced them; Git would store only a pointer file (hash) per version.
A model trained on one data version cannot be reproduced from code alone because the code is only half of the recipe: the same `train.py` applied to a new month of orders produces different
cleaning medians and IQR fences, different segments, a different train/test split, different trees and a different cheapest threshold. Reproducing `model_v2.pkl` needs the exact data version
(plus the pinned library versions and seeds), which is what DVC records alongside the Git commit.

## Responsible AI checklist

| item | status | evidence |
|---|---|---|
| Data representativeness | **not met** | The data is synthetic (stated in this card and `docs/data_audit.md`); it cannot represent real customers, cities or seasons, so the model must be retrained and re-validated on real data before any use. Within the synthetic data the split is stratified and all 10 cities and both tiers are present. |
| Missing data and outliers handled | met | `docs/data_audit.md` s4: medians for 165 ratings and 189 ages, 80 duplicates removed, 410 high-value orders flagged not deleted; `docs/eda_findings.md` (b) |
| Bias evaluated on all groups | met | `docs/modelling_report.md` s8: demographic parity, recall and precision for Metro and Tier-2 (the only group attribute in the data), with sample sizes and verdicts |
| Stability under cross-validation | met | `docs/modelling_report.md` s4 and s5: 5-fold stratified CV means and standard deviations, train-vs-CV gaps |
| Explainability | met | `docs/modelling_report.md` s7 (L1 coefficients, impurity and permutation importance); `docs/agent_report.md` (traces); every policy answer cites its policy ID (`docs/rag_report.md`) |
| Privacy | met | Synthetic data with no real names, phones or addresses; IDs are random codes; no secrets in the repository; the API runs only on localhost; session memory lives in process memory and is not persisted |
| Human oversight for high-risk decisions | met | Human-oversight rule in this model card; policy P12; the model only triggers help, never a rejection (`docs/modelling_report.md` s8) |
| Continuous monitoring | met (as a plan) | "Monitoring and retraining" section above: six signals with concrete triggers; not yet automated because nothing is deployed |
