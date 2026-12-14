# Swiggy Care Copilot

## Overview

A single Python repository that predicts which food orders are likely to end in a refund, routes care tickets to the right queue,
answers care-policy questions only from the policy handbook, and joins all of these into a tool-using agent with memory served through a local API.
All data is synthetic (produced by `src/generate_data.py` with a fixed seed); no real Swiggy or customer data is used.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## How to reproduce

Run these from the repository root, in this order:

```bash
python src/generate_data.py      # writes data/raw/ (already committed; re-running gives identical files)
python -m src.data               # Part A: audit + cleaning -> docs/data_audit.md, data/processed/orders_clean.csv
python -m src.eda                # Part A: docs/eda_findings.md
python -m src.features           # Part A: data/processed/orders_features.csv
```

## Repository layout

See the tree below; every path required by the brief exists.

## Versions used

Python 3.13.18, NumPy 2.5.3, pandas 3.0.5 (exact package versions are pinned in `requirements.txt`).
With these versions the generator reproduces the brief's reference counts exactly.
