"""Part F - start the API on localhost, log real requests/responses with timings, and time batch vs
real-time prediction. Writes docs/api_log.md and data/processed/risk_predictions.csv.

Run from the repository root:  python -m src.api_log
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

import httpx
import numpy as np
import pandas as pd

from src.predict import RISK_THRESHOLD, predict_batch, predict_one

HOST, PORT = "127.0.0.1", 8000
START_CMD = f"uvicorn app:app --host {HOST} --port {PORT}"
BASE = f"http://{HOST}:{PORT}"
CLEAN = os.path.join("data", "processed", "orders_clean.csv")
BATCH_OUT = os.path.join("data", "processed", "risk_predictions.csv")


def order_payload(order_id: str) -> dict:
    c = pd.read_csv(CLEAN)
    r = c[c["order_id"] == order_id].iloc[0].drop(labels=["refund_requested"]).to_dict()
    out = {}
    for k, v in r.items():
        out[k] = v.item() if hasattr(v, "item") else v
    out["is_high_value_order"] = bool(out["is_high_value_order"])
    return out


def call(client: httpx.Client, method: str, path: str, payload=None) -> dict:
    t0 = time.perf_counter()
    resp = client.request(method, BASE + path, json=payload)
    ms = (time.perf_counter() - t0) * 1000
    return {"method": method, "path": path, "request": payload, "status": resp.status_code, "response": resp.json(), "ms": ms}


def main(path: str = os.path.join("docs", "api_log.md")) -> None:
    proc = subprocess.Popen(START_CMD.split(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=os.environ.copy())
    try:
        with httpx.Client(timeout=120) as client:
            for _ in range(240):
                try:
                    if client.get(BASE + "/health").status_code == 200:
                        break
                except httpx.HTTPError:
                    time.sleep(0.5)
            else:
                raise RuntimeError("server did not start")
            # warm-up (not logged): first calls load the risk model, the embedding model and the MLP
            warm = {p: call(client, "POST", p, b)["ms"] for p, b in
                    [("/predict-risk", order_payload("ORD000001")), ("/triage", {"text": "warm up"}),
                     ("/ask", {"message": "How long does a UPI refund take?", "session_id": "warmup"})]}
            logs = [call(client, "GET", "/health")]
            o266, o002, o047 = order_payload("ORD000266"), order_payload("ORD000002"), order_payload("ORD000047")
            bad = dict(o002, order_hour=30, payment_mode="Bitcoin")
            bad.pop("customer_id")
            logs += [call(client, "POST", "/predict-risk", o266), call(client, "POST", "/predict-risk", o002),
                     call(client, "POST", "/predict-risk", o047), call(client, "POST", "/predict-risk", bad)]
            logs += [call(client, "POST", "/triage", {"text": "money got debited from my account but the order was not confirmed"}),
                     call(client, "POST", "/triage", {"text": "my order has not arrived and it is late"}),
                     call(client, "POST", "/triage", {"text": "found a hair in my biryani, this is unhygienic @support"}),
                     call(client, "POST", "/triage", {"text": "   "})]
            logs += [call(client, "POST", "/ask", {"message": "Hi, I am Aarav from Pune. My order ORD000266 was very late.", "session_id": "demo-1"}),
                     call(client, "POST", "/ask", {"message": "Will I get any compensation for it?", "session_id": "demo-1"}),
                     call(client, "POST", "/ask", {"message": "Can I pay cash on delivery for a 2500 rupee order?", "session_id": "demo-2"}),
                     call(client, "POST", "/ask", {"message": 12345, "session_id": ""})]
            health_after = call(client, "GET", "/health")
    finally:
        proc.terminate()
        proc.wait(timeout=30)

    # ---------------------------------------------------------- batch vs real time
    clean = pd.read_csv(CLEAN)
    records = [r.drop(labels=["refund_requested"]).to_dict() for _, r in clean.head(100).iterrows()]
    predict_one(records[0])                                     # warm-up
    t0 = time.perf_counter()
    single = [predict_one(r) for r in records]
    one_total = time.perf_counter() - t0
    t0 = time.perf_counter()
    batch = predict_batch(CLEAN, BATCH_OUT)
    batch_total = time.perf_counter() - t0
    idx = np.linspace(0, len(clean) - 1, 20).astype(int)
    one_20 = np.array([predict_one(clean.iloc[i].drop(labels=["refund_requested"]).to_dict()) for i in idx])
    max_diff_mem = float(np.max(np.abs(batch["risk_probability"].to_numpy()[idx] - one_20)))
    reread = pd.read_csv(BATCH_OUT)
    max_diff_csv = float(np.max(np.abs(reread["risk_probability"].to_numpy()[idx] - one_20)))
    assert max_diff_mem <= 1e-9 and max_diff_csv <= 1e-6
    timing = pd.DataFrame({
        "mode": ["real-time: predict_one (100 calls)", f"batch: predict_batch ({len(batch):,} orders, one call)"],
        "total time (ms)": [one_total * 1000, batch_total * 1000],
        "orders": [len(records), len(batch)],
        "time per order (ms)": [one_total * 1000 / len(records), batch_total * 1000 / len(batch)]})

    def block(entry: dict) -> str:
        req = "(no body)" if entry["request"] is None else json.dumps(entry["request"], indent=2)
        return (f"**{entry['method']} {entry['path']}** -> HTTP {entry['status']} in **{entry['ms']:.1f} ms**\n\n"
                f"Request:\n```json\n{req}\n```\nResponse:\n```json\n{json.dumps(entry['response'], indent=2)}\n```\n")

    def section(p: str) -> str:
        return "\n".join(f"#### {i}. {'rejected (invalid input)' if e['status'] >= 400 else 'valid request'}\n\n" + block(e)
                         for i, e in enumerate([x for x in logs if x["path"] == p], 1))

    from src.data import _md_table
    n_pos = int(batch["is_risky"].sum())
    text = f"""# API log (Part F)

Generated by `python -m src.api_log`, which starts the real server as a subprocess on localhost, sends each request below with `httpx`,
records the HTTP status, the JSON and the wall-clock time per call, then stops the server. Nothing is deployed anywhere.

## Start command

From the repository root:

```bash
{START_CMD}
```

The server only listens on 127.0.0.1. Interactive docs are then served locally at `/docs`.
Before logging, one warm-up call per endpoint loads the models into memory (not logged as examples):
/predict-risk {warm['/predict-risk']:.0f} ms, /triage {warm['/triage']:.0f} ms, /ask {warm['/ask']:.0f} ms. The timings below are for a warm server.

## GET /health

{block(logs[0])}
## POST /predict-risk

Order fields are taken from real rows of `data/processed/orders_clean.csv` (everything except `refund_requested`).
The rejected request has `order_hour` 30, an unknown `payment_mode` and no `customer_id`; pydantic returns HTTP 422 and the server keeps running.

{section('/predict-risk')}
## POST /triage

{section('/triage')}
## POST /ask

Requests 1 and 2 share `session_id` "demo-1": request 2 contains no order ID and is answered from the remembered order (one `Memory` per session_id).
The rejected request sends a number as the message and an empty session_id.

{section('/ask')}
After these calls `/health` reports {health_after['response']['active_sessions']} active sessions.

## Batch versus real-time prediction (`src/predict.py`)

Timed in-process with `time.perf_counter()` on a warm model (champion v2, threshold {RISK_THRESHOLD}).

{_md_table(timing, index=False)}

Batch output: `data/processed/risk_predictions.csv` ({len(batch):,} rows; {n_pos:,} orders flagged risky at {RISK_THRESHOLD}).

**Agreement check (20 orders spread over the file):** the largest difference between `predict_batch`'s in-memory probabilities and `predict_one` is **{max_diff_mem:.3e}** (requirement 1e-9);
after writing and re-reading the CSV it is {max_diff_csv:.3e} (requirement 1e-6).

**Which mode for which care use case.** Batch scoring costs about {timing['time per order (ms)'].iloc[1]:.3f} ms per order against {timing['time per order (ms)'].iloc[0]:.1f} ms for a single call,
because the model, segment lookup and feature building are applied to the whole table at once.
Use **batch** for the nightly (or hourly) proactive-check list: score all of the day's delivered orders, then send the ones above the threshold to care before customers complain, where nobody is waiting on the answer.
Use **real-time** (`/predict-risk`, the agent's `predict_refund_risk`, `/triage`, `/ask`) whenever a customer or agent is waiting: a live chat message, an incoming ticket that must be routed in seconds, or a care executive opening one order.
"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    print(timing.to_string(index=False))
    print("max diff in-memory", max_diff_mem, "csv", max_diff_csv)
    for e in logs:
        print(e["method"], e["path"], e["status"], round(e["ms"], 1))


if __name__ == "__main__":
    sys.exit(main())
