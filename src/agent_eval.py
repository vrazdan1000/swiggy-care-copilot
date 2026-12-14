"""Part E - scripted 12-turn session, eight scenarios and the validation cases; writes docs/agent_report.md.

Run from the repository root:  python -m src.agent_eval
"""
from __future__ import annotations

import json
import os
import re

import pandas as pd

from src.agent import RULES, run_agent
from src.data import _md_table
from src.memory import MAX_CONTEXT_TOKENS, Memory

SESSION = ["Hi, I am Aarav from Pune.", "My order ORD000266 was very late.", "Will I get any compensation for it?",
           "Also what is the refund timeline for UPI?", "Can I use two promo codes next time?",
           "How do I change my registered mobile number?", "Do Gold members get free delivery?",
           "The app freezes on the cart page.", "What is the cancellation fee after the restaurant accepts?",
           "Is Cash on Delivery allowed for a 2500 rupee order?",
           "Remind me which order I complained about and what is my name?",
           "What did I ask earlier about changing my number?"]

SCENARIOS = [
    ("ORD000266 was delivered so late, what do I get?", {"delay": 104, "inr": 100, "policy": "P01"}),
    ("Order ORD000047 arrived late", {"delay": 58, "inr": 50, "policy": "P01"}),
    ("ORD000009 reached after a long wait", {"delay": 30, "inr": 50, "policy": "P01"}),
    ("ORD000001 was a bit late", {"delay": 29, "inr": 0}),
    ("ORD000002 was fine, just checking the status", {"delay": 8, "inr": 0}),
    ("ORD999999 never reached me", {"only_tools": ["get_order_details"], "refuse": True}),
    ("Where is ORD00026?", {"only_tools": [], "refuse": True}),
    ("How long does a card refund take?", {"no_order": True, "tool": "search_policy", "policy": "P02"}),
]
EXPECTED_TEXT = ["delay 104, INR 100, policy P01", "delay 58, INR 50, policy P01", "delay 30, INR 50, policy P01",
                 "delay 29, INR 0", "delay 8, INR 0",
                 "order not found: only get_order_details called, then a polite refusal",
                 "malformed ID rejected, no tool called at all", "no order ID, search_policy used, policy P02 cited"]


def _comp(result: dict):
    for t in result["trace"]:
        if t["action"] == "check_delay_compensation" and "error" not in t["observation"]:
            return t["observation"]
    return None


def check_scenario(result: dict, exp: dict) -> tuple[bool, str]:
    comp = _comp(result)
    tools = result["tools_called"]
    if "inr" in exp:
        ok = comp is not None and comp["delay_min"] == exp["delay"] and comp["compensation_inr"] == exp["inr"]
        if "policy" in exp:
            ok = ok and comp["policy_id"] == exp["policy"] and result["answer"].endswith(f"[{exp['policy']}]")
        got = f"delay {comp['delay_min']}, INR {comp['compensation_inr']}, {comp['policy_id']}" if comp else "no compensation result"
        return ok, got
    if "only_tools" in exp:
        ok = tools == exp["only_tools"] and result["answer"].startswith("Sorry")
        return ok, f"tools {tools or 'none'}; polite refusal: {result['answer'].startswith('Sorry')}"
    ok = tools == [exp["tool"]] and result["answer"].endswith(f"[{exp['policy']}]")
    return ok, f"tools {tools}; cites {result['answer'][-5:]}"


def _cell(s: str) -> str:
    return str(s).replace("|", "/").replace("\n", " ")


def main(path: str = os.path.join("docs", "agent_report.md")) -> None:
    # ------------------------------------------------ scripted session
    mem = Memory()
    rows, results = [], []
    for msg in SESSION:
        r = run_agent(msg, mem)
        results.append(r)
        rows.append({"turn": r["turn"], "user": msg, "answer": _cell(r["answer"]),
                     "rules": ", ".join(r["rules"]), "tools called": ", ".join(r["tools_called"]) or "none",
                     "buffer view (tokens)": r["buffer_tokens"],
                     "older turns dropped": "yes" if r["older_turns_dropped"] else "no",
                     "recalled turns (similarity)": ", ".join(f"turn {x['turn']} ({x['score']:.2f})" for x in r["recalled"]) or "none"})
    transcript = pd.DataFrame(rows)
    assert transcript["buffer view (tokens)"].max() <= MAX_CONTEXT_TOKENS
    t3, t11, t12 = results[2], results[10], results[11]
    assert "104 minutes" in t3["answer"] and "INR 100" in t3["answer"] and "ORD000266" in t3["answer"]
    assert "ORD000266" in t11["answer"] and "Aarav" in t11["answer"] and t11["older_turns_dropped"]
    assert "turn 6" in t12["answer"] and "registered mobile number" in t12["answer"]
    hist11 = t11["prompt"].split("## Conversation history")[1].split("## Question")[0]
    assert "ORD000266 was very late" not in hist11, "turn 2 should have been dropped from the buffer view by turn 11"
    first_drop = int(transcript.loc[transcript["older turns dropped"] == "yes", "turn"].min())
    rec6 = next(x for x in t12["recalled"] if x["turn"] == 6)

    # ------------------------------------------------ scenarios
    srows = []
    for i, ((msg, exp), exp_txt) in enumerate(zip(SCENARIOS, EXPECTED_TEXT), 1):
        r = run_agent(msg, Memory())
        ok, got = check_scenario(r, exp)
        comp = _comp(r)
        srows.append({"#": i, "message": msg, "tools called": ", ".join(r["tools_called"]) or "none (no tool called)",
                      "delay (min)": comp["delay_min"] if comp else "-", "compensation": f"INR {comp['compensation_inr']}" if comp else "-",
                      "answer": _cell(r["answer"]), "expected": exp_txt, "matches": "yes" if ok else "NO"})
    scen = pd.DataFrame(srows)
    n_ok = int((scen["matches"] == "yes").sum())
    assert n_ok == 8, scen[["#", "matches"]]

    # ------------------------------------------------ validation cases (with full traces)
    val = []
    for label, msg in [("malformed order ID", "Where is ORD00026?"), ("empty / whitespace message", "   "),
                       ("well-formed but unknown order ID", "ORD999999 never reached me")]:
        r = run_agent(msg, Memory())
        val.append((label, msg, r))
    assert val[0][2]["tools_called"] == [] and val[1][2]["tools_called"] == []
    assert val[2][2]["tools_called"] == ["get_order_details"]

    with open(os.path.join("models", "agent_results.json"), "w", encoding="utf-8") as f:
        json.dump({"scenarios_matched": n_ok, "first_turn_with_drop": first_drop,
                   "turn12_recall": {"turn": 6, "score": rec6["score"]}}, f, indent=2)

    def trace_md(r):
        out = ["| step | thought | action | action_input | observation |", "|---|---|---|---|---|"]
        for i, t in enumerate(r["trace"], 1):
            obs = json.dumps(t["observation"], default=str) if not isinstance(t["observation"], str) else t["observation"]
            out.append(f"| {i} | {_cell(t['thought'])} | `{t['action']}` | `{_cell(json.dumps(t['action_input'], default=str))}` | {_cell(obs)[:400]} |")
        return "\n".join(out)

    rules_md = "| rule | when | what the agent does |\n|---|---|---|\n" + "\n".join(f"| {a} | {_cell(b)} | {_cell(c)} |" for a, b, c in RULES)

    report = f"""# Care agent report (Part E)

Generated by `python -m src.agent_eval` (code in `src/tools.py`, `src/memory.py`, `src/agent.py`). Every answer below is produced by `mock_llm`; nothing calls a real LLM.

## 1. Tools (`src/tools.py`)

| tool | returns | on bad input |
|---|---|---|
| `get_order_details(order_id)` | order_id, city, payment_mode, promised_eta_min, actual_delivery_min, delay_min, order_value_inr, membership_level (from `data/processed/orders_clean.csv`) | `{{"error": ...}}` if the ID is not `ORD` + exactly six digits, or not found |
| `check_delay_compensation(order_id)` | order_id, delay_min, compensation_inr (P01: >= 60 min -> INR 100, >= 30 min -> INR 50, else INR 0), policy_id `P01` | passes the lookup error through |
| `predict_refund_risk(order_id)` | risk_probability from `models/model_v2.pkl` (features built with the Part A functions), is_high_risk (>= `RISK_THRESHOLD`), threshold, model_version | `{{"error": ...}}` |
| `search_policy(query)` | the top-3 policy sections from Part D `retrieve`, each with policy_id, text, score | `{{"error": ...}}` for an empty query |

## 2. The agent loop and its rule table (`src/agent.py`)

`run_agent(message, session)` runs four stages and returns `answer` plus a `trace` whose every entry has `thought`, `action`, `action_input`, `observation`:

1. **Perceive**: raw text, order references found by the regex `ORD\\d+` (an ID is valid only if it is `ORD` + exactly six digits), and the ticket class from `classify_ticket`.
2. **Reason**: validate first (V1, V2), then choose tools with the rule table below. The thought is recorded as a short string.
3. **Act**: call the chosen tools in order.
4. **Observe**: tool results go into the Context section of `build_prompt` (the compensation result first, tagged with its policy ID `[P01]`); key facts and recalled turns are always added as `[MEMORY]` chunks, and the buffer view goes in as conversation history. For memory questions the key facts or the recalled turn is the first chunk. `mock_llm` writes the answer.

{rules_md}

The ticket class is never allowed to block the order tools: any well-formed order ID triggers R1/R2 whatever the class (the classifier labels "ORD000266 was delivered so late, what do I get?" as `{run_agent('ORD000266 was delivered so late, what do I get?', Memory())['category']}`, yet the order tools run).
For a remembered ID (R3) the trigger is lateness/compensation wording, because a follow-up such as "Will I get any compensation for it?" is classified as `{t3['category']}`.

## 3. Validation behaviour

Three invalid inputs, each in a fresh session, with the full trace:

""" + "\n\n".join(f"""### {label}: `{msg!r}`

Answer: **{r['answer']}**
Tools called: {', '.join(r['tools_called']) or 'none'}

{trace_md(r)}""" for label, msg, r in val) + f"""

## 4. Memory (`src/memory.py`)

- **Conversation buffer**: `Memory.buffer`, a list of `{{"role": "user" | "AI", "text": ...}}`, keeps every turn.
- **Key facts**: `Memory.key_facts`, updated each user turn: name (after "I am" / "My name is"), city (after "from"), last order ID mentioned. Every read goes through `key_facts.get(key, default)`, so a missing fact never raises.
- **Vector memory**: each user turn is embedded with all-MiniLM-L6-v2 and stored with its turn number; `recall(query, k=2)` returns the two most similar past turns by cosine similarity.
- **Context-window guard**: `MAX_CONTEXT_TOKENS = {MAX_CONTEXT_TOKENS}` (tokens approximated as whitespace-separated words). `history_for_prompt()` returns the most recent turns that fit; older turns are dropped from this view only, never from the buffer, the vector memory or the key facts.
- Every prompt contains the key facts, the buffer view and the recalled turns.

## 5. Scripted 12-turn session (one session)

"Buffer view" is the token count of the earlier turns placed in this turn's prompt; "older turns dropped" says whether the guard had to leave older turns out of that view.

{_md_table(transcript, index=False)}

Older turns are first dropped from the buffer view at turn {first_drop}, and the view never exceeds {MAX_CONTEXT_TOKENS} tokens (maximum {int(transcript['buffer view (tokens)'].max())}).

Which memory component supplied each required answer:

| turn | requirement | answer | memory component |
|---|---|---|---|
| 3 | no order ID, must use the remembered order | {_cell(t3['answer'])} | **key facts** (`last_order_id = ORD000266`, stored at turn 2) -> rule R3 -> `get_order_details` + `check_delay_compensation` |
| 11 | after older turns are dropped from the buffer view | {_cell(t11['answer'])} | **key facts** (`name`, `city`, `last_order_id`); turn 2 is no longer in the buffer view (older turns dropped: {'yes' if t11['older_turns_dropped'] else 'no'}) |
| 12 | must recall turn 6 | {_cell(t12['answer'])} | **vector memory**: `recall` returns turn 6 first, cosine similarity {rec6['score']:.4f} |

Trace of turn 3 (Thought, Action, Observation pattern):

{trace_md(t3)}

## 6. Scenario evaluation (fresh session each)

{_md_table(scen, index=False)}

**{n_ok} of 8 scenarios match** the expected result, including the P01 boundary cases (delay exactly 30 -> INR 50; delay 29 -> INR 0).

## 7. Single agent or several

I built one agent because the job is a short, mostly linear chain: read one message, look up at most one order, apply one policy, answer.
All four tools are cheap, deterministic Python functions that share one memory object, and a single explicit rule table is easy to test (every scenario above) and to explain to a care manager.
Splitting would add hand-offs and failure points without adding capability at this scale.
I would split it when the work stops being one short chain, for example when refunds are actually issued, several orders are investigated per conversation, or tools need different permissions:
- a **Triage agent** (classify the message, validate IDs, decide the path) hands over the category, the validated order ID and the customer's key facts;
- an **Order agent** (order lookup, P01 compensation, refund-risk score) hands back the delay, the INR amount and the risk flag;
- a **Policy agent** (retrieval and grounded answering) hands back the cited policy chunks;
- a **Response and escalation agent** writes the reply and, following P12, sends high-risk or unresolved cases to a human with the full trace.
Each hand-off would be a typed dictionary like the tool outputs here, so the trace stays auditable end to end.
"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(report)
    print(transcript[["turn", "rules", "tools called", "buffer view (tokens)", "older turns dropped"]].to_string(index=False))
    print(scen[["#", "tools called", "delay (min)", "compensation", "matches"]].to_string(index=False))


if __name__ == "__main__":
    main()
