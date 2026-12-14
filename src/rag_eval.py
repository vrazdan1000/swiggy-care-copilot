"""Part D - retrieval evaluation, MIN_SCORE calibration, hallucination check; writes docs/rag_report.md.

Run from the repository root (after python -m src.rag):  python -m src.rag_eval
"""
from __future__ import annotations

import json
import os

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from src.data import _md_table
from src.embeddings import embed
from src.llm import MIN_SCORE, NO_POLICY, answer_details
from src.rag import (FIXED_STORE, SECTION_STORE, cosine_sim, fixed_chunks, keyword_retrieve, load_store,
                     overlapping_policies, read_policies, retrieve, section_chunks, section_spans)

import pandas as pd

EVAL = [
    ("My food reached after an hour, do I get anything for the wait?", "P01"),
    ("How long until the money is back in my bank account after cancelling?", "P02"),
    ("They forgot to include my raita", "P03"),
    ("The biryani was stone cold and soggy when it arrived", "P04"),
    ("Amount debited from my UPI but the order did not go through", "P05"),
    ("Can I pay by cash for a 3000 rupee order?", "P06"),
    ("I changed my mind right after placing the order, any charge?", "P07"),
    ("Can I use two coupons together?", "P08"),
    ("I got a new SIM and need to update my registered number", "P09"),
    ("The app freezes whenever I open the cart", "P10"),
    ("Do Gold members pay delivery fee on small orders?", "P11"),
    ("Nobody solved my issue for three days, who do I talk to?", "P12"),
]
OUT_OF_SCOPE = ["What is the capital of Australia?", "Recommend a good laptop under 60000 rupees",
                "How do I invest in mutual funds?"]

# Separate calibration set used ONLY to choose MIN_SCORE (none of these are evaluation questions).
CALIB_IN = ["The rider was 45 minutes late, is there any credit?", "When will my card refund show up?",
            "My order came without the gulab jamun I paid for", "The paneer smelled stale, can I complain?",
            "Payment failed but my bank deducted the money", "Is cash on delivery available for every order?",
            "Can I still cancel after the restaurant accepted?", "My promo code was rejected at checkout",
            "My account is locked after too many login attempts", "The app shows a blank screen on startup",
            "What benefits do Gold members get?", "My complaint has been open for two days without a reply"]
CALIB_OUT = ["What's the weather in Mumbai today?", "Write me a poem about the sea", "Who won the cricket world cup?",
             "How do I bake a chocolate cake?", "Translate hello into French", "What is the best smartphone to buy?",
             "How do I file my income tax return?", "Explain how a car engine works"]

# Explanations written after reading the retrieval results (asserted against the computed outcomes below).
KEYWORD_GAP = {
    2: "'money back' / 'bank account' never say 'refund', the handbook's word",
    3: "'forgot to include' vs the handbook's 'missing' / 'incorrect item'",
    5: "'debited' / 'did not go through' vs 'deducted' / 'not confirmed'",
    6: "'pay' / 'order' / 'rupee' vs 'paid' / 'orders' / 'INR' (no stemming), so P06 only ties with P01 and loses on handbook order",
    8: "'two coupons together' vs 'one promo code' / 'combinable'",
}
SEMANTIC_FAIL = {
    1: "'food reached' pulls towards the food-quality section (P04 is about food that 'arrived'); the delay is phrased as 'an hour' while P01 speaks of minutes after the ETA",
    12: "no shared vocabulary at all: 'nobody solved my issue for three days' vs P12's 'unresolved for 48 hours ... escalated to a senior care executive'; a likely reason is that, with nothing specific to match, generic complaint wording decides and P03 ('must be reported ... Care will either refund') is closest",
}
FIXED_FAIL = {
    1: "same drift to the food-quality text as the section store (F04 holds the end of P03 and the start of P04)",
    11: "the Gold-membership rule is split mid-word across F12 ('free delive') and F13 ('ry on orders above 199 INR'), so neither half matches 'delivery fee' well and the cash-on-delivery chunk F07 ('Delivery', 'orders', 'INR') wins; P11 is not even in the top 3",
}
MIDWORD_NOTES = {
    "F04": "ends with 'receive a ref': the refund amount ('up to 100 percent of the affected item value') is in the next chunk, so this chunk promises compensation without saying how much",
    "F09": "ends with 'Discounts are not co': the rule 'not combinable with wallet cashback offers' is cut off, so on its own the chunk states nothing true about discounts",
    "F13": "starts with 'ry on orders above 199 INR': the condition is separated from 'free delive' in F12, so neither chunk says that Gold members get free delivery above 199 INR",
}


def evaluate():
    text = read_policies()
    spans = section_spans(text)
    sec, fix = load_store(SECTION_STORE), load_store(FIXED_STORE)
    rows = []
    for i, (q, gold) in enumerate(EVAL, 1):
        s = retrieve(q, 3, sec)
        f = retrieve(q, 3, fix)
        kw = keyword_retrieve(q, 3, sec)
        fpol = [overlapping_policies(c, spans) for c in [next(e for e in fix if e["chunk_id"] == r["chunk_id"]) for r in f]]
        rows.append({
            "#": i, "question": q, "correct": gold,
            "section top-1": f"{s[0]['policy_id']} ({s[0]['score']:.3f})",
            "fixed-size top-1": f"{f[0]['chunk_id']} -> {'/'.join(fpol[0])} ({f[0]['score']:.3f})",
            "keyword top-1": f"{kw[0]['policy_id']} ({int(kw[0]['score'])} words)",
            "_s1": s[0]["policy_id"] == gold, "_s3": gold in [r["policy_id"] for r in s],
            "_f1": gold in fpol[0], "_f3": any(gold in p for p in fpol),
            "_k1": kw[0]["policy_id"] == gold, "_k3": gold in [r["policy_id"] for r in kw],
        })
    return pd.DataFrame(rows)


def main(path: str = os.path.join("docs", "rag_report.md")) -> None:
    text = read_policies()
    sec_c, fix_c = section_chunks(text), fixed_chunks(text)
    sec, fix = load_store(SECTION_STORE), load_store(FIXED_STORE)
    S, F = np.array([e["vector"] for e in sec]), np.array([e["vector"] for e in fix])
    assert S.shape[1] == 384 and F.shape[1] == 384

    # midword examples
    mid = []
    for c in fix_c:
        s, e = c["start"], c["end"]
        starts = s > 0 and text[s - 1].isalnum() and text[s].isalnum()
        ends = e < len(text) and text[e - 1].isalnum() and text[e].isalnum()
        if c["chunk_id"] in MIDWORD_NOTES:
            assert starts or ends, c["chunk_id"]
            mid.append({"chunk": c["chunk_id"], "cut": ("starts" if starts else "") + (" and " if starts and ends else "") + ("ends" if ends else "") + " mid-word",
                        "text": c["text"].replace("\n", " / ").replace("|", "/"), "effect on meaning": MIDWORD_NOTES[c["chunk_id"]]})
    n_mid = sum(1 for c in fix_c if (c["start"] > 0 and text[c["start"] - 1].isalnum() and text[c["start"]].isalnum())
                or (c["end"] < len(text) and text[c["end"] - 1].isalnum() and text[c["end"]].isalnum()))

    # cosine check: 30 pairs (12 section x fixed pairs + query vectors)
    Q = embed([q for q, _ in EVAL] + OUT_OF_SCOPE)
    pairs = [(S[i], F[j]) for i in range(12) for j in (i, (i + 5) % 15)] + [(Q[i], S[i % 12]) for i in range(len(Q))]
    diffs = [abs(cosine_sim(a, b) - cosine_similarity(a.reshape(1, -1), b.reshape(1, -1))[0, 0]) for a, b in pairs]
    max_diff = max(diffs)
    assert max_diff < 1e-6

    ev = evaluate()
    hits = pd.DataFrame({
        "method": ["Semantic, section chunks (12)", f"Semantic, fixed-size chunks ({len(fix_c)})", "Keyword baseline, section chunks"],
        "hit@1": [f"{ev[c].sum()} / 12 ({ev[c].mean() * 100:.1f}%)" for c in ("_s1", "_f1", "_k1")],
        "hit@3": [f"{ev[c].sum()} / 12 ({ev[c].mean() * 100:.1f}%)" for c in ("_s3", "_f3", "_k3")]})
    kw_fail_sem_ok = set(ev.loc[~ev["_k1"] & ev["_s1"], "#"])
    sem_fail = set(ev.loc[~ev["_s1"], "#"])
    fix_fail = set(ev.loc[~ev["_f1"], "#"])
    assert kw_fail_sem_ok == set(KEYWORD_GAP), (kw_fail_sem_ok, set(KEYWORD_GAP))
    assert sem_fail == set(SEMANTIC_FAIL), sem_fail
    assert fix_fail == set(FIXED_FAIL), fix_fail
    both_fail = set(ev.loc[~ev["_k1"] & ~ev["_s1"], "#"])

    # calibration of MIN_SCORE
    cal_in = [retrieve(q, 1)[0]["score"] for q in CALIB_IN]
    cal_out = [retrieve(q, 1)[0]["score"] for q in CALIB_OUT]
    lo_in, hi_out = min(cal_in), max(cal_out)
    suggested = round((lo_in + hi_out) / 2, 2)
    assert abs(suggested - MIN_SCORE) < 1e-9, f"MIN_SCORE in src/llm.py should be {suggested}"
    calib = pd.DataFrame({"set": ["in-scope paraphrases (12)", "out-of-scope questions (8)"],
                          "min top-1 score": [lo_in, min(cal_out)], "max top-1 score": [max(cal_in), hi_out],
                          "mean top-1 score": [np.mean(cal_in), np.mean(cal_out)]})

    # hallucination check
    hc = []
    for q, gold in EVAL + [(q, None) for q in OUT_OF_SCOPE]:
        d = answer_details(q)
        ans = d["answer"]
        ok = (ans == NO_POLICY) if gold is None else ans.endswith(f"[{gold}]")
        hc.append({"question": q, "scope": "in" if gold else "out", "expected": gold or "refuse",
                   "top-1 policy": d["hits"][0]["policy_id"], "top-1 score": d["top_score"],
                   "above MIN_SCORE": d["top_score"] >= MIN_SCORE, "answer": ans, "correct": ok})
    hc = pd.DataFrame(hc)
    n_in_ok = int(hc.loc[hc["scope"] == "in", "correct"].sum())
    n_out_ok = int(hc.loc[hc["scope"] == "out", "correct"].sum())
    wrong_refused = int(((hc["scope"] == "in") & (hc["answer"] == NO_POLICY)).sum())
    in_min = hc.loc[hc["scope"] == "in", "top-1 score"].min()
    out_max = hc.loc[hc["scope"] == "out", "top-1 score"].max()

    with open(os.path.join("models", "rag_results.json"), "w", encoding="utf-8") as f:
        json.dump({"hit1_section": int(ev["_s1"].sum()), "hit3_section": int(ev["_s3"].sum()),
                   "hit1_fixed": int(ev["_f1"].sum()), "hit3_fixed": int(ev["_f3"].sum()),
                   "hit1_keyword": int(ev["_k1"].sum()), "hit3_keyword": int(ev["_k3"].sum()),
                   "min_score": MIN_SCORE, "in_scope_correct": n_in_ok, "out_scope_refused": n_out_ok,
                   "wrongly_refused": wrong_refused, "max_cosine_diff": max_diff}, f, indent=2)

    table = ev[["#", "question", "correct", "section top-1", "fixed-size top-1", "keyword top-1"]].copy()
    table["section ok"] = ev["_s1"].map({True: "yes", False: "NO"})
    table["fixed ok"] = ev["_f1"].map({True: "yes", False: "NO"})
    table["keyword ok"] = ev["_k1"].map({True: "yes", False: "NO"})
    hc_show = hc.copy()
    hc_show["answer"] = hc_show["answer"].str.replace("|", "/", regex=False)

    report = f"""# Policy retrieval report (Part D)

Generated by `python -m src.rag_eval` (code in `src/rag.py` and `src/llm.py`). Embedding model: all-MiniLM-L6-v2 (384 dimensions).

## 1. Chunking

| chunker | chunks |
|---|---|
| section chunker (one chunk per `## Pxx` section, policy ID kept as `chunk_id` / `policy_id`) | {len(sec_c)} |
| fixed-size chunker (200 characters over the whole {len(text):,}-character handbook) | {len(fix_c)} |

{n_mid} of the {len(fix_c)} fixed-size chunks begin or end in the middle of a word. Three examples:

{_md_table(pd.DataFrame(mid), index=False)}

A fixed-size cut ignores meaning: the retriever can return half a rule, or a chunk where the condition and the outcome live in different pieces, so even a correct "hit" can give the answer step an incomplete or misleading policy.
Section chunks keep each rule whole and carry the policy ID needed for citation.

## 2. Embeddings and cosine similarity

Both chunk sets are embedded; the code asserts the matrices are {S.shape[0]} x {S.shape[1]} and {F.shape[0]} x {F.shape[1]}.
`cosine_sim(a, b)` is implemented as `dot(a, b) / (sqrt(dot(a, a)) * sqrt(dot(b, b)))` and checked against
`sklearn.metrics.pairwise.cosine_similarity` on **{len(pairs)} vector pairs** (section x fixed-size chunk vectors and query x section vectors).
Largest absolute difference: **{max_diff:.3e}** (requirement: below 1e-6).

## 3. Store and retrieval

The section store is written to `data/processed/policy_store_sections.jsonl` (and the fixed-size store to `policy_store_fixed.jsonl`):
plain JSON Lines, one entry per chunk with `chunk_id`, the original `text` and its 384-number `vector` (plus title and character offsets).
`retrieve(query, k=3, store=...)` embeds the query with the same model, scores every chunk with `cosine_sim`, sorts by descending score and returns the top k chunk IDs, texts and scores.
No vector-database library is used.

## 4. Retrieval evaluation (12 labelled questions)

A fixed-size chunk counts as correct when its character span overlaps the correct policy section. The keyword baseline scores a section chunk by the number of distinct query words
(lowercased, scikit-learn stop words removed) it contains; ties keep handbook order.

{_md_table(hits, index=False)}

Top-1 result of every method (score in brackets):

{_md_table(table, index=False)}

**Where the keyword baseline fails but semantic retrieval succeeds** (vocabulary gap):
""" + "\n".join(f"- Q{i}: {KEYWORD_GAP[i]}." for i in sorted(KEYWORD_GAP)) + """

**Where semantic retrieval fails** (section chunks):
""" + "\n".join(f"- Q{i}: {SEMANTIC_FAIL[i]}." for i in sorted(SEMANTIC_FAIL)) + (
        f"\n\nQ{', Q'.join(str(i) for i in sorted(both_fail))} also fail{'s' if len(both_fail) == 1 else ''} with the keyword baseline." if both_fail else "") + """

**Where fixed-size semantic retrieval fails at top-1:**
""" + ("\n".join(f"- Q{i}: {FIXED_FAIL[i]}." for i in sorted(fix_fail)) or "- none") + f"""

Section hit@3 is {int(ev['_s3'].sum())} / 12: of the semantic top-1 misses, {', '.join('Q' + str(i) for i in sorted(sem_fail & set(ev.loc[ev['_s3'], '#']))) or 'none'} still has the correct policy in the top 3
and {', '.join('Q' + str(i) for i in sorted(sem_fail - set(ev.loc[ev['_s3'], '#']))) or 'none'} does not. Fixed-size chunks also reach {int(ev['_f1'].sum())} / 12 at top-1, but a "hit" there is often a chunk holding the end of one policy and the start of the next,
which is a poor context for answering and gives no single policy ID to cite.

## 5. Prompt, mock LLM and MIN_SCORE

`build_prompt(query, chunks, history)` in `src/llm.py` returns one string with the labelled sections **Goal, Context** (each chunk as `- [P05] text`, or `- [MEMORY] ...` in Part E),
Conversation history, Question, **Constraint** (answer only from the context, cite the policy ID, say so plainly when the context lacks the answer, under 80 words),
**Format** and **Example** (one cited answer and one refusal). The static part is saved in `prompts/system_prompt.md`.

`mock_llm(prompt)` is plain, deterministic Python with no network access. It parses the Context section; if it is marked `INSUFFICIENT` it returns exactly
`{NO_POLICY}`; otherwise it builds the answer only from the first context chunk (for a policy chunk, the sentences sharing a content word with the question)
and ends it with that chunk's source tag, e.g. `[P05]` or `[MEMORY]`.

`answer(query)` retrieves the top 3 section chunks and treats the context as sufficient only if the top-1 cosine score is at least `MIN_SCORE`.

**Choosing MIN_SCORE from evidence.** To avoid tuning the threshold on the questions it is evaluated on, it was chosen on a separate calibration set of 12 in-scope paraphrases
(one per policy, different wording from the evaluation set) and 8 unrelated questions (weather, poems, cricket, cooking, translation, phones, tax, engines), all listed in `src/rag_eval.py`:

{_md_table(calib, index=False, floatfmt='{:.4f}')}

The two sets separate cleanly: every in-scope paraphrase scores at least {lo_in:.4f} and no unrelated question scores above {hi_out:.4f}. MIN_SCORE is the midpoint, rounded: **{MIN_SCORE:.2f}**.

## 6. Hallucination check (12 in-scope + 3 out-of-scope)

{_md_table(hc_show, index=False, floatfmt='{:.4f}')}

- MIN_SCORE = **{MIN_SCORE:.2f}** (one threshold for all 15 queries). In-scope top-1 scores range from {in_min:.4f} upward; the out-of-scope maximum is {out_max:.4f}.
- In-scope questions answered with the correct policy ID: **{n_in_ok} / 12**. The {12 - n_in_ok} wrong one{'s are' if 12 - n_in_ok != 1 else ' is'} the semantic top-1 failure{'s' if 12 - n_in_ok != 1 else ''} from section 4: the mock LLM answers from the first chunk only, so a retrieval miss becomes a wrong citation (it is still a real policy, never invented text).
- In-scope questions wrongly refused by the threshold: **{wrong_refused}**.
- Out-of-scope questions correctly refused with exactly `{NO_POLICY}`: **{n_out_ok} / 3**.

## 7. Retrieval versus fine-tuning

A care handbook changes often: the 30- and 60-minute delay limits, the INR 50 / 100 credits or the 2,000 INR cash-on-delivery cap can be revised at any time.
With retrieval, a policy change is a text edit followed by re-embedding 12 chunks (seconds); the next answer quotes the new rule and cites it.
A fine-tuned model would have to be retrained on new examples every time, could keep repeating the old threshold from its weights, and could not show which policy text it relied on.
Retrieval also makes every answer auditable (the cited policy ID is in the prompt) and lets the system refuse when nothing relevant is found, which a fine-tuned model cannot do reliably.
Where a trained model is the better tool: **ticket routing (Part C)** and **refund-risk scoring (Part B)**. These are fixed-label prediction tasks learned from many labelled examples
(900 tickets, 4,000 orders); there is no document to look up, and the patterns (which words signal a payment failure, how delay and rating combine into refund risk) are exactly what supervised training captures.
"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(report)
    print(hits.to_string(index=False))
    print(calib.to_string(index=False))
    print(hc[["top-1 policy", "top-1 score", "correct", "answer"]].to_string())


if __name__ == "__main__":
    main()
