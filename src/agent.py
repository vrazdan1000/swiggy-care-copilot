"""Part E - the care agent: Perceive -> Reason -> Act -> Observe, with tools and memory.

run_agent(message, session) returns {"answer", "trace", ...}; every trace entry has the keys
thought, action, action_input and observation.
"""
from __future__ import annotations

import re

from src.llm import MIN_SCORE, build_prompt, mock_llm
from src.memory import Memory
from src.text import classify_ticket
from src.tools import check_delay_compensation, get_order_details, predict_refund_risk, search_policy

ORDER_LIKE_RE = re.compile(r"\bORD\d+\b", flags=re.I)       # an order reference: ORD + digits (any count, any case)
ORDER_ID_RE = re.compile(r"^ORD\d{6}$")                     # well-formed: ORD + exactly six digits
LATENESS_RE = re.compile(r"\b(late|later|delay\w*|compensat\w*|credit|wait\w*|eta|not arrived|hasn'?t arrived|"
                         r"never (?:came|arrived|reached))\b", flags=re.I)
KEY_FACT_Q_RE = re.compile(r"\b(my name|who am i|which order|what order|where am i from|my city)\b", flags=re.I)
RECALL_Q_RE = re.compile(r"\b(what did i (?:ask|say|tell)|did i ask|i asked|asked (?:you )?(?:earlier|before)|"
                         r"earlier|previously|remind me what i)\b", flags=re.I)
QUESTION_RE = re.compile(r"\?|^\s*(what|how|when|where|why|who|which|can|could|is|are|do|does|will|should)\b", flags=re.I)

# The rule table (documented in docs/agent_report.md, generated from this list).
RULES = [
    ("V1", "message is empty or whitespace only", "refuse politely; no tool"),
    ("V2", "message contains an order reference (ORD...) that is not ORD + exactly six digits", "refuse politely; no tool"),
    ("R1", "message contains a well-formed order ID (any ticket class)", "get_order_details; if it returns an error (not found), refuse politely and call no other tool"),
    ("R2", "R1 found the order (any ticket class)", "check_delay_compensation"),
    ("R3", "no order ID in the message, a remembered last_order_id exists, and the message is about lateness or compensation "
           "(keywords late / delay / compensation / credit / wait / ETA / not arrived, or ticket class late_delivery with confidence >= 0.5)",
     "get_order_details and check_delay_compensation on the remembered ID"),
    ("R4", "an order was found by R1 or R3", "predict_refund_risk (risk is reported to care in the trace; the answer cites P01)"),
    ("M1", "no order ID; the message asks for the customer's own details (my name / which order / my city)", "no tool; answer from key facts, tagged [MEMORY]"),
    ("M2", "no order ID; the message asks what the customer asked or said earlier", "no tool; answer from vector-memory recall of the most similar past turn, tagged [MEMORY]"),
    ("G1", "no order ID and no question; the message only introduces the customer (name or city stated)", "no tool; greet using the key facts, tagged [MEMORY]"),
    ("P1", "anything else: a policy question (the ticket class only selects this path; it never blocks R1 to R4)",
     f"search_policy; answer from the top policy if its score >= MIN_SCORE ({MIN_SCORE}), otherwise 'No policy found for this question.'"),
]


def _entry(thought: str, action: str, action_input, observation) -> dict:
    return {"thought": thought, "action": action, "action_input": action_input, "observation": observation}


def perceive(message: str) -> dict:
    """Stage 1: raw text, order references found by regex, and the ticket class from classify_ticket."""
    text = message if isinstance(message, str) else ""
    refs = [m.group(0) for m in ORDER_LIKE_RE.finditer(text)]
    valid = [r for r in refs if ORDER_ID_RE.match(r)]
    category, conf = classify_ticket(text) if text.strip() else (None, 0.0)
    return {"text": text, "order_refs": refs, "order_id": valid[0] if valid else None,
            "malformed_ids": [r for r in refs if not ORDER_ID_RE.match(r)], "category": category,
            "confidence": round(conf, 4)}


def _comp_chunk(comp: dict) -> dict:
    d, amt = comp["delay_min"], comp["compensation_inr"]
    when = (f"delivered {d} minutes after the promised time" if d > 0 else
            f"delivered {abs(d)} minutes before the promised time" if d < 0 else "delivered exactly on time")
    if amt:
        rule = f"Under policy P01 you receive an INR {amt} wallet credit, added automatically within 24 hours."
    else:
        rule = "Under policy P01 no compensation applies, because credits start at a delay of 30 minutes."
    return {"tag": comp["policy_id"],
            "text": f"Tool result (check_delay_compensation): Order {comp['order_id']} was {when} "
                    f"(promised {comp['promised_eta_min']}, actual {comp['actual_delivery_min']} minutes), a delay of {d} minutes. {rule}"}


def _refusal(reason: str, perceived: dict) -> str:
    if reason == "empty":
        return "Sorry, your message was empty. Please type your question or your order ID (for example ORD000123) and I will help."
    if reason == "malformed":
        bad = perceived["malformed_ids"][0]
        return (f"Sorry, {bad} is not a valid order ID. Order IDs are ORD followed by exactly six digits, "
                f"for example ORD000123. Could you check it and send it again?")
    return (f"Sorry, I could not find order {perceived['order_id']}. Please check the order ID on your order "
            f"confirmation and send it again, and I will look into it.")


def run_agent(message: str, session: Memory | None = None) -> dict:
    """Handle one customer message. `session` is a Memory (one per conversation); a new one is made if None."""
    mem = session if session is not None else Memory()
    trace: list[dict] = []

    # ---------------- 1. Perceive
    P = perceive(message)
    trace.append(_entry("Perceive the message: extract order references by regex and classify the ticket.",
                        "perceive", {"message": P["text"]},
                        {k: P[k] for k in ("order_id", "malformed_ids", "category", "confidence")}))

    # ---------------- 2. Reason: validate before acting
    if not P["text"].strip():
        return _finish(mem, P, trace, "V1: the message is empty, so no tool is called.", _refusal("empty", P),
                       store_turn=False)
    if P["malformed_ids"]:
        return _finish(mem, P, trace, f"V2: {P['malformed_ids'][0]} is not ORD + six digits, so I refuse without calling any tool.",
                       _refusal("malformed", P))

    history, used_tokens, dropped = mem.history_for_prompt()      # buffer view of the earlier turns (<= 150 tokens)
    turn = mem.add_user_turn(P["text"])
    remembered = mem.fact("last_order_id")
    mem.update_key_facts(P["text"])
    recalled = mem.recall(P["text"], k=2, exclude_turn=turn)
    lateness = bool(LATENESS_RE.search(P["text"])) or (P["category"] == "late_delivery" and P["confidence"] >= 0.5)

    plan, rules = [], []
    order_id = P["order_id"]
    if order_id:
        rules += ["R1", "R2", "R4"]
        plan = ["get_order_details", "check_delay_compensation", "predict_refund_risk"]
    elif remembered and lateness:
        order_id = remembered
        rules += ["R3", "R4"]
        plan = ["get_order_details", "check_delay_compensation", "predict_refund_risk"]
    elif KEY_FACT_Q_RE.search(P["text"]):
        rules.append("M1")
    elif RECALL_Q_RE.search(P["text"]):
        rules.append("M2")
    elif (mem.fact("name") or mem.fact("city")) and not QUESTION_RE.search(P["text"]) and not P["order_refs"] \
            and re.search(r"\b(i am|i'm|my name is|from)\b", P["text"], flags=re.I):
        rules.append("G1")
    else:
        rules.append("P1")
        plan = ["search_policy"]
    thought = (f"Ticket class {P['category']} ({P['confidence']:.2f}). "
               + (f"Order {order_id} {'from the message' if P['order_id'] else 'remembered from an earlier turn'}; " if order_id else "No order ID; ")
               + f"rules {', '.join(rules)} -> " + (", ".join(plan) if plan else "no tool") + ".")
    trace.append(_entry(thought, "reason", {"rules": rules, "plan": plan},
                        {"buffer_tokens": used_tokens, "older_turns_dropped": dropped}))

    # ---------------- 3. Act and 4. Observe
    extra = [{"tag": "MEMORY", "text": mem.key_facts_text()}] + [
        {"tag": "MEMORY", "text": f"Recalled turn {r['turn']} (similarity {r['score']:.2f}): {r['text']}"} for r in recalled]
    chunks, sufficient = [], True

    if order_id:
        details = get_order_details(order_id)
        trace.append(_entry(f"Look up {order_id} before anything else.", "get_order_details", {"order_id": order_id}, details))
        if "error" in details:
            P_nf = dict(P, order_id=order_id)
            return _finish(mem, P_nf, trace, "R1: the order was not found, so no other tool is called.",
                           _refusal("not_found", P_nf), turn=turn, extra_info=(used_tokens, dropped, recalled))
        comp = check_delay_compensation(order_id)
        trace.append(_entry("Apply policy P01 to the delay.", "check_delay_compensation", {"order_id": order_id}, comp))
        risk = predict_refund_risk(order_id)
        trace.append(_entry("Score refund risk so care can act proactively.", "predict_refund_risk", {"order_id": order_id}, risk))
        chunks = [_comp_chunk(comp),
                  {"tag": "TOOL:get_order_details", "text": str(details)},
                  {"tag": "TOOL:predict_refund_risk", "text": str(risk)}]
    elif "M1" in rules:
        name, oid, city = mem.fact("name"), mem.fact("last_order_id"), mem.fact("city")
        parts = [f"Your name is {name}" if name else "You have not told me your name yet",
                 f"the order you complained about is {oid}" if oid else "you have not mentioned an order yet"]
        chunks = [{"tag": "MEMORY", "text": f"{parts[0]}, and {parts[1]}" + (f" (city: {city})." if city else ".")}]
        trace.append(_entry("Answer from the key-facts memory.", "read_key_facts", {}, dict(mem.key_facts)))
    elif "M2" in rules:
        if recalled:
            top = recalled[0]
            chunks = [{"tag": "MEMORY", "text": f"Earlier, in turn {top['turn']}, you asked: \"{top['text']}\" "
                                                f"(recalled from vector memory, similarity {top['score']:.2f})."}]
        else:
            chunks = [{"tag": "MEMORY", "text": "You have not asked me anything earlier in this conversation."}]
        trace.append(_entry("Recall the most similar earlier turn from vector memory.", "recall_vector_memory",
                            {"query": P["text"], "k": 2}, recalled))
    elif "G1" in rules:
        name, city = mem.fact("name"), mem.fact("city")
        chunks = [{"tag": "MEMORY", "text": f"Hello {name or 'there'}{' from ' + city if city else ''}! "
                                            f"How can I help you with your order today?"}]
        trace.append(_entry("Greet the customer using the key facts just stored.", "read_key_facts", {}, dict(mem.key_facts)))
    else:
        res = search_policy(P["text"])
        trace.append(_entry("Look up the care policy that answers the question.", "search_policy", {"query": P["text"]}, res))
        hits = res.get("results", [])
        sufficient = bool(hits) and hits[0]["score"] >= MIN_SCORE
        chunks = [{"tag": h["policy_id"], "text": h["text"]} for h in hits]

    prompt = build_prompt(P["text"], chunks, history=history, sufficient=sufficient, extra=extra)
    answer = mock_llm(prompt)
    trace.append(_entry("Write the answer from the first context chunk via the mock LLM.", "mock_llm",
                        {"prompt_chars": len(prompt)}, answer))
    mem.add_ai_turn(answer)
    return {"answer": answer, "trace": trace, "tools_called": [t["action"] for t in trace if t["action"] in TOOL_NAMES],
            "category": P["category"], "rules": rules, "turn": turn, "buffer_tokens": used_tokens,
            "older_turns_dropped": dropped, "recalled": recalled, "prompt": prompt, "key_facts": dict(mem.key_facts)}


TOOL_NAMES = {"get_order_details", "check_delay_compensation", "predict_refund_risk", "search_policy"}


def _finish(mem: Memory, P: dict, trace: list, thought: str, answer: str, store_turn: bool = True,
            turn: int | None = None, extra_info=None) -> dict:
    """Polite refusal without the mock LLM. Malformed-ID messages are still remembered as turns."""
    if store_turn and turn is None:
        turn = mem.add_user_turn(P["text"])
    if store_turn:
        mem.add_ai_turn(answer)
    used, dropped, recalled = extra_info or (mem.history_for_prompt()[1], mem.history_for_prompt()[2], [])
    trace.append(_entry(thought, "refuse", {}, answer))
    return {"answer": answer, "trace": trace, "tools_called": [t["action"] for t in trace if t["action"] in TOOL_NAMES],
            "category": P["category"], "rules": [thought.split(":")[0]], "turn": turn, "buffer_tokens": used,
            "older_turns_dropped": dropped, "recalled": recalled, "prompt": None, "key_facts": dict(mem.key_facts)}
