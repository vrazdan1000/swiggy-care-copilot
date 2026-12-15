"""Acceptance-criteria checks for every Part of the brief, run against the committed files and the code.

Run from the repository root (after the reproduction commands in README.md):
    python tests/check_acceptance.py
Prints one FAIL line per failed check and a final count; exits with status 1 if any check fails.
"""
import ast, shutil, tempfile, json, math, os, re, subprocess, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.getcwd())
fails, passes = [], 0
def ok(cond, msg):
    global passes
    if cond: passes += 1
    else: fails.append(msg); print("FAIL:", msg)

# ---------------- Part A
req = ["README.md","requirements.txt","app.py","data/raw","data/processed","notebooks","src/generate_data.py","src/data.py",
       "src/features.py","src/segments.py","src/train.py","src/predict.py","src/text.py","src/rag.py","src/llm.py","src/tools.py",
       "src/memory.py","src/agent.py","models","models/model_registry.md","prompts/system_prompt.md","docs/data_audit.md",
       "docs/eda_findings.md","docs/modelling_report.md","docs/text_report.md","docs/rag_report.md","docs/agent_report.md","docs/api_log.md"]
for p in req: ok(os.path.exists(p), f"missing {p}")
reqs = [l.strip() for l in open("requirements.txt") if l.strip()]
ok(all(re.match(r"^[A-Za-z0-9_.\-]+==\d[\w.]*$", l) for l in reqs), "requirements not all pinned")
pinned = {l.split("==")[0].lower() for l in reqs}
imap = {"sklearn":"scikit-learn","sentence_transformers":"sentence-transformers"}
std = set(sys.stdlib_module_names)
used = set()
for root in ["src", "."]:
    for f in os.listdir(root):
        if f.endswith(".py"):
            tree = ast.parse(open(os.path.join(root, f)).read())
            for n in ast.walk(tree):
                if isinstance(n, ast.Import): used |= {a.name.split(".")[0] for a in n.names}
                if isinstance(n, ast.ImportFrom) and n.module and n.level == 0: used.add(n.module.split(".")[0])
third = {imap.get(u, u).lower() for u in used if u not in std and u not in ("src", "app", "__future__")}
ok(third <= pinned, f"unpinned imports: {third - pinned}")
readme = open("README.md").read()
for h in ["Overview","Setup","How to reproduce","Repository layout","Versions used","Results summary","Model card",
          "Monitoring and retraining","Versioning","Responsible AI checklist"]:
    ok(re.search(rf"^## {h}\s*$", readme, re.M) is not None, f"README heading {h}")
ok(re.search(r"https?://", readme) is None, "README contains a link")
ok(sorted(os.listdir("data/raw")) == ["orders.csv","policies.md","tickets.csv"], "data/raw has extra files")
log = subprocess.run(["git","log","--format=%s","main"], capture_output=True, text=True).stdout.splitlines()
ok(len(log) >= 15, f"only {len(log)} commits")
for part in "ABCDEF": ok(any(f"Part {part}" in m for m in log), f"no commit names Part {part}")
ok(not any(m.strip().lower() in ("update","changes","wip") for m in log), "vague commit message")
branch = subprocess.run(["git","branch","--show-current"], capture_output=True, text=True).stdout.strip()
ok(branch == "main", f"branch is {branch}")
# data/raw is exactly what the generator writes: re-run it in a temporary folder and compare bytes
tmp = tempfile.mkdtemp()
os.makedirs(os.path.join(tmp, "src"))
shutil.copy("src/generate_data.py", os.path.join(tmp, "src"))
subprocess.run([sys.executable, "src/generate_data.py"], cwd=tmp, check=True, capture_output=True)
for f in ["orders.csv", "tickets.csv", "policies.md"]:
    ok(open(os.path.join(tmp, "data", "raw", f), "rb").read() == open(os.path.join("data", "raw", f), "rb").read(),
       f"data/raw/{f} differs from the generator output")
shutil.rmtree(tmp)
audit = open("docs/data_audit.md").read()
ok("4,080 x 21" in audit and "| fully duplicated rows | 80 |" in audit, "audit shape/duplicates")
ok("| restaurant_rating | float64 | 169 | 165 |" in audit and "| customer_age | float64 | 195 | 189 |" in audit, "audit missing counts")
eda = open("docs/eda_findings.md").read()
for s in ["## (a)","## (b)","## (c)","## (d)"]: ok(s in eda, f"eda {s}")
from src.data import clean_orders, read_orders, audit_orders
raw = read_orders("data/raw/orders.csv")
a = audit_orders(raw); ok(a["n_duplicates"] == 80 and a["shape"] == (4080, 21), "audit_orders")
cl = clean_orders(raw, params_path=None)
ok(len(cl) == 4000 and cl.isna().sum().sum() == 0 and cl.order_id.is_unique, "clean_orders")
ok(int(cl.is_high_value_order.sum()) == 410, "high value flags")
from src.features import build_features
fe = build_features(cl)
need = ["order_month","order_dayofweek","is_weekend","delay_min","delay_ratio","value_per_item","distance_band",
        "membership_level_code","customer_id","order_id","refund_requested"]
ok(all(c in fe for c in need), "features missing")
ok(any(c.startswith("city_tier_") for c in fe) and any(c.startswith("cuisine_category_") for c in fe)
   and any(c.startswith("payment_mode_") for c in fe) and any(c.startswith("weather_") for c in fe), "one-hot missing")
ok(fe.distance_band.notna().all() and (fe.distance_band != "nan").all(), "distance band NaN")
m = cl.membership_level.map({"Basic":0,"Silver":1,"Gold":2})
ok((fe.membership_level_code == m).all(), "membership order")
# eda numbers spot check
d = raw.drop_duplicates()
ok(f"| order_value_inr | 95.00 | 245.00 | 311.00 | 429.00 | 8874.00 |" in eda, "eda five-number for order value")
ok(f"| Tier-2 | 817 | 107 | {d[d.city_tier=='Tier-2'].refund_requested.mean()*100:.2f} |" in eda, "eda tier refund rate")

# ---------------- Part B
from src.predict import load_model, RISK_THRESHOLD, predict_one, predict_batch
ok(load_model("v1") is not None and load_model("v2") is not None, "load_model")
R = json.load(open("models/train_results.json"))
tt = pd.DataFrame(R["threshold_table"])
ok(RISK_THRESHOLD == tt.loc[tt.cost_INR.idxmin(), "threshold"], "RISK_THRESHOLD not cheapest")
# recompute threshold table independently from model_v2
from sklearn.model_selection import train_test_split
from src.features import model_matrix
om = pd.read_csv("data/processed/orders_model.csv")
X = model_matrix(om, 3); y = om.refund_requested
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
ok(len(yte) == 800 and int(yte.sum()) == 85, "split counts")
p = load_model("v2").predict_proba(Xte[load_model("v2").feature_names_in_])[:, 1]
for row in R["threshold_table"]:
    yh = (p >= row["threshold"]).astype(int)
    fp = int(((yh == 1) & (yte == 0)).sum()); fn = int(((yh == 0) & (yte == 1)).sum())
    ok(fp == row["FP"] and fn == row["FN"] and 15*fp + 120*fn == row["cost_INR"], f"threshold row {row['threshold']}")
from sklearn.metrics import roc_auc_score
auc2 = roc_auc_score(yte, p)
reg = open("models/model_registry.md").read()
ok(f"{auc2:.4f}" in reg and "model_v1.pkl" in reg and "model_v2.pkl" in reg, "registry v2 AUC")
p1 = load_model("v1").predict_proba(Xte[load_model("v1").feature_names_in_])[:, 1]
ok(f"{roc_auc_score(yte, p1):.4f}" in reg, "registry v1 AUC")
mr = open("docs/modelling_report.md").read()
for s in ["silhouette","Segment profile","always predicts","confusion matrix","CV ROC AUC","Tuning","Decision threshold",
          "L1","permutation","Fairness","Versioning","limitation" ]:
    ok(s.lower() in mr.lower(), f"modelling report lacks {s}")
ok(f"{auc2:.4f}" in mr, "report champion AUC")
segs = pd.read_csv("data/processed/customer_segments.csv"); ok(len(segs) == 1048, "segments rows")

# ---------------- Part C
from src.text import clean_text, tfidf_manual, classify_ticket, preprocess
tk = pd.read_csv("data/raw/tickets.csv")
badc = 0
for s in tk.ticket_text:
    out = " ".join(clean_text(s))
    if re.search(r"http|www\.|@|#|ord\d|[^a-z ]", out): badc += 1
ok(badc == 0, f"clean_text leaves junk in {badc}")
tr_ = open("docs/text_report.md").read()
mm = re.search(r"`tfidf_manual\(corpus, (\d+), \"refund\"\)` \| \*\*([\d.]+)\*\*", tr_)
corpus = [" ".join(preprocess(s)) for s in tk.ticket_text]
val = tfidf_manual(corpus, int(mm.group(1)), "refund")
docw = corpus[int(mm.group(1))].split(); dfc = sum("refund" in c.split() for c in corpus)
ok(abs(val - docw.count("refund")/len(docw)*math.log(900/dfc)) < 1e-12 and abs(val - float(mm.group(2))) < 1e-4, "tfidf_manual")
TR = json.load(open("models/text_results.json"))
ok(TR["macro_f1_tfidf"] >= 0.85, "tfidf macro-F1 < 0.85")
for blk in re.findall(r"\| true \w+ \|[^\n]*", tr_):
    ok(blk.strip().endswith("| 30 |"), "CM row sum not 30")
ok(len(re.findall(r"\| true \w+", tr_)) == 12, "two 6x6 confusion matrices")
loss_rows = re.findall(r"^\| (\d+) \| [\d.]+ \| [\d.]+ \| [\d.]+ \|", tr_, re.M)
ok(len(loss_rows) >= 10, "loss table")
ok(classify_ticket("my order has not arrived and it is late")[0] == "late_delivery", "classify_ticket check")
ok(len(re.findall(r"^\| T\d{4} \|", tr_, re.M)) >= 5, "error analysis rows")
import torch
sd = torch.load("models/ticket_mlp_v1.pt", weights_only=True)
ok(sum(1 for k in sd if k.endswith("weight") and sd[k].dim() == 2) >= 2, "MLP linear layers")
src_tt = open("src/text_train.py").read()
ok(src_tt.index("opt.zero_grad()") < src_tt.index("logits = net(Xtr)") < src_tt.index("loss = loss_fn(") < src_tt.index("loss.backward()") < src_tt.index("opt.step()"), "five-step order")

# ---------------- Part D
from src.rag import section_chunks, fixed_chunks, read_policies, cosine_sim, retrieve
from src.llm import build_prompt, mock_llm, answer, MIN_SCORE
txt = read_policies(); sc = section_chunks(txt)
ok(len(sc) == 12 and all(c["policy_id"] == f"P{i:02d}" for i, c in enumerate(sc, 1)), "section chunks")
from sklearn.metrics.pairwise import cosine_similarity
rng = np.random.default_rng(0); A = rng.normal(size=(25, 384)); B = rng.normal(size=(25, 384))
ok(max(abs(cosine_sim(a, b) - cosine_similarity([a], [b])[0, 0]) for a, b in zip(A, B)) < 1e-6, "cosine_sim")
r = retrieve("How long does a card refund take?", k=3)
ok([x["score"] for x in r] == sorted([x["score"] for x in r], reverse=True) and r[0]["chunk_id"] == "P02", "retrieve order")
pr = build_prompt("q?", [{"tag": "P05", "text": "x"}], [])
for s in ["## Goal","## Context","## Constraint","## Format","## Example"]: ok(s in pr, f"prompt lacks {s}")
ok(pr.count("Example 1") == 1 and pr.count("Example 2") == 1 and "[P05]" in pr, "prompt examples/tag")
ok(mock_llm(pr) == mock_llm(pr), "mock deterministic")
for q in ["What is the capital of Australia?", "Recommend a good laptop under 60000 rupees", "How do I invest in mutual funds?"]:
    ok(answer(q) == "No policy found for this question.", f"OOS not refused: {q}")
llm_src = open("src/llm.py").read()
ok(not re.search(r"requests|httpx|urllib|openai|anthropic", llm_src), "llm.py references a network client")
RG = json.load(open("models/rag_results.json"))
rr = open("docs/rag_report.md").read()
ok("wrongly refused by the threshold: **0**" in rr, "wrongly refused reported")
lines = [l for l in open("data/processed/policy_store_sections.jsonl")]
e0 = json.loads(lines[0]); ok(len(lines) == 12 and {"chunk_id","text","vector"} <= set(e0) and len(e0["vector"]) == 384, "store format")

# ---------------- Part E
import inspect
from src import tools
for fn in ["get_order_details","check_delay_compensation","predict_refund_risk","search_policy"]:
    ok(inspect.getdoc(getattr(tools, fn)) is not None, f"{fn} docstring")
ok("error" in tools.get_order_details("ORD00026") and "error" in tools.get_order_details("ORD999999"), "tool errors")
ok("error" in tools.check_delay_compensation("BAD") and "error" in tools.predict_refund_risk("ORD999999"), "tool errors 2")
g = tools.get_order_details("ORD000266")
ok({"order_id","city","payment_mode","promised_eta_min","actual_delivery_min","delay_min","order_value_inr","membership_level"} <= set(g), "order keys")
for oid, dl, amt in [("ORD000266",104,100),("ORD000047",58,50),("ORD000009",30,50),("ORD000001",29,0),("ORD000002",8,0)]:
    c = tools.check_delay_compensation(oid); ok(c["delay_min"] == dl and c["compensation_inr"] == amt and c["policy_id"] == "P01", f"P01 {oid}")
from src.agent import run_agent
from src.memory import Memory, MAX_CONTEXT_TOKENS
ok(MAX_CONTEXT_TOKENS == 150, "token cap")
for msg, tools_exp in [("Where is ORD00026?", []), ("   ", []), ("", []), ("ORD999999 never reached me", ["get_order_details"])]:
    res = run_agent(msg, Memory())
    ok(res["tools_called"] == tools_exp and res["answer"].startswith("Sorry"), f"validation {msg!r}")
    ok(all({"thought","action","action_input","observation"} <= set(t) for t in res["trace"]), "trace keys")
res = run_agent("How long does a card refund take?", Memory()); ok(res["tools_called"] == ["search_policy"] and res["answer"].endswith("[P02]"), "scenario 8")
ar = open("docs/agent_report.md").read()
ok(ar.count("| yes |") >= 8 and "8 of 8 scenarios match" in ar, "scenario table")
ok(all(f"| {i} |" in ar for i in range(1, 13)), "transcript turns")
toks = [int(x) for x in re.findall(r"^\| \d+ \| .*? \| (\d+) \| (?:yes|no) \|", ar, re.M)]
ok(len(toks) == 12 and max(toks) <= 150, f"buffer tokens {toks}")
ok("Your name is Aarav, and the order you complained about is ORD000266" in ar, "turn 11")
ok("in turn 6, you asked" in ar and "registered mobile number" in ar, "turn 12")
rules_doc = re.findall(r"^\| (V1|V2|R1|R2|R3|R4|M1|M2|G1|P1) \|", ar, re.M)
ok(len(rules_doc) == 10, "rule table documented")
ok("Single agent or several" in ar, "single vs multi")

# ---------------- Part F
appsrc = open("app.py").read()
for dec in ['@app.get("/health")','@app.post("/predict-risk"','@app.post("/triage"','@app.post("/ask"']: ok(dec in appsrc, f"endpoint {dec}")
from fastapi.testclient import TestClient
import app as APP
c = TestClient(APP.app)
ok(c.get("/health").json()["model_version"] == "v2", "health")
ok(c.post("/predict-risk", json={"order_id": "x"}).status_code == 422, "predict-risk rejects")
ok(c.post("/triage", json={"text": ""}).status_code == 422, "triage rejects")
ok(c.post("/ask", json={"message": "hi"}).status_code == 422, "ask rejects")
api = open("docs/api_log.md").read()
for pth in ["/predict-risk","/triage","/ask"]:
    n = len(re.findall(rf"\*\*POST {re.escape(pth)}\*\* -> HTTP \d+ in \*\*[\d.]+ ms\*\*", api))
    nrej = len(re.findall(rf"\*\*POST {re.escape(pth)}\*\* -> HTTP 4\d\d", api))
    ok(n >= 3 and nrej >= 1, f"api log {pth}: {n} pairs, {nrej} rejections")
ok("uvicorn app:app --host 127.0.0.1 --port 8000" in api and "time per order (ms)" in api, "api log start cmd/timing")
clean = pd.read_csv("data/processed/orders_clean.csv")
bo = predict_batch("data/processed/orders_clean.csv", os.path.join(tempfile.gettempdir(), "pb.csv"))
idx = list(range(0, 4000, 200))
one = np.array([predict_one(clean.iloc[i].drop(labels=["refund_requested"]).to_dict()) for i in idx])
ok(np.max(np.abs(bo.risk_probability.to_numpy()[idx] - one)) <= 1e-9, "batch vs one")
ok(np.max(np.abs(pd.read_csv(os.path.join(tempfile.gettempdir(), "pb.csv")).risk_probability.to_numpy()[idx] - one)) <= 1e-6, "csv vs one")
# README numbers match reports
for v in ["0.7875", "0.4086", "0.9500", "0.9722", "10 / 12 (83.3%)", "5 / 12 (41.7%)", "8 / 8"]: ok(v in readme, f"README lacks {v}")
for item in ["Data representativeness","Missing data and outliers handled","Bias evaluated on all groups","Stability under cross-validation",
             "Explainability","Privacy","Human oversight for high-risk decisions","Continuous monitoring"]:
    ok(re.search(rf"^\| {re.escape(item)} \| \*?\*?(met|not met)", readme, re.M) is not None, f"checklist {item}")
ok(len(re.findall(r"^\| [a-z ().-]+ \| .* \| .*(trigger|above|below|outside|moves|changes|falls).* \|$", readme[readme.index("## Monitoring"):readme.index("## Versioning")], re.M)) >= 3, "monitoring triggers")
# secrets
grep = subprocess.run(["git","grep","-nIiE","(api[_-]?key|secret|password|token)\\s*[:=]\\s*['\"][^'\"]{8,}"], capture_output=True, text=True).stdout
ok(grep.strip() == "", f"possible secret: {grep[:200]}")
print(f"\n{passes} checks passed, {len(fails)} failed")
sys.exit(1 if fails else 0)
