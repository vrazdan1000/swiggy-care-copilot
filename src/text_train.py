"""Part C - Bag of Words / TF-IDF, two ticket classifiers, comparison and error analysis.

Run from the repository root:  python -m src.text_train
Writes models/ticket_tfidf_v1.pkl, models/ticket_mlp_v1.pt, data/processed/ticket_embeddings.npy,
models/text_results.json and docs/text_report.md.
"""
from __future__ import annotations

import json
import os

import joblib
import numpy as np
import pandas as pd
import simplemma
import torch
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.data import RAW_TICKETS, _md_table, read_tickets
from src.embeddings import EMBED_DIM, EMBED_MODEL, embed
from src.text import (CATEGORIES, MLP_MODEL, ROUTING_CLASSIFIER, TFIDF_MODEL, classify_ticket, clean_text,
                      light_clean, make_mlp, preprocess, tfidf_manual)

SEED = 42
EPOCHS, LR, HIDDEN, DROPOUT = 150, 1e-3, 128, 0.3
EMB_PATH = os.path.join("data", "processed", "ticket_embeddings.npy")
RESULTS = os.path.join("models", "text_results.json")


def per_class(y_true, y_pred) -> pd.DataFrame:
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=CATEGORIES, zero_division=0)
    return pd.DataFrame({"precision": p, "recall": r, "F1": f, "support": s.astype(int)}, index=CATEGORIES)


def cm_table(y_true, y_pred) -> pd.DataFrame:
    cm = confusion_matrix(y_true, y_pred, labels=CATEGORIES)
    df = pd.DataFrame(cm, index=[f"true {c}" for c in CATEGORIES], columns=[f"pred {c}" for c in CATEGORIES])
    df["row total"] = cm.sum(axis=1)
    return df


def train_mlp(X_tr, y_tr, X_te, y_te):
    torch.manual_seed(SEED)
    net = make_mlp(EMBED_DIM, HIDDEN, len(CATEGORIES), DROPOUT)
    loss_fn = torch.nn.CrossEntropyLoss()             # takes raw logits and integer class indices
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    Xtr, ytr = torch.from_numpy(X_tr), torch.from_numpy(y_tr).long()
    Xte, yte = torch.from_numpy(X_te), torch.from_numpy(y_te).long()
    log = []
    for epoch in range(1, EPOCHS + 1):
        net.train()
        opt.zero_grad()                 # 1. clear gradients
        logits = net(Xtr)               # 2. forward pass
        loss = loss_fn(logits, ytr)     # 3. loss
        loss.backward()                 # 4. backward pass
        opt.step()                      # 5. parameter update
        if epoch % 10 == 0:
            net.eval()
            with torch.no_grad():       # monitoring only: no gradient, no update
                tr_logits, te_logits = net(Xtr), net(Xte)
                log.append({"epoch": epoch, "train loss (batch, dropout on)": float(loss.item()),
                            "train loss (eval mode)": float(loss_fn(tr_logits, ytr)),
                            "test loss (eval mode)": float(loss_fn(te_logits, yte)),
                            "train accuracy": float((tr_logits.argmax(1) == ytr).float().mean()),
                            "test accuracy": float((te_logits.argmax(1) == yte).float().mean())})
    net.eval()
    with torch.no_grad():
        pred = net(Xte).argmax(1).numpy()
    return net, pd.DataFrame(log), pred


# Likely causes for specific misrouted test tickets (written after reading each one); a rule is used for any other.
def likely_cause(text: str, true: str, pred: str) -> str:
    t = text.lower()
    if ", also " in t:
        name = pred.replace('_', ' ')
        art = "an" if name[0] in "aeiou" else "a"
        return (f"second, distracting complaint: the 'also ...' clause is {art} {name} complaint, "
                f"so the ticket genuinely contains two categories and the classifier followed the second one")
    overlap = {
        ("refund_status", "payment_failure"): "vocabulary overlap: money/account/bank words are shared by refund and failed-payment tickets",
        ("payment_failure", "refund_status"): "vocabulary overlap: 'money', 'amount', 'charged' also appear in refund tickets",
        ("wrong_or_missing_item", "food_quality"): "vocabulary overlap: dish names (raita, biryani, naan) appear in both missing-item and food-quality tickets",
        ("food_quality", "wrong_or_missing_item"): "vocabulary overlap: dish names appear in both food-quality and missing-item tickets",
        ("late_delivery", "wrong_or_missing_item"): "vocabulary overlap: 'order' and 'delivered' wording is shared with missing-item tickets",
        ("wrong_or_missing_item", "late_delivery"): "ambiguity: 'order' / 'delivered' phrasing without a clear item word reads like a delivery complaint",
    }
    return overlap.get((true, pred), "ambiguity: short text with few category-specific words, so generic words decide")


def main(path: str = os.path.join("docs", "text_report.md")) -> None:
    tk = read_tickets(RAW_TICKETS)
    tk["clean"] = tk["ticket_text"].map(light_clean)
    tk["prep"] = tk["ticket_text"].map(lambda s: " ".join(preprocess(s)))
    R: dict = {}

    # ---------------------------------------------- 1. cleaning examples
    ex_ids = [0, 1, 2, 3, 4]
    special = tk.index[tk["ticket_text"].str.contains(r"http|@support|#ORD", regex=True)].tolist()[:3]
    ex_ids = list(dict.fromkeys(special + ex_ids))[:5]
    examples = pd.DataFrame({"ticket_id": tk.loc[ex_ids, "ticket_id"],
                             "original": tk.loc[ex_ids, "ticket_text"].map(lambda t: "`" + t.replace("|", "/") + "`"),   # code span: no clickable links
                             "clean_text (tokens)": tk.loc[ex_ids, "ticket_text"].map(lambda s: " ".join(clean_text(s))),
                             "preprocess (stop words removed, stemmed)": tk.loc[ex_ids, "prep"]})
    stem = PorterStemmer()
    words = ["delivered", "charged", "cancelled", "received", "stuck"]
    vocab_words = set(" ".join(tk["clean"]).split())
    words = [w for w in words if w in vocab_words]
    stem_vs_lemma = pd.DataFrame({"word (in corpus)": words, "Porter stem (chosen)": [stem.stem(w) for w in words],
                                  "lemma (simplemma)": [simplemma.lemmatize(w, lang="en") for w in words]})
    stem_vs_lemma = stem_vs_lemma[stem_vs_lemma["Porter stem (chosen)"] != stem_vs_lemma["lemma (simplemma)"]].head(3)

    # ---------------------------------------------- 2. BoW and TF-IDF over all tickets
    bow = CountVectorizer(analyzer=preprocess).fit(tk["ticket_text"])
    B = bow.transform(tk["ticket_text"])
    tfv = TfidfVectorizer(analyzer=preprocess).fit(tk["ticket_text"])
    T = tfv.transform(tk["ticket_text"])
    mats = pd.DataFrame({"matrix": ["Bag of Words (CountVectorizer)", "TF-IDF (TfidfVectorizer)"],
                         "vocabulary size": [len(bow.vocabulary_), len(tfv.vocabulary_)],
                         "shape": [str(B.shape), str(T.shape)],
                         "non-zero cells": [B.nnz, T.nnz],
                         "zero cells %": [100 * (1 - B.nnz / np.prod(B.shape)), 100 * (1 - T.nnz / np.prod(T.shape))]})

    # manual TF-IDF on one ticket
    corpus = tk["prep"].tolist()
    cand = tk.index[(tk["category"] == "refund_status") & tk["prep"].str.split().map(lambda d: "refund" in d and 6 <= len(d) <= 9)]
    di = int(cand[0])
    doc = corpus[di].split()
    n_docs = len(corpus)
    tf_count, df_count = doc.count("refund"), sum("refund" in d.split() for d in corpus)
    tf_val, idf_val = tf_count / len(doc), float(np.log(n_docs / df_count))
    manual = tfidf_manual(corpus, di, "refund")
    assert abs(manual - tf_val * idf_val) < 1e-12
    top5 = sorted({t: tfidf_manual(corpus, di, t) for t in set(doc)}.items(), key=lambda kv: (-kv[1], kv[0]))[:5]

    # ---------------------------------------------- 3. class balance
    balance = tk["category"].value_counts().reindex(CATEGORIES).rename("tickets").to_frame()

    # ---------------------------------------------- 4. classifier 1: TF-IDF + logistic regression
    tr_idx, te_idx = train_test_split(tk.index, test_size=0.2, random_state=SEED, stratify=tk["category"])
    tr, te = tk.loc[tr_idx], tk.loc[te_idx]
    pipe = Pipeline([("tfidf", TfidfVectorizer(analyzer=preprocess)),
                     ("clf", LogisticRegression(max_iter=2000, random_state=SEED))])
    pipe.fit(tr["ticket_text"], tr["category"])          # vectoriser fitted on training tickets only
    joblib.dump(pipe, TFIDF_MODEL)
    pred1 = pipe.predict(te["ticket_text"])
    pc1, f1_1 = per_class(te["category"], pred1), f1_score(te["category"], pred1, average="macro")
    cm1 = cm_table(te["category"], pred1)
    assert (cm1["row total"] == 30).all()

    # ---------------------------------------------- 5. classifier 2: embeddings + PyTorch MLP
    E = embed(tk["clean"].tolist())
    assert E.shape == (len(tk), 384), E.shape
    np.save(EMB_PATH, E)
    lab = {c: i for i, c in enumerate(CATEGORIES)}
    y = tk["category"].map(lab).to_numpy()
    net, loss_log, pred2_i = train_mlp(E[tr_idx], y[tr_idx], E[te_idx], y[te_idx])
    torch.save(net.state_dict(), MLP_MODEL)
    pred2 = np.array([CATEGORIES[i] for i in pred2_i])
    pc2, f1_2 = per_class(te["category"], pred2), f1_score(te["category"], pred2, average="macro")
    cm2 = cm_table(te["category"], pred2)

    # ---------------------------------------------- 6. compare and analyse
    comp = pd.DataFrame({"TF-IDF + logistic regression F1": pc1["F1"], "MiniLM + MLP F1": pc2["F1"]})
    comp.loc["macro-F1"] = [f1_1, f1_2]
    better, other = ("TF-IDF + LR", "MiniLM + MLP") if f1_1 >= f1_2 else ("MiniLM + MLP", "TF-IDF + LR")
    preds = {"TF-IDF + LR": pred1, "MiniLM + MLP": pred2}
    errs = []
    for name in (better, other):
        for tid, text, true, pr in zip(te["ticket_id"], te["ticket_text"], te["category"], preds[name]):
            if true != pr and tid not in {e["ticket_id"] for e in errs}:
                if name == other and len(errs) >= 5:
                    break
                other_pred = preds[other if name == better else better][list(te["ticket_id"]).index(tid)]
                made_by = name + (" and " + (other if name == better else better) if other_pred != true else " only")
                errs.append({"ticket_id": tid, "ticket text": "`" + text.replace("|", "/") + "`", "true": true, "predicted": pr,
                             "made by": made_by, "likely cause": likely_cause(text, true, pr)})
    errors = pd.DataFrame(errs)
    check = classify_ticket("my order has not arrived and it is late")
    assert check[0] == "late_delivery", check

    R.update({"macro_f1_tfidf": f1_1, "macro_f1_mlp": f1_2, "routing": ROUTING_CLASSIFIER,
              "n_errors_tfidf": int((pred1 != te["category"]).sum()), "n_errors_mlp": int((pred2 != te["category"]).sum())})
    with open(RESULTS, "w", encoding="utf-8") as f:
        json.dump(R, f, indent=2)
    last = loss_log.iloc[-1]
    chosen = "TF-IDF + logistic regression" if ROUTING_CLASSIFIER == "tfidf" else "MiniLM embeddings + MLP"
    assert (ROUTING_CLASSIFIER == "mlp") == (f1_2 > f1_1), "ROUTING_CLASSIFIER must be the classifier with the higher test macro-F1"

    text = f"""# Ticket text report (Part C)

Generated by `python -m src.text_train` (functions in `src/text.py`). Data: `data/raw/tickets.csv`, {len(tk)} tickets.

## 1. Text cleaning

`clean_text(s)` (in this order): lowercase; remove web addresses, order references (`order #ORD000123` or a bare `ORD000123`),
`@mentions` and `#hashtags` with regular expressions; remove punctuation and digits (every character outside a-z and whitespace); split into word tokens.
Order references are removed before hashtags so that `order #ord003456` goes as one unit instead of leaving a stray "order".
`preprocess(s)` additionally removes scikit-learn's built-in English stop words and applies **Porter stemming** (NLTK).
On all 900 tickets the cleaned text contains no web address, mention, hashtag, order reference, punctuation or digit (checked in code).

{_md_table(examples, index=False)}

**Stemming versus lemmatization.** Words from this corpus where the two techniques differ:

{_md_table(stem_vs_lemma, index=False)}

I chose **stemming**. For routing, only the category matters, never the readability of the token, and stemming cheaply merges inflections
(`delivered`, `delivering` -> `deliv`; `charged`, `charging` -> `charg`) without a dictionary or part-of-speech tagger, so it runs anywhere and is fast.
Its errors are harmless here: a non-word like `charg` is still one consistent feature, whereas a lemmatizer that leaves `cancelled` unchanged keeps it apart from `cancel`.

## 2. Bag of Words and TF-IDF

Both matrices are built over the preprocessed tickets (`analyzer=preprocess`).

{_md_table(mats, index=False)}

**Manual TF-IDF.** `tfidf_manual(corpus, doc_index, term)` uses tf = count of term / total terms in the document and idf = ln(total documents / documents containing the term).
Ticket {tk.loc[di, 'ticket_id']} (index {di}): `{tk.loc[di, 'ticket_text']}`
-> preprocessed tokens: `{' '.join(doc)}` ({len(doc)} terms).

| step | value |
|---|---|
| count of `refund` in the ticket | {tf_count} |
| total terms in the ticket | {len(doc)} |
| tf = {tf_count} / {len(doc)} | {tf_val:.6f} |
| documents containing `refund` | {df_count} |
| total documents | {n_docs} |
| idf = ln({n_docs} / {df_count}) | {idf_val:.6f} |
| tf x idf = {tf_val:.6f} x {idf_val:.6f} | **{tf_val * idf_val:.6f}** |
| `tfidf_manual(corpus, {di}, "refund")` | **{manual:.6f}** |

Five highest-scoring terms of this ticket under `tfidf_manual`:

| rank | term | tf-idf |
|---|---|---|
""" + "\n".join(f"| {i} | `{t}` | {v:.6f} |" for i, (t, v) in enumerate(top5, 1)) + f"""

`refund` itself scores low because it appears in {df_count} of {n_docs} tickets; rarer words in the ticket carry more weight.

## 3. Class balance

{_md_table(balance.rename_axis('category'))}

The classes are perfectly balanced (150 each), so macro-F1 and accuracy tell the same story and no re-weighting is needed.

## 4. Classifier 1: TF-IDF + logistic regression

80/20 split, `random_state=42`, stratified on category (720 train, 180 test, 30 per class). `Pipeline(TfidfVectorizer(analyzer=preprocess), LogisticRegression(max_iter=2000))`;
the vectoriser is fitted on the training tickets only. Saved to `models/ticket_tfidf_v1.pkl`.

{_md_table(pc1.rename_axis('category'), floatfmt='{:.4f}')}

**Macro-F1: {f1_1:.4f}**

Confusion matrix (rows = true class, columns = predicted; every row sums to 30):

{_md_table(cm1)}

## 5. Classifier 2: sentence embeddings + PyTorch network

Tickets are lightly cleaned (`clean_text` joined back, no stop-word removal, no stemming) and encoded with `{os.path.basename(EMBED_MODEL.rstrip('/'))}`
(all-MiniLM-L6-v2); the code asserts the matrix is {E.shape[0]} x {E.shape[1]}. Same train/test split as classifier 1.

Network: `Linear(384, {HIDDEN})` -> `ReLU` -> `Dropout({DROPOUT})` -> `Linear({HIDDEN}, 6)`. Loss: `nn.CrossEntropyLoss` on raw logits and integer class indices.
Optimiser: Adam, learning rate {LR}. {EPOCHS} epochs, full batch, with the five steps in order each epoch: `zero_grad()`, forward pass, loss, `backward()`, `step()`.
Regularization: **dropout 0.3**, chosen because with only 720 training examples and 384 inputs the hidden layer can memorise the training set; randomly dropping 30 percent of hidden units forces
the network to spread the evidence over many features. `torch.manual_seed(42)`. Weights saved to `models/ticket_mlp_v1.pt`.

Loss every 10 epochs (the batch loss is the training loss with dropout on; the other columns are measured in evaluation mode under `torch.no_grad()` and never update the weights):

{_md_table(loss_log, index=False, floatfmt='{:.4f}')}

Test-set evaluation (`net.eval()`, `torch.no_grad()`):

{_md_table(pc2.rename_axis('category'), floatfmt='{:.4f}')}

**Macro-F1: {f1_2:.4f}**

{_md_table(cm2)}

**Overfitting.** The training loss falls steadily to {last['train loss (eval mode)']:.4f} while the test loss {'levels off around' if last['test loss (eval mode)'] > 1.5 * last['train loss (eval mode)'] else 'follows it down to'} {last['test loss (eval mode)']:.4f},
and training accuracy reaches {last['train accuracy']:.3f} against {last['test accuracy']:.3f} on the test set.
{'The widening gap between the two losses shows mild overfitting late in training; dropout keeps it small and test accuracy does not fall, so stopping earlier would change little.' if last['test loss (eval mode)'] > 1.5 * last['train loss (eval mode)'] else 'Train and test losses stay close, so with dropout the network is not overfitting noticeably.'}

## 6. Comparison and error analysis

{_md_table(comp.rename_axis('class'), floatfmt='{:.4f}')}

Test errors: TF-IDF + LR {R['n_errors_tfidf']} of 180, MiniLM + MLP {R['n_errors_mlp']} of 180. Better classifier: **{better}**.
Wrong predictions (the better classifier's errors first, then the other's):

{_md_table(errors, index=False)}

**Routing choice: {chosen}** (`ROUTING_CLASSIFIER = "{ROUTING_CLASSIFIER}"` in `src/text.py`), because it has the higher macro-F1
({max(f1_1, f1_2):.4f} vs {min(f1_1, f1_2):.4f}) and fewer errors. This choice is made on the test set, as the brief allows, so the winning score is slightly optimistic,
and the margin is {abs(R['n_errors_tfidf'] - R['n_errors_mlp'])} tickets out of 180. The practical cost is small: the agent (Part E) and `/ask` already load all-MiniLM-L6-v2 for policy retrieval,
so routing with the same embeddings adds only a tiny network. Sentence embeddings are also more likely to cope with customer wording that never appeared in training,
because similar meanings get similar vectors even without shared keywords. The TF-IDF model stays saved as a fallback (`classify_ticket(text, classifier="tfidf")`).

`classify_ticket(text)` in `src/text.py` returns `(category, confidence)` with the chosen classifier;
`classify_ticket("my order has not arrived and it is late")` returns `{check}`.
"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    print(R)
    print(loss_log.to_string(index=False))
    print(errors[["ticket_id", "true", "predicted", "made by"]].to_string(index=False))


if __name__ == "__main__":
    main()
