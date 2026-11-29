#!/usr/bin/env python3
"""Arabic sentiment path evaluation — translation vs native scoring.

Scores a labelled set of REAL Arabic EGX headlines
(samples/arabic_eval_set.json; labels by hand-checkable financial
meaning, trap patterns tagged) through every candidate path:

  A. translation path — gtx Arabic->English + ProsusAI/finbert
     (the production path in fetch_headlines.py)
  B. native candidates — Arabic/multilingual models scoring the
     Arabic original directly:
       - cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual
         (the native leg news-disclosure already runs)
       - CAMeL-Lab/bert-base-arabic-camelbert-mix-sentiment
       - CAMeL-Lab/bert-base-arabic-camelbert-msa-sentiment

Promotion rule (Muhammad, 2026-11-29): a native path takes FIRST
place in the fallback ladder only when its accuracy on this set is
>= the translation path's. Otherwise translation stays first and the
native path keeps improving. The per-item output
(results/arabic_eval_results.json) logs BOTH paths' scores — the
growing dataset for that improvement.

Usage: python scripts/eval_arabic_paths.py [--eval samples/arabic_eval_set.json]
"""
import argparse, json, os, sys
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_headlines import translate_ar_en  # noqa: E402

LABELS = ("positive", "negative", "neutral")
NATIVE_MODELS = [
    "cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual",
    "CAMeL-Lab/bert-base-arabic-camelbert-mix-sentiment",
    "CAMeL-Lab/bert-base-arabic-camelbert-msa-sentiment",
]
FINBERT = "ProsusAI/finbert"


def norm_label(raw):
    lab = str(raw).lower()
    if "pos" in lab:
        return "positive"
    if "neg" in lab:
        return "negative"
    return "neutral"


def score_with_model(model_id, texts):
    """Return (preds, probs) using the model's own id2label."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    import torch
    tok = AutoTokenizer.from_pretrained(model_id)
    mdl = AutoModelForSequenceClassification.from_pretrained(model_id)
    mdl.eval()
    id2label = {int(k): str(v) for k, v in (mdl.config.id2label or {}).items()}
    preds, probs = [], []
    with torch.no_grad():
        for t in texts:
            enc = tok(t, return_tensors="pt", truncation=True, max_length=128)
            p = torch.softmax(mdl(**enc).logits, dim=1)[0].tolist()
            agg = {lab: 0.0 for lab in LABELS}
            for i, v in enumerate(p):
                agg[norm_label(id2label.get(i, ""))] += float(v)
            probs.append(agg)
            preds.append(max(agg, key=agg.get))
    return preds, probs


def accuracy(golds, preds, idxs=None):
    idxs = idxs if idxs is not None else range(len(golds))
    ok = sum(1 for i in idxs if preds[i] == golds[i])
    n = len(list(idxs))
    return round(ok / n, 4) if n else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default="samples/arabic_eval_set.json")
    ap.add_argument("--out", default="results/arabic_eval_results.json")
    args = ap.parse_args()

    items = json.loads(Path(args.eval).read_text(encoding="utf-8"))
    golds = [i["label"] for i in items]
    titles = [i["title"] for i in items]
    trap_idx = [k for k, i in enumerate(items) if i.get("trap")]
    print(f"eval set: {len(items)} items, {len(trap_idx)} trap-tagged")

    # Path A: translate (production gtx route), then FinBERT.
    translations, tr_failed = [], []
    for t in titles:
        en = translate_ar_en(t)
        translations.append(en)
        if en is None:
            tr_failed.append(t)
    print(f"translations: {len(titles) - len(tr_failed)}/{len(titles)} ok")
    scoreable = [k for k, en in enumerate(translations) if en]
    a_preds = [None] * len(items)
    a_probs = [None] * len(items)
    if scoreable:
        preds, probs = score_with_model(
            FINBERT, [translations[k] for k in scoreable])
        for k, pr, pb in zip(scoreable, preds, probs):
            a_preds[k] = pr
            a_probs[k] = pb
    a_acc = accuracy(golds, a_preds, scoreable)
    a_trap = accuracy(golds, a_preds,
                      [k for k in trap_idx if a_preds[k] is not None])
    print(f"path A translate+finbert: accuracy {a_acc} (traps {a_trap})")

    # Path B: native candidates on the Arabic originals.
    native = {}
    for model_id in NATIVE_MODELS:
        name = model_id.split("/")[-1]
        try:
            preds, probs = score_with_model(model_id, titles)
        except Exception as e:
            print(f"path B {name}: FAILED to load/score: {e}")
            native[model_id] = {"error": str(e)[:200]}
            continue
        acc = accuracy(golds, preds)
        tacc = accuracy(golds, preds, trap_idx)
        native[model_id] = {"accuracy": acc, "trap_accuracy": tacc,
                            "preds": preds, "probs": probs}
        print(f"path B {name}: accuracy {acc} (traps {tacc})")

    best_native = None
    for model_id, r in native.items():
        if "accuracy" in r and (best_native is None
                                or r["accuracy"] > native[best_native]["accuracy"]):
            best_native = model_id
    promoted = bool(best_native and a_acc is not None
                    and native[best_native]["accuracy"] >= a_acc)
    ladder_first = best_native if promoted else "translate+finbert"
    print(f"ladder first place: {ladder_first} "
          f"(native promoted: {promoted})")

    out = {
        "eval_set": args.eval,
        "set_size": len(items),
        "trap_count": len(trap_idx),
        "translation_path": {"model": FINBERT, "accuracy": a_acc,
                             "trap_accuracy": a_trap,
                             "translation_failures": len(tr_failed)},
        "native_paths": {m: {k: v for k, v in r.items()
                             if k not in ("preds", "probs")}
                         for m, r in native.items()},
        "best_native": best_native,
        "native_promoted": promoted,
        "ladder_first": ladder_first,
        "items": [
            {"title": it["title"], "gold": it["label"], "trap": it.get("trap"),
             "translation": translations[k],
             "translate_finbert_pred": a_preds[k],
             "translate_finbert_probs": a_probs[k],
             "native": {m: ({"pred": native[m]["preds"][k],
                             "probs": native[m]["probs"][k]}
                            if "preds" in native.get(m, {}) else None)
                        for m in NATIVE_MODELS}}
            for k, it in enumerate(items)
        ],
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1, ensure_ascii=False),
                              encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
