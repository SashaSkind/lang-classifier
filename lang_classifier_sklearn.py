# lang_classifier_sklearn.py
# Train/Eval/Serve a language classifier (TF-IDF + NB/LogReg)
# CSV mode: expects columns text,language
# HF mode: uses papluca/language-identification (labels->language)
#
# Examples:
#   # HF (no CSVs):
#   python lang_classifier_sklearn.py train --use_hf --model_dir ./artifacts_sklearn
#   python lang_classifier_sklearn.py eval  --use_hf --hf_split test --model_dir ./artifacts_sklearn
#   python lang_classifier_sklearn.py serve --model_dir ./artifacts_sklearn
#
#   # CSV:
#   python lang_classifier_sklearn.py train --data data.csv --model_dir ./artifacts_sklearn
#   python lang_classifier_sklearn.py eval  --data test.csv --model_dir ./artifacts_sklearn

import argparse
from pathlib import Path
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from datasets import load_dataset


# -----------------------------
# Data helpers
# -----------------------------
def load_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if "text" not in df.columns or "language" not in df.columns:
        raise ValueError("CSV must contain 'text' and 'language' columns.")
    return df.dropna(subset=["text", "language"])


def load_hf_split(dataset_name: str, split: str) -> pd.DataFrame:
    """
    Loads an HF split and returns a pandas DataFrame with columns: text, language
    HF column is 'labels' -> we rename to 'language' for compatibility.
    """
    ds = load_dataset(dataset_name, split=split)
    df = ds.to_pandas().rename(columns={"labels": "language"})
    df = df.dropna(subset=["text", "language"])
    return df


def load_hf_train_val(dataset_name: str,
                      train_split: str = "train",
                      eval_split: str = "validation"):
    df_train = load_hf_split(dataset_name, train_split)
    df_eval  = load_hf_split(dataset_name, eval_split)
    return df_train, df_eval


# -----------------------------
# Modeling
# -----------------------------
def make_pipeline(model_name="nb", max_features=5000, ngram_max=2) -> Pipeline:
    vec = TfidfVectorizer(
        ngram_range=(1, ngram_max),
        max_features=max_features,
        lowercase=True,
        strip_accents="unicode",
    )
    if model_name == "nb":
        clf = MultinomialNB()
    elif model_name == "logreg":
        clf = LogisticRegression(max_iter=2000, solver="lbfgs")
    else:
        raise ValueError("model_name must be 'nb' or 'logreg'")
    return Pipeline([("tfidf", vec), ("clf", clf)])


# -----------------------------
# Commands
# -----------------------------
def train_cmd(data_csv: str | None,
              model_dir: str,
              model_name: str = "nb",
              use_hf: bool = False,
              hf_name: str = "papluca/language-identification",
              hf_train_split: str = "train",
              hf_eval_split: str = "validation"):
    if use_hf:
        df_train, df_eval = load_hf_train_val(hf_name, hf_train_split, hf_eval_split)
        X_train, y_train = df_train["text"], df_train["language"]
        X_test,  y_test  = df_eval["text"],  df_eval["language"]
        label_source = pd.concat([y_train, y_test], axis=0)
    else:
        if not data_csv:
            raise ValueError("--data is required in CSV mode (omit it when using --use_hf).")
        df = load_data(data_csv)
        X_train, X_test, y_train, y_test = train_test_split(
            df["text"], df["language"], test_size=0.2, random_state=42, stratify=df["language"]
        )
        label_source = pd.concat([y_train, y_test], axis=0)

    pipe = make_pipeline(model_name=model_name)
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    print(f"[train] accuracy={accuracy_score(y_test, pred):.4f}")
    print(classification_report(y_test, pred))

    md = Path(model_dir)
    md.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, md / "model.joblib")
    # Save the label list for reference (sorted unique)
    labels = sorted(label_source.unique().tolist())
    joblib.dump(labels, md / "labels.joblib")
    print(f"[train] saved to {md.resolve()}")


def eval_cmd(data_csv: str | None,
             model_dir: str,
             use_hf: bool = False,
             hf_name: str = "papluca/language-identification",
             hf_split: str = "test"):
    if use_hf:
        df = load_hf_split(hf_name, hf_split)
    else:
        if not data_csv:
            raise ValueError("--data is required in CSV mode (omit it when using --use_hf).")
        df = load_data(data_csv)

    pipe = joblib.load(Path(model_dir) / "model.joblib")
    pred = pipe.predict(df["text"])
    print(f"[eval] accuracy={accuracy_score(df['language'], pred):.4f}")
    print(classification_report(df["language"], pred))
    print(confusion_matrix(df["language"], pred))


def serve_cmd(model_dir: str, host: str = "0.0.0.0", port: int = 8080):
    from fastapi import FastAPI
    from pydantic import BaseModel
    import uvicorn

    pipe = joblib.load(Path(model_dir) / "model.joblib")

    class Inp(BaseModel):
        text: str

    app = FastAPI(title="Language Classifier (sklearn)")

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/predict")
    def predict(inp: Inp):
        pred = pipe.predict([inp.text])[0]
        proba = None
        # Call predict_proba on the PIPELINE, not on the bare classifier
        if hasattr(pipe.named_steps["clf"], "predict_proba"):
            proba = float(pipe.predict_proba([inp.text]).max())
        return {"language": pred, "confidence": proba}

    uvicorn.run(app, host=host, port=port)


# -----------------------------
# CLI
# -----------------------------
def main():
    ap = argparse.ArgumentParser("Multilingual Language Classifier (sklearn)")
    sp = ap.add_subparsers(dest="cmd", required=True)

    p1 = sp.add_parser("train")
    p1.add_argument("--data", required=False, help="CSV with text,language (omit when using --use_hf)")
    p1.add_argument("--model_dir", default="./artifacts_sklearn")
    p1.add_argument("--model_name", choices=["nb", "logreg"], default="nb")
    p1.add_argument("--use_hf", action="store_true")
    p1.add_argument("--hf_name", default="papluca/language-identification")
    p1.add_argument("--hf_train_split", default="train")
    p1.add_argument("--hf_eval_split", default="validation")

    p2 = sp.add_parser("eval")
    p2.add_argument("--data", required=False, help="CSV with text,language (omit when using --use_hf)")
    p2.add_argument("--model_dir", default="./artifacts_sklearn")
    p2.add_argument("--use_hf", action="store_true")
    p2.add_argument("--hf_name", default="papluca/language-identification")
    p2.add_argument("--hf_split", default="test")

    p3 = sp.add_parser("serve")
    p3.add_argument("--model_dir", default="./artifacts_sklearn")
    p3.add_argument("--host", default="0.0.0.0")
    p3.add_argument("--port", type=int, default=8080)

    args = ap.parse_args()

    if args.cmd == "train":
        train_cmd(args.data, args.model_dir, args.model_name,
                  use_hf=args.use_hf, hf_name=args.hf_name,
                  hf_train_split=args.hf_train_split, hf_eval_split=args.hf_eval_split)
    elif args.cmd == "eval":
        eval_cmd(args.data, args.model_dir,
                 use_hf=args.use_hf, hf_name=args.hf_name, hf_split=args.hf_split)
    elif args.cmd == "serve":
        serve_cmd(args.model_dir, args.host, args.port)


if __name__ == "__main__":
    main()
