# lang_classifier_transformer.py
# Train/Eval/Serve a multilingual classifier with Transformers (HF)
# CSV mode: expects columns text,language
# HF mode: uses papluca/language-identification (labels -> language codes)
#
# Examples:
#   # HF (no CSVs):
#   python lang_classifier_transformer.py train --use_hf --model_dir ./artifacts_xlmr
#   python lang_classifier_transformer.py eval  --use_hf --hf_split test --model_dir ./artifacts_xlmr
#   python lang_classifier_transformer.py serve --model_dir ./artifacts_xlmr
#
#   # CSV:
#   python lang_classifier_transformer.py train --data data.csv --model_dir ./artifacts_xlmr
#   python lang_classifier_transformer.py eval  --data test.csv  --model_dir ./artifacts_xlmr

import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import torch

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from datasets import Dataset, load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding,
)

DEFAULT_MODEL = "xlm-roberta-base"  # or "bert-base-multilingual-cased"


# -----------------------------
# Data helpers
# -----------------------------
def load_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if "text" not in df.columns or "language" not in df.columns:
        raise ValueError("CSV must contain 'text' and 'language'.")
    return df.dropna(subset=["text", "language"])


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, preds)
    prec, rec, f1, _ = precision_recall_fscore_support(
        labels, preds, average="weighted", zero_division=0
    )
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}


def split_encode(df: pd.DataFrame, seed=42, test_size=0.2):
    tr, ev = train_test_split(
        df, test_size=test_size, random_state=seed, stratify=df["language"]
    )
    le = LabelEncoder()
    ytr = le.fit_transform(tr["language"])
    yev = le.transform(ev["language"])
    return tr["text"].tolist(), ytr, ev["text"].tolist(), yev, le


def to_dataset(texts, labels):
    return Dataset.from_dict({"text": texts, "labels": labels})


# HF-specific helpers
def load_hf_train_eval(dataset_name: str, train_split: str = "train", eval_split: str = "validation"):
    dtr = load_dataset(dataset_name, split=train_split)
    dev = load_dataset(dataset_name, split=eval_split)
    return dtr, dev


def labels_from_splits(dtr: Dataset, dev: Dataset):
    # Build a stable mapping from string labels to ids
    labs = sorted(set(dtr["labels"]) | set(dev["labels"]))
    id2label = {i: lab for i, lab in enumerate(labs)}
    label2id = {lab: i for i, lab in id2label.items()}
    return labs, id2label, label2id


# -----------------------------
# Commands
# -----------------------------
def train_cmd(
    data_csv: str | None = None,
    model_dir: str = "./artifacts_xlmr",
    base_model: str = DEFAULT_MODEL,
    epochs: int = 2,
    batch_size: int = 4,
    lr: float = 2e-5,
    use_hf: bool = False,
    hf_name: str = "papluca/language-identification",
    hf_train_split: str = "train",
    hf_eval_split: str = "validation",
):
    tok = AutoTokenizer.from_pretrained(base_model)
    MAX_LEN = 256  # shorter sequences = much less memory

    def tokenize(batch):
        return tok(batch["text"], truncation=True, max_length=MAX_LEN)
    data_collator = DataCollatorWithPadding(tokenizer=tok)

    if use_hf:
        # HF mode: load splits directly as HF Datasets
        dtr_raw, dev_raw = load_hf_train_eval(hf_name, hf_train_split, hf_eval_split)
        _, id2label, label2id = labels_from_splits(dtr_raw, dev_raw)

        def map_to_ids(ex):
            return {"labels": label2id[ex["labels"]]}

        dtr = dtr_raw.map(map_to_ids)
        dev = dev_raw.map(map_to_ids)

        dtr = dtr.map(tokenize, batched=True, remove_columns=["text"])
        dev = dev.map(tokenize, batched=True, remove_columns=["text"])

        model = AutoModelForSequenceClassification.from_pretrained(
            base_model, num_labels=len(id2label), id2label=id2label, label2id=label2id
        )
    else:
        # CSV mode
        if not data_csv:
            raise ValueError("--data is required in CSV mode (omit it when using --use_hf).")
        df = load_data(data_csv)
        Xtr, ytr, Xev, yev, le = split_encode(df)

        dtr = to_dataset(Xtr, ytr)
        dev = to_dataset(Xev, yev)

        dtr = dtr.map(tokenize, batched=True, remove_columns=["text"])
        dev = dev.map(tokenize, batched=True, remove_columns=["text"])

        # Carry label strings into model config for serving later
        id2label = {i: lab for i, lab in enumerate(le.classes_)}
        label2id = {lab: i for i, lab in enumerate(le.classes_)}

        model = AutoModelForSequenceClassification.from_pretrained(
            base_model, num_labels=len(le.classes_), id2label=id2label, label2id=label2id
        )

    use_mps = torch.backends.mps.is_available()

    args = TrainingArguments(
        output_dir=model_dir,
        learning_rate=lr,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=max(1, batch_size),
        gradient_accumulation_steps=4,
        num_train_epochs=epochs,
        weight_decay=0.01,

        save_strategy="steps",
        save_steps=250,                 # more frequent checkpoints
        save_total_limit=3,             # keep last 3 to save disk
        eval_strategy="steps",
        eval_steps=250,
        logging_steps=50,
        load_best_model_at_end=True,

        fp16=(not torch.backends.mps.is_available()),
        bf16=False,
        gradient_checkpointing=False,
        dataloader_pin_memory=False,    # silence MPS warning and avoid a tiny overhead
        report_to=[],
    )


    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=dtr,
        eval_dataset=dev,
        tokenizer=tok,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )
    last_ckpt = None
    ckpts = sorted(Path(model_dir).glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    if ckpts:
        last_ckpt = str(ckpts[-1])

    trainer.train(resume_from_checkpoint=bool(last_ckpt))

    # trainer.train()
    print("[eval]", trainer.evaluate())

    md = Path(model_dir)
    md.mkdir(parents=True, exist_ok=True)
    trainer.save_model(md)
    tok.save_pretrained(md)
    print(f"[train] saved to {md.resolve()}")


def eval_cmd(
    data_csv: str | None = None,
    model_dir: str = "./artifacts_xlmr",
    use_hf: bool = False,
    hf_name: str = "papluca/language-identification",
    hf_split: str = "test",
):
    # If evaluating on HF, load it first so we can build label maps if needed
    ds_raw = None
    if use_hf:
        ds_raw = load_dataset(hf_name, split=hf_split)

    # Decide whether we're evaluating a fine-tuned checkpoint or a raw baseline
    is_raw_baseline = (
        model_dir in {"xlm-roberta-base", "XLM-RoBERTa", "XLMRoberta"}  # common aliases
    )

    if is_raw_baseline:
        # Build label maps from the dataset itself (sorted unique string labels)
        if ds_raw is None:
            raise ValueError("HF dataset is required to run the raw baseline (--use_hf).")
        label_list = sorted(set(ds_raw["labels"]))
        id2label = {i: lab for i, lab in enumerate(label_list)}
        label2id = {lab: i for i, lab in id2label.items()}

        tok = AutoTokenizer.from_pretrained("xlm-roberta-base")
        model = AutoModelForSequenceClassification.from_pretrained(
            "xlm-roberta-base",
            num_labels=len(label_list),
            id2label=id2label,
            label2id=label2id,
        )
    else:
        # Normal path: load your fine-tuned checkpoint (has correct id2label/label2id)
        tok = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        # reconstruct label2id from the model config
        label2id = {v: int(k) for k, v in model.config.id2label.items()}

    # Build evaluation dataset
    if use_hf:
        def to_ids(ex): return {"labels": label2id[ex["labels"]]}
        ds = ds_raw.map(to_ids)
        ds = ds.map(lambda x: tok(x["text"], truncation=True),
                    batched=True, remove_columns=["text"])
    else:
        if not data_csv:
            raise ValueError("--data is required in CSV mode (omit it when using --use_hf).")
        df = load_data(data_csv)
        ds = Dataset.from_dict({"text": df["text"].tolist(),
                                "labels": df["language"].tolist()})
        ds = ds.map(lambda x: {"labels": label2id[x["labels"]]})
        ds = ds.map(lambda x: tok(x["text"], truncation=True),
                    batched=True, remove_columns=["text"])

    trainer = Trainer(model=model, tokenizer=tok, compute_metrics=compute_metrics)
    print("[eval]", trainer.evaluate(ds))


def serve_cmd(model_dir: str, host: str = "0.0.0.0", port: int = 8081):
    from fastapi import FastAPI
    from pydantic import BaseModel
    import uvicorn

    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)

    class Inp(BaseModel):
        text: str

    app = FastAPI(title="Language Classifier (Transformers)")

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/predict")
    def predict(inp: Inp):
        with torch.no_grad():
            enc = tok(inp.text, return_tensors="pt", truncation=True)
            logits = model(**enc).logits
            pred_id = int(torch.argmax(logits, dim=-1).item())
            proba = float(torch.softmax(logits, dim=-1).max().item())
            lang = model.config.id2label[pred_id]
        return {"language": lang, "confidence": proba}

    uvicorn.run(app, host=host, port=port)


# -----------------------------
# CLI
# -----------------------------
def main():
    ap = argparse.ArgumentParser("Multilingual Language Classifier (Transformers)")
    sp = ap.add_subparsers(dest="cmd", required=True)

    p_train = sp.add_parser("train")
    p_train.add_argument("--data", required=False, help="CSV with text,language (omit when using --use_hf)")
    p_train.add_argument("--model_dir", default="./artifacts_xlmr")
    p_train.add_argument("--base_model", default=DEFAULT_MODEL)
    p_train.add_argument("--epochs", type=int, default=2)
    p_train.add_argument("--batch_size", type=int, default=16)
    p_train.add_argument("--lr", type=float, default=2e-5)
    p_train.add_argument("--use_hf", action="store_true")
    p_train.add_argument("--hf_name", default="papluca/language-identification")
    p_train.add_argument("--hf_train_split", default="train")
    p_train.add_argument("--hf_eval_split", default="validation")

    p_eval = sp.add_parser("eval")
    p_eval.add_argument("--data", required=False, help="CSV with text,language (omit when using --use_hf)")
    p_eval.add_argument("--model_dir", default="./artifacts_xlmr")
    p_eval.add_argument("--use_hf", action="store_true")
    p_eval.add_argument("--hf_name", default="papluca/language-identification")
    p_eval.add_argument("--hf_split", default="test")

    p_serve = sp.add_parser("serve")
    p_serve.add_argument("--model_dir", default="./artifacts_xlmr")
    p_serve.add_argument("--host", default="0.0.0.0")
    p_serve.add_argument("--port", type=int, default=8081)

    args = ap.parse_args()

    if args.cmd == "train":
        train_cmd(
            data_csv=args.data,
            model_dir=args.model_dir,
            base_model=args.base_model,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            use_hf=args.use_hf,
            hf_name=args.hf_name,
            hf_train_split=args.hf_train_split,
            hf_eval_split=args.hf_eval_split,
        )
    elif args.cmd == "eval":
        eval_cmd(
            data_csv=args.data,
            model_dir=args.model_dir,
            use_hf=args.use_hf,
            hf_name=args.hf_name,
            hf_split=args.hf_split,
        )
    elif args.cmd == "serve":
        serve_cmd(args.model_dir, args.host, args.port)


if __name__ == "__main__":
    main()
