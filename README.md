# Multilingual Language Classifier

Detects the language of a piece of text across **20 languages** using a fine-tuned
[XLM-RoBERTa](https://huggingface.co/xlm-roberta-base) transformer, served as a real-time API.
Achieves **99.6% accuracy** on a 10,000-sample held-out test set — far ahead of classical
TF-IDF baselines — at **~17 ms per prediction** (warm, CPU).

🚀 **[Try the live demo →](https://huggingface.co/spaces/SashaSk/language-classifier)**
&nbsp;|&nbsp; 🤗 **[Model on the Hub →](https://huggingface.co/SashaSk/xlm-roberta-language-id)**

---

## Results

Evaluated on the [`papluca/language-identification`](https://huggingface.co/datasets/papluca/language-identification)
`test` split (10,000 samples, 20 languages):

| Model | Accuracy | Weighted F1 |
| ----------------------------------- | -------- | ----------- |
| **XLM-RoBERTa (fine-tuned)**        | **99.6%** | **0.996**  |
| Logistic Regression + TF-IDF        | 89.2%    | 0.890       |
| Multinomial Naive Bayes + TF-IDF    | 86.1%    | 0.847       |

The transformer closes virtually the entire gap left by classical methods. The only
non-trivial residual confusion is **Hindi ↔ Urdu** (per-language F1 ≈ 0.98), which is
linguistically expected — they share substantial vocabulary. Japanese, Turkish, and Chinese
are classified perfectly (F1 = 1.00).

![Confusion matrix](results/confusion_matrix.png)

Full per-language precision/recall/F1: [`results/per_language.csv`](results/per_language.csv).
Raw metrics: [`results/metrics.json`](results/metrics.json).

**Languages:** Arabic, Bulgarian, German, Greek, English, Spanish, French, Hindi, Italian,
Japanese, Dutch, Polish, Portuguese, Russian, Swahili, Thai, Turkish, Urdu, Vietnamese, Chinese.

---

## Quick start

```bash
pip install -r requirements.txt
```

### Run the API (loads weights from the Hub automatically)

```bash
python lang_classifier_transformer.py serve --model_dir SashaSk/xlm-roberta-language-id
```

```bash
curl -s -X POST localhost:8081/predict \
  -H 'Content-Type: application/json' \
  -d '{"text": "Bonjour, comment allez-vous?"}'
# {"language": "fr", "confidence": 0.999}
```

`GET /health` returns `{"status": "ok"}`.

### Use the model directly in Python

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

repo = "SashaSk/xlm-roberta-language-id"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForSequenceClassification.from_pretrained(repo).eval()

enc = tok("¿Dónde está la biblioteca?", return_tensors="pt", truncation=True)
logits = model(**enc).logits
pred = model.config.id2label[int(logits.argmax(-1))]   # -> "es"
```

---

## How it works

```
text ──► XLM-RoBERTa tokenizer ──► fine-tuned XLM-RoBERTa ──► softmax ──► {language, confidence}
                                   (20-way sequence classifier)
```

- **Base model:** `xlm-roberta-base` (270M params, 100-language pretraining) fine-tuned into a
  20-way sequence classifier.
- **Training:** Hugging Face `Trainer`, max sequence length 256, gradient accumulation,
  best-checkpoint selection on the validation split. See [`lang_classifier_transformer.py`](lang_classifier_transformer.py).
- **Serving:** FastAPI + Uvicorn (`/predict`, `/health`); ~17 ms warm latency on Apple Silicon / CPU.
- **Baselines:** TF-IDF (1–2 grams) + Naive Bayes / Logistic Regression in
  [`lang_classifier_sklearn.py`](lang_classifier_sklearn.py), for an honest accuracy comparison.

---

## Reproduce

The fine-tuned weights live on the [Hugging Face Hub](https://huggingface.co/SashaSk/xlm-roberta-language-id)
(too large for git). To retrain from scratch on the public dataset:

```bash
# Fine-tune XLM-RoBERTa
python lang_classifier_transformer.py train --use_hf --model_dir ./artifacts_xlmr

# Evaluate on the test split
python lang_classifier_transformer.py eval --use_hf --hf_split test --model_dir ./artifacts_xlmr

# Train + evaluate a classical baseline
python lang_classifier_sklearn.py train --use_hf --model_name logreg --model_dir ./artifacts_sklearn
python lang_classifier_sklearn.py eval  --use_hf --hf_split test       --model_dir ./artifacts_sklearn
```

Both scripts also accept a CSV with `text,language` columns via `--data` instead of `--use_hf`.

---

## Repository layout

```
lang_classifier_transformer.py   # train / eval / serve the XLM-RoBERTa model
lang_classifier_sklearn.py       # train / eval / serve TF-IDF baselines (NB, LogReg)
app.py                           # Gradio demo (Hugging Face Space)
results/                         # committed eval artifacts (metrics, confusion matrix, per-language)
requirements.txt
```

## Dataset & credits

Trained and evaluated on [`papluca/language-identification`](https://huggingface.co/datasets/papluca/language-identification)
(70k train / 10k validation / 10k test). Base model: `xlm-roberta-base` (Conneau et al., 2020).
