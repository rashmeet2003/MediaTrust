import argparse
import os
from pathlib import Path
import random

from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

from dataset_store import DatasetStore

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = BASE_DIR / "models" / "roberta-mediatrust"
DEFAULT_BASE_MODEL = os.getenv("ROBERTA_BASE_MODEL", "hamzab/roberta-fake-news-classification")


class ClaimClassificationDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=256):
        self.encodings = tokenizer(
            list(texts),
            truncation=True,
            padding=True,
            max_length=max_len,
        )
        self.labels = list(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(int(self.labels[idx]), dtype=torch.long)
        return item


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = logits.argmax(axis=-1)
    acc = accuracy_score(labels, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average="weighted", zero_division=0)
    macro_f1 = f1_score(labels, preds, average="macro", zero_division=0)
    return {
        "accuracy": round(float(acc), 4),
        "weighted_f1": round(float(f1), 4),
        "macro_f1": round(float(macro_f1), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
    }


def main():
    parser = argparse.ArgumentParser(description="Fine-tune RoBERTa on MediaTrust datasets.")
    parser.add_argument("--data-dir", type=str, default=str(BASE_DIR / "data"))
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--max-samples", type=int, default=8000)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    store = DatasetStore(Path(args.data_dir))
    samples = store.get_training_samples()
    if len(samples) < 20:
        raise RuntimeError(
            f"Not enough valid training rows found ({len(samples)}). Check that CSV/TSV/JSONL files exist in {args.data_dir}."
        )

    random.shuffle(samples)
    if args.max_samples and len(samples) > args.max_samples:
        samples = samples[: args.max_samples]

    texts = [s["text"] for s in samples]
    labels = [s["label"] for s in samples]

    train_texts, val_texts, train_labels, val_labels = train_test_split(
        texts, labels, test_size=0.15, random_state=args.seed, stratify=labels
    )

    print(f"Loaded {len(samples)} samples -> Train: {len(train_texts)}, Val: {len(val_texts)}")
    print(f"Initializing base model: {args.base_model}")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model,
        num_labels=2,
        id2label={0: "FAKE", 1: "REAL"},
        label2id={"FAKE": 0, "REAL": 1},
        ignore_mismatched_sizes=True,
    )

    train_ds = ClaimClassificationDataset(train_texts, train_labels, tokenizer)
    val_ds = ClaimClassificationDataset(val_texts, val_labels, tokenizer)

    use_fp16 = torch.cuda.is_available()
    out_path = Path(args.output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(out_path / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        learning_rate=args.lr,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        logging_steps=50,
        fp16=use_fp16,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    metrics = trainer.evaluate()
    print("Validation Metrics:", metrics)

    model.save_pretrained(str(out_path))
    tokenizer.save_pretrained(str(out_path))
    print(f"Saved fine-tuned MediaTrust model to: {out_path}")


if __name__ == "__main__":
    main()