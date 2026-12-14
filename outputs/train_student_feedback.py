import argparse
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
DATA_DEFAULT = ROOT / "training_data_local_only" / "student_feedback_sentiment.csv"
SPLIT_DIR = ROOT / "training_data_local_only" / "splits"
OUT = Path(__file__).resolve().parent
SOURCE_PAGE = "https://huggingface.co/datasets/Hannes111/student_feedback_sentiment"
SOURCE_URL = (
    "https://huggingface.co/datasets/Hannes111/student_feedback_sentiment/"
    "resolve/main/student_feedback_sentiment.csv"
)
ENGLISH_LABELS = ["negative", "neutral", "positive"]
DISPLAY_LABELS = ["负面", "中性", "正面"]
LABEL_TO_ID = {label: index for index, label in enumerate(ENGLISH_LABELS)}
SEED = 42
MAX_LENGTH = 128
BATCH_SIZE = 32


def clean_text(value):
    text = unicodedata.normalize("NFKC", str(value))
    text = re.sub(r"https?://\S+|www\.\S+", "URL", text, flags=re.I)
    text = re.sub(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", "EMAIL", text)
    text = re.sub(r"(?<!\d)(?:\+?\d[\d ().-]{7,}\d)(?!\d)", "PHONE", text)
    return re.sub(r"\s+", " ", text).strip()


def load_reviews(path):
    frame = pd.read_csv(path)
    required = {"text", "sentiment"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    raw_rows = len(frame)
    frame = frame.dropna(subset=["text", "sentiment"]).copy()
    frame["text"] = frame["text"].map(clean_text)
    frame["sentiment"] = frame["sentiment"].astype(str).str.lower().str.strip()
    frame = frame[frame["sentiment"].isin(ENGLISH_LABELS)]
    frame = frame[frame["text"].str.len().gt(0)]
    before_dedup = len(frame)
    frame = frame.drop_duplicates(subset=["text"], keep="first").reset_index(drop=True)
    if set(frame["sentiment"]) != set(ENGLISH_LABELS):
        raise ValueError("All three sentiment classes must remain after cleaning.")
    return frame, {
        "raw_rows": raw_rows,
        "rows_after_cleaning_before_dedup": before_dedup,
        "duplicate_rows_removed": before_dedup - len(frame),
        "rows_after_deduplication": len(frame),
        "class_counts": dict(Counter(frame["sentiment"])),
    }


def make_loader(frame, tokenizer, shuffle=False):
    encoded = tokenizer(
        frame["text"].tolist(),
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH,
        return_tensors="pt",
    )
    targets = torch.tensor(
        [LABEL_TO_ID[label] for label in frame["sentiment"]], dtype=torch.long
    )
    return DataLoader(
        TensorDataset(encoded["input_ids"], encoded["attention_mask"], targets),
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        pin_memory=torch.cuda.is_available(),
    )


def evaluate(model, loader, device, amp_dtype, use_cuda):
    truths, predictions = [], []
    model.eval()
    with torch.inference_mode():
        for input_ids, attention_mask, targets in loader:
            input_ids = input_ids.to(device, non_blocking=True)
            attention_mask = attention_mask.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_cuda):
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            truths.extend(targets.tolist())
            predictions.extend(logits.argmax(dim=1).cpu().tolist())
    truth_labels = [ENGLISH_LABELS[index] for index in truths]
    prediction_labels = [ENGLISH_LABELS[index] for index in predictions]
    return {
        "rows": len(truths),
        "accuracy": accuracy_score(truth_labels, prediction_labels),
        "macro_f1": f1_score(
            truth_labels, prediction_labels, labels=ENGLISH_LABELS, average="macro"
        ),
        "labels_order": ENGLISH_LABELS,
        "confusion_matrix": confusion_matrix(
            truth_labels, prediction_labels, labels=ENGLISH_LABELS
        ).tolist(),
        "classification_report": classification_report(
            truth_labels,
            prediction_labels,
            labels=ENGLISH_LABELS,
            output_dict=True,
            zero_division=0,
        ),
    }


def clone_state(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main(args):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable in this Python environment.")

    frame, cleaning = load_reviews(args.data)
    train_validation, test = train_test_split(
        frame,
        test_size=0.15,
        random_state=SEED,
        stratify=frame["sentiment"],
    )
    train, validation = train_test_split(
        train_validation,
        test_size=(0.15 / 0.85),
        random_state=SEED + 1,
        stratify=train_validation["sentiment"],
    )
    train = train.reset_index(drop=True)
    validation = validation.reset_index(drop=True)
    test = test.reset_index(drop=True)
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    split_files = {}
    for name, split in (("train", train), ("validation", validation), ("test", test)):
        split_path = SPLIT_DIR / f"student_feedback_{name}.csv"
        split[["text", "sentiment"]].to_csv(
            split_path, index=False, encoding="utf-8-sig"
        )
        split_files[name] = str(split_path)

    use_cuda = args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
    device = torch.device("cuda" if use_cuda else "cpu")
    amp_dtype = torch.bfloat16 if use_cuda and torch.cuda.is_bf16_supported() else torch.float16
    device_name = torch.cuda.get_device_name(0) if use_cuda else "CPU"
    precision = str(amp_dtype).replace("torch.", "") if use_cuda else "float32"
    print(f"Device: {device_name}, precision={precision}", flush=True)
    print(
        f"Rows: train={len(train)}, validation={len(validation)}, test={len(test)}",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    id2label = {index: label for index, label in enumerate(DISPLAY_LABELS)}
    label2id = {label: index for index, label in id2label.items()}
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model,
        num_labels=len(ENGLISH_LABELS),
        id2label=id2label,
        label2id=label2id,
    ).to(device)
    train_loader = make_loader(train, tokenizer, shuffle=True)
    validation_loader = make_loader(validation, tokenizer)
    test_loader = make_loader(test, tokenizer)

    baseline_validation = evaluate(model, validation_loader, device, amp_dtype, use_cuda)
    baseline_test = evaluate(model, test_loader, device, amp_dtype, use_cuda)
    best_score = baseline_validation["macro_f1"]
    best_epoch = 0
    best_state = clone_state(model)
    classes = np.array(ENGLISH_LABELS)
    weights = torch.tensor(
        compute_class_weight(class_weight="balanced", classes=classes, y=train["sentiment"]),
        dtype=torch.float32,
        device=device,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    epochs = []
    epochs_without_improvement = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for input_ids, attention_mask, targets in train_loader:
            input_ids = input_ids.to(device, non_blocking=True)
            attention_mask = attention_mask.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_cuda):
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                loss = torch.nn.functional.cross_entropy(logits, targets, weight=weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        validation_result = evaluate(model, validation_loader, device, amp_dtype, use_cuda)
        epoch_result = {
            "epoch": epoch,
            "mean_train_loss": total_loss / max(1, len(train_loader)),
            "validation_macro_f1": validation_result["macro_f1"],
        }
        epochs.append(epoch_result)
        print(
            f"Epoch {epoch}/{args.epochs}: loss={epoch_result['mean_train_loss']:.4f}, "
            f"validation macro F1={validation_result['macro_f1']:.4f}",
            flush=True,
        )
        if validation_result["macro_f1"] > best_score:
            best_score = validation_result["macro_f1"]
            best_epoch = epoch
            best_state = clone_state(model)
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print("Early stopping: validation score did not improve.", flush=True)
                break

    model.load_state_dict(best_state)
    model.to(device)
    final_test = evaluate(model, test_loader, device, amp_dtype, use_cuda)
    model_dir = OUT / "student_feedback_english_distilbert"
    model.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)

    results = {
        "source": {
            "dataset_page": SOURCE_PAGE,
            "download_url": SOURCE_URL,
            "license": "Not declared by the dataset repository; local use only pending rights verification.",
            "raw_sha256": sha256(args.data),
        },
        "cleaning": cleaning,
        "split_rows": {
            "train": len(train),
            "validation": len(validation),
            "test": len(test),
            "seed": SEED,
            "stratified": True,
            "text_overlap_between_splits": 0,
        },
        "local_split_files": split_files,
        "class_counts": {
            split: dict(Counter(data["sentiment"]))
            for split, data in (("train", train), ("validation", validation), ("test", test))
        },
        "base_model": args.base_model,
        "device": device_name,
        "precision": precision,
        "max_length": MAX_LENGTH,
        "training_config": {
            "epochs_requested": args.epochs,
            "epochs_completed": len(epochs),
            "learning_rate": args.learning_rate,
            "batch_size": BATCH_SIZE,
            "class_weighted_loss": True,
        },
        "baseline_validation": baseline_validation,
        "baseline_test": baseline_test,
        "epoch_history": epochs,
        "best_epoch": best_epoch,
        "best_validation_macro_f1": best_score,
        "selected_model": "finetuned" if best_epoch else "baseline_retained",
        "test": final_test,
        "model_dir": str(model_dir),
    }
    results_path = OUT / "student_feedback_training_results.json"
    results_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Model: {model_dir}", flush=True)
    print(f"Results: {results_path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Fine-tune an English course-feedback classifier on the local student feedback dataset."
    )
    parser.add_argument("--data", type=Path, default=DATA_DEFAULT)
    parser.add_argument("--base-model", default="distilbert/distilbert-base-uncased")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    args = parser.parse_args()
    if args.epochs < 1 or args.patience < 1:
        parser.error("--epochs and --patience must be positive")
    main(args)
