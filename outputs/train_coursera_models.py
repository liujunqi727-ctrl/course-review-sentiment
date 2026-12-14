import argparse
import hashlib
import json
import os
import re
import unicodedata
from collections import Counter
from pathlib import Path


import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer


OUT = Path(__file__).resolve().parent
WORK = OUT.parent / "work"
SOURCE_DIR = WORK / "source_coursera_reviews"
RAW_PATH = SOURCE_DIR / "coursera_reviews_label_3.csv"
SOURCE_URL = (
    "https://huggingface.co/datasets/MungunshagaiT/coursera-reviews/"
    "resolve/main/coursera_reviews_label_3.csv"
)
SOURCE_PAGE = "https://huggingface.co/datasets/MungunshagaiT/coursera-reviews"
SEED = 42
LABELS = ["负面", "中性", "正面"]
RAW_TO_LABEL = {0: "负面", 1: "中性", 2: "正面"}
MODEL_NAME = "distilbert/distilbert-base-uncased"
MAX_LENGTH = 128
EPOCHS = 2
BATCH_SIZE = 32


def anonymize(text):
    text = unicodedata.normalize("NFKC", str(text))
    text = re.sub(r"https?://\S+|www\.\S+", "URL", text, flags=re.I)
    text = re.sub(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", "EMAIL", text)
    text = re.sub(r"(?<!\d)(?:\+?\d[\d ().-]{7,}\d)(?!\d)", "PHONE", text)
    return re.sub(r"\s+", " ", text).strip()


def normalized_key(text):
    return "".join(
        ch.lower()
        for ch in text
        if not ch.isspace() and unicodedata.category(ch)[0] not in {"P", "S"}
    )


def hash_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_reviews(path):
    frame = pd.read_csv(path, encoding="utf-8-sig")
    required = {"text", "label"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Expected columns {sorted(required)}, found {list(frame.columns)}")
    raw_rows = len(frame)
    frame = frame[["text", "label"]].copy()
    missing_rows = int(frame.isna().any(axis=1).sum())
    frame = frame.dropna().copy()
    frame["text"] = frame["text"].map(anonymize)
    frame["raw_label"] = pd.to_numeric(frame["label"], errors="coerce")
    valid_labels = frame["raw_label"].isin(RAW_TO_LABEL)
    invalid_label_rows = int((~valid_labels).sum())
    frame = frame[valid_labels].copy()
    frame["label"] = frame["raw_label"].astype(int).map(RAW_TO_LABEL)
    frame["key"] = frame["text"].map(normalized_key)
    before_text_filter = len(frame)
    frame = frame[(frame["key"].str.len() >= 3) & (frame["text"].str.len() <= 1000)].copy()
    invalid_text_rows = before_text_filter - len(frame)
    label_counts_per_text = frame.groupby("key")["label"].nunique()
    conflict_keys = set(label_counts_per_text[label_counts_per_text > 1].index)
    conflict_rows = int(frame["key"].isin(conflict_keys).sum())
    frame = frame[~frame["key"].isin(conflict_keys)]
    before_dedup = len(frame)
    frame = frame.drop_duplicates("key", keep="first")
    cleaning = {
        "raw_rows": raw_rows,
        "missing_rows_filtered": missing_rows,
        "invalid_label_rows_filtered": invalid_label_rows,
        "invalid_text_rows_filtered": invalid_text_rows,
        "conflicting_duplicate_groups_removed": len(conflict_keys),
        "conflicting_duplicate_rows_removed": conflict_rows,
        "duplicate_rows_removed": before_dedup - len(frame),
        "clean_rows": len(frame),
        "labels": dict(Counter(frame["label"])),
    }
    return frame[["text", "label"]].reset_index(drop=True), cleaning


def make_svm(c):
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=300000,
                    sublinear_tf=True,
                ),
            ),
            (
                "svm",
                LinearSVC(
                    class_weight="balanced", C=c, max_iter=10000, random_state=SEED
                ),
            ),
        ]
    )


def evaluate(model, frame):
    truth = frame["label"].tolist()
    predictions = model.predict(frame["text"].tolist())
    return {
        "rows": len(frame),
        "accuracy": accuracy_score(truth, predictions),
        "macro_f1": f1_score(truth, predictions, labels=LABELS, average="macro"),
        "labels_order": LABELS,
        "confusion_matrix": confusion_matrix(truth, predictions, labels=LABELS).tolist(),
        "classification_report": classification_report(
            truth, predictions, labels=LABELS, output_dict=True, zero_division=0
        ),
    }


def train_svm(train, validation, test):
    best_c, best_score = None, -1.0
    for c in (0.1, 1.0, 10.0):
        candidate = make_svm(c)
        candidate.fit(train["text"], train["label"])
        score = f1_score(
            validation["label"],
            candidate.predict(validation["text"]),
            labels=LABELS,
            average="macro",
        )
        print(f"Coursera SVM C={c:g}: validation macro F1={score:.4f}", flush=True)
        if score > best_score:
            best_c, best_score = c, score
    model = make_svm(best_c)
    model.fit(train["text"], train["label"])
    model_path = OUT / "coursera_english_tfidf_svm.joblib"
    joblib.dump(model, model_path)
    return {
        "selected_C": best_c,
        "validation_macro_f1": best_score,
        "test": evaluate(model, test),
        "model_file": model_path.name,
    }


def make_tensors(frame, tokenizer, label_to_id):
    encoded = tokenizer(
        frame["text"].tolist(),
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH,
        return_tensors="pt",
    )
    targets = torch.tensor([label_to_id[label] for label in frame["label"]], dtype=torch.long)
    return TensorDataset(encoded["input_ids"], encoded["attention_mask"], targets)


def eval_bert(model, loader, id_to_label, device, amp_dtype):
    truth_ids, prediction_ids = [], []
    model.eval()
    with torch.inference_mode():
        for input_ids, attention_mask, targets in loader:
            input_ids = input_ids.to(device, non_blocking=True)
            attention_mask = attention_mask.to(device, non_blocking=True)
            with torch.autocast(
                device_type="cuda", dtype=amp_dtype, enabled=device.type == "cuda"
            ):
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            prediction_ids.extend(logits.argmax(dim=1).cpu().tolist())
            truth_ids.extend(targets.tolist())
    frame = pd.DataFrame(
        {
            "label": [id_to_label[index] for index in truth_ids],
            "prediction": [id_to_label[index] for index in prediction_ids],
        }
    )
    truth, predictions = frame["label"].tolist(), frame["prediction"].tolist()
    return {
        "rows": len(frame),
        "accuracy": accuracy_score(truth, predictions),
        "macro_f1": f1_score(truth, predictions, labels=LABELS, average="macro"),
        "labels_order": LABELS,
        "confusion_matrix": confusion_matrix(truth, predictions, labels=LABELS).tolist(),
        "classification_report": classification_report(
            truth, predictions, labels=LABELS, output_dict=True, zero_division=0
        ),
    }


def train_bert(train, validation, test, device_mode):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    if device_mode == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable in this Python environment.")
    use_cuda = device_mode == "cuda" or (device_mode == "auto" and torch.cuda.is_available())
    device = torch.device("cuda" if use_cuda else "cpu")
    amp_dtype = torch.bfloat16 if use_cuda and torch.cuda.is_bf16_supported() else torch.float16
    device_name = torch.cuda.get_device_name(0) if use_cuda else "CPU"
    precision = str(amp_dtype).replace("torch.", "") if use_cuda else "float32"
    print(f"DistilBERT: using {device_name}, precision={precision}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    label_to_id = {label: index for index, label in enumerate(LABELS)}
    id_to_label = {index: label for label, index in label_to_id.items()}
    train_loader = DataLoader(
        make_tensors(train, tokenizer, label_to_id),
        batch_size=BATCH_SIZE,
        shuffle=True,
        pin_memory=use_cuda,
    )
    validation_loader = DataLoader(
        make_tensors(validation, tokenizer, label_to_id),
        batch_size=BATCH_SIZE * 2,
        shuffle=False,
        pin_memory=use_cuda,
    )
    test_loader = DataLoader(
        make_tensors(test, tokenizer, label_to_id),
        batch_size=BATCH_SIZE * 2,
        shuffle=False,
        pin_memory=use_cuda,
    )
    class_weights = compute_class_weight(
        class_weight="balanced", classes=np.array(LABELS), y=train["label"].to_numpy()
    )
    weights = torch.tensor(class_weights, dtype=torch.float32, device=device)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABELS),
        id2label=id_to_label,
        label2id=label_to_id,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    best_score, best_epoch, best_state = -1.0, 0, None
    epoch_results = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for step, (input_ids, attention_mask, targets) in enumerate(train_loader, start=1):
            input_ids = input_ids.to(device, non_blocking=True)
            attention_mask = attention_mask.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type="cuda", dtype=amp_dtype, enabled=use_cuda
            ):
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                loss = torch.nn.functional.cross_entropy(logits, targets, weight=weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
            if step % 250 == 0:
                print(f"DistilBERT epoch {epoch}/{EPOCHS}: batch {step}/{len(train_loader)}", flush=True)

        validation_result = eval_bert(model, validation_loader, id_to_label, device, amp_dtype)
        epoch_result = {
            "epoch": epoch,
            "mean_train_loss": total_loss / max(1, len(train_loader)),
            "validation_macro_f1": validation_result["macro_f1"],
        }
        epoch_results.append(epoch_result)
        print(
            f"DistilBERT epoch {epoch}/{EPOCHS}: loss={epoch_result['mean_train_loss']:.4f}, "
            f"validation macro F1={validation_result['macro_f1']:.4f}",
            flush=True,
        )
        if validation_result["macro_f1"] > best_score:
            best_score = validation_result["macro_f1"]
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

    model.load_state_dict(best_state)
    model.to(device)
    test_result = eval_bert(model, test_loader, id_to_label, device, amp_dtype)
    model_dir = OUT / "coursera_english_distilbert"
    model_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)
    return {
        "model": MODEL_NAME,
        "device": device_name,
        "precision": precision,
        "best_epoch": best_epoch,
        "epochs": epoch_results,
        "validation_macro_f1": best_score,
        "test": test_result,
        "model_dir": str(model_dir),
    }


def main(device_mode, svm_only):
    frame, cleaning = load_reviews(RAW_PATH)
    shuffled = frame.sample(frac=1, random_state=SEED).reset_index(drop=True)
    train, remainder = train_test_split(
        shuffled, test_size=0.30, random_state=SEED, stratify=shuffled["label"]
    )
    validation, test = train_test_split(
        remainder, test_size=0.50, random_state=SEED, stratify=remainder["label"]
    )
    clean_path = WORK / "coursera_reviews_clean.csv"
    frame.to_csv(clean_path, index=False, encoding="utf-8-sig")
    for name, split in (("train", train), ("validation", validation), ("test", test)):
        split.to_csv(WORK / f"coursera_{name}.csv", index=False, encoding="utf-8-sig")

    results_path = OUT / "coursera_training_results.json"
    previous = (
        json.loads(results_path.read_text(encoding="utf-8"))
        if svm_only and results_path.exists()
        else {}
    )
    results = {
        "source": {
            "dataset_page": SOURCE_PAGE,
            "download_url": SOURCE_URL,
            "license": "No explicit dataset license was present in the repository metadata at training time.",
            "provenance_note": "The hosting repository does not document the original scrape source or annotation methodology. Kept for local exploratory training only; do not redistribute raw reviews or trained weights without clarifying rights.",
            "raw_sha256": hash_file(RAW_PATH),
        },
        "labels": {
            "mapping": {"0": "负面", "1": "中性", "2": "正面"},
            "note": "Mapping follows the hosted three-class variant. The paired binary variant collapses neutral and positive, so it was not used.",
        },
        "cleaning": cleaning,
        "class_counts": dict(Counter(frame["label"])),
        "split_rows": {"train": len(train), "validation": len(validation), "test": len(test)},
        "model_name": MODEL_NAME,
        "max_length": MAX_LENGTH,
        "epochs": EPOCHS,
        "experiments": previous.get("experiments", {}),
    }
    results["experiments"]["coursera_english_tfidf_svm"] = train_svm(train, validation, test)
    if not svm_only:
        results["experiments"]["coursera_english_distilbert"] = train_bert(
            train, validation, test, device_mode
        )
    results_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Results: {results_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train course review sentiment models on Coursera data.")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--svm-only", action="store_true")
    args = parser.parse_args()
    main(args.device, args.svm_only)
