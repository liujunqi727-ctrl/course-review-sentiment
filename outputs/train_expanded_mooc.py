import argparse
import ast
import hashlib
import json
import re
import unicodedata
import urllib.request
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
SOURCE_DIR = WORK / "source_mooc_reviews"
SEED = 42
LABELS = ["负面", "中性", "正面"]
MODEL_NAME = "hfl/rbt3"
MAX_LENGTH = 96
EPOCHS = 2
BATCH_SIZE = 16
SOURCE_COMMIT = "1550b1ce43130b0a7c10ca1995a9fe7440972712"
SOURCE_BASE = f"https://raw.githubusercontent.com/XueHao-23/MOOC-reviews/{SOURCE_COMMIT}"
PAPER_URL = "https://doi.org/10.1371/journal.pone.0298675"
REPOSITORY_URL = "https://github.com/XueHao-23/MOOC-reviews"


def download(url, path):
    if not path.exists():
        request = urllib.request.Request(url, headers={"User-Agent": "course-sentiment-research/1.0"})
        with urllib.request.urlopen(request, timeout=90) as response:
            path.write_bytes(response.read())
    return path


def anonymize(text):
    text = unicodedata.normalize("NFKC", str(text))
    text = re.sub(r"https?://\S+|www\.\S+", "网址", text, flags=re.I)
    text = re.sub(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", "邮箱", text)
    text = re.sub(r"(?<!\d)1[3-9]\d{9}(?!\d)", "电话", text)
    text = re.sub(r"(?<!\d)\d{15,18}(?!\d)", "证件号", text)
    text = re.sub(r"[\u4e00-\u9fff]{1,3}(?:老师|教授)", "教师", text)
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


def load_source_rows(comments_path, ratings_path):
    comments = comments_path.read_text(encoding="utf-8-sig").splitlines()
    ratings = ast.literal_eval(ratings_path.read_text(encoding="utf-8-sig"))
    if len(comments) != len(ratings) or set(ratings) != set(range(len(comments))):
        raise ValueError("Review text and ratings do not align one-to-one.")

    rows = []
    for index, raw_text in enumerate(comments):
        text = anonymize(raw_text)
        key = normalized_key(text)
        rating = int(ratings[index])
        if not 1 <= rating <= 5 or len(key) < 3 or len(text) > 1000:
            continue
        label = "负面" if rating <= 2 else "中性" if rating == 3 else "正面"
        rows.append({"text": text, "label": label, "rating": rating, "source_index": index})

    selected, conflicts = {}, set()
    for row in rows:
        key = normalized_key(row["text"])
        if key in selected and selected[key]["label"] != row["label"]:
            conflicts.add(key)
        else:
            selected[key] = row
    for key in conflicts:
        selected.pop(key, None)
    return list(selected.values()), {
        "raw_rows": len(comments),
        "invalid_rows_filtered": len(comments) - len(rows),
        "conflicting_duplicate_groups_removed": len(conflicts),
        "clean_rows_before_cross_source_dedup": len(selected),
    }


def load_existing_splits():
    names = ("train", "validation", "test")
    frames = {
        name: pd.read_csv(WORK / f"optimized_mooc_{name}.csv", encoding="utf-8-sig")
        for name in names
    }
    all_keys = {
        normalized_key(text)
        for frame in frames.values()
        for text in frame["text"].astype(str)
    }
    return frames, all_keys


def make_pipeline(c):
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer="char",
                    ngram_range=(1, 3),
                    min_df=2,
                    max_features=250000,
                    sublinear_tf=True,
                ),
            ),
            ("svm", LinearSVC(class_weight="balanced", C=c, max_iter=10000, random_state=SEED)),
        ]
    )


def evaluate(model, frame):
    truth = frame["label"].tolist()
    prediction = model.predict(frame["text"].tolist())
    return {
        "rows": len(frame),
        "accuracy": accuracy_score(truth, prediction),
        "macro_f1": f1_score(truth, prediction, labels=LABELS, average="macro"),
        "labels_order": LABELS,
        "confusion_matrix": confusion_matrix(truth, prediction, labels=LABELS).tolist(),
        "classification_report": classification_report(
            truth, prediction, labels=LABELS, output_dict=True, zero_division=0
        ),
    }


def fit_svm(train, validation, new_test, old_test):
    best_c, best_score = None, -1.0
    for c in (0.01, 0.1, 1.0, 10.0):
        candidate = make_pipeline(c)
        candidate.fit(train["text"], train["label"])
        score = f1_score(
            validation["label"],
            candidate.predict(validation["text"]),
            labels=LABELS,
            average="macro",
        )
        print(f"SVM C={c:g}: validation macro F1={score:.4f}", flush=True)
        if score > best_score:
            best_c, best_score = c, score

    model = make_pipeline(best_c)
    model.fit(train["text"], train["label"])
    model_path = OUT / "expanded_mooc_tfidf_svm.joblib"
    joblib.dump(model, model_path)
    return {
        "selected_C": best_c,
        "validation_macro_f1": best_score,
        "new_source_test": evaluate(model, new_test),
        "legacy_mooc_test": evaluate(model, old_test),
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


def evaluate_bert(model, loader, id_to_label, device, amp_dtype):
    prediction_ids, truth_ids = [], []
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
    truth = [id_to_label[index] for index in truth_ids]
    prediction = [id_to_label[index] for index in prediction_ids]
    return {
        "rows": len(truth),
        "accuracy": accuracy_score(truth, prediction),
        "macro_f1": f1_score(truth, prediction, labels=LABELS, average="macro"),
        "labels_order": LABELS,
        "confusion_matrix": confusion_matrix(truth, prediction, labels=LABELS).tolist(),
        "classification_report": classification_report(
            truth, prediction, labels=LABELS, output_dict=True, zero_division=0
        ),
    }


def fit_bert(train, validation, new_test, old_test, device_mode):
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
    amp_enabled = use_cuda
    device_name = torch.cuda.get_device_name(0) if use_cuda else "CPU"
    precision = str(amp_dtype).replace("torch.", "") if amp_enabled else "float32"
    print(f"RBT3: using {device_name}, precision={precision}", flush=True)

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
    new_test_loader = DataLoader(
        make_tensors(new_test, tokenizer, label_to_id),
        batch_size=BATCH_SIZE * 2,
        shuffle=False,
        pin_memory=use_cuda,
    )
    old_test_loader = DataLoader(
        make_tensors(old_test, tokenizer, label_to_id),
        batch_size=BATCH_SIZE * 2,
        shuffle=False,
        pin_memory=use_cuda,
    )
    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.array(LABELS),
        y=train["label"].to_numpy(),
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
    epochs = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for batch_index, (input_ids, attention_mask, targets) in enumerate(train_loader, start=1):
            input_ids = input_ids.to(device, non_blocking=True)
            attention_mask = attention_mask.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type="cuda", dtype=amp_dtype, enabled=amp_enabled
            ):
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                loss = torch.nn.functional.cross_entropy(logits, targets, weight=weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
            if batch_index % 250 == 0:
                print(
                    f"RBT3 epoch {epoch}/{EPOCHS}: batch {batch_index}/{len(train_loader)}",
                    flush=True,
                )

        validation_result = evaluate_bert(model, validation_loader, id_to_label, device, amp_dtype)
        epochs.append(
            {
                "epoch": epoch,
                "mean_train_loss": total_loss / max(1, len(train_loader)),
                "validation_macro_f1": validation_result["macro_f1"],
            }
        )
        print(
            f"RBT3 epoch {epoch}/{EPOCHS}: "
            f"loss={epochs[-1]['mean_train_loss']:.4f}, "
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
    new_source_test = evaluate_bert(model, new_test_loader, id_to_label, device, amp_dtype)
    legacy_mooc_test = evaluate_bert(model, old_test_loader, id_to_label, device, amp_dtype)
    model_dir = OUT / "expanded_mooc_chinese_roberta"
    model_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)
    return {
        "model": f"{MODEL_NAME} fine-tuned classifier",
        "device": device_name,
        "precision": precision,
        "best_epoch": best_epoch,
        "epochs": epochs,
        "validation_macro_f1": best_score,
        "new_source_test": new_source_test,
        "legacy_mooc_test": legacy_mooc_test,
        "model_dir": str(model_dir),
    }


def main(device_mode, svm_only=False):
    WORK.mkdir(parents=True, exist_ok=True)
    SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    comments_path = download(f"{SOURCE_BASE}/all_comments.txt", SOURCE_DIR / "all_comments.txt")
    ratings_path = download(
        f"{SOURCE_BASE}/comments_ratingDict.txt", SOURCE_DIR / "comments_ratingDict.txt"
    )
    source_rows, cleaning = load_source_rows(comments_path, ratings_path)
    old_splits, old_keys = load_existing_splits()
    new_rows = [row for row in source_rows if normalized_key(row["text"]) not in old_keys]
    new_frame = pd.DataFrame(new_rows).sample(frac=1, random_state=SEED).reset_index(drop=True)
    new_train, new_remainder = train_test_split(
        new_frame,
        test_size=0.20,
        random_state=SEED,
        stratify=new_frame["label"],
    )
    new_validation, new_test = train_test_split(
        new_remainder,
        test_size=0.50,
        random_state=SEED,
        stratify=new_remainder["label"],
    )
    train = pd.concat([old_splits["train"], new_train], ignore_index=True)
    validation = pd.concat([old_splits["validation"], new_validation], ignore_index=True)
    old_test = old_splits["test"]
    new_frame.to_csv(WORK / "expanded_mooc_reviews_clean.csv", index=False, encoding="utf-8-sig")
    for name, frame in {
        "train": train,
        "validation": validation,
        "new_test": new_test,
        "legacy_test": old_test,
    }.items():
        frame[["text", "label"]].to_csv(
            WORK / f"expanded_mooc_{name}.csv", index=False, encoding="utf-8-sig"
        )

    print(
        json.dumps(
            {
                "source_cleaning": cleaning,
                "new_rows_after_legacy_overlap_removal": len(new_frame),
                "new_label_counts": dict(Counter(new_frame["label"])),
                "new_split_rows": {
                    "train": len(new_train),
                    "validation": len(new_validation),
                    "test": len(new_test),
                },
                "training_rows_total": len(train),
                "legacy_holdout_overlap_removed_before_new_split": True,
            },
            ensure_ascii=True,
            indent=2,
        ),
        flush=True,
    )

    results_path = OUT / "expanded_mooc_training_results.json"
    previous_results = (
        json.loads(results_path.read_text(encoding="utf-8"))
        if svm_only and results_path.exists()
        else {}
    )
    results = {
        "sources": {
            "paper": PAPER_URL,
            "repository": REPOSITORY_URL,
            "repository_commit": SOURCE_COMMIT,
            "article_data_statement": "Article describes 40,906 student reviews from 39 China University MOOC courses, published 2018-02-03 through 2021-05-02.",
            "license_note": "The repository has no separate dataset license file. This copy is kept local for research/training; do not redistribute the raw reviews without clarifying rights.",
            "raw_file_sha256": {
                comments_path.name: hash_file(comments_path),
                ratings_path.name: hash_file(ratings_path),
            },
        },
        "labels": {
            "rating_mapping": {"1-2": "负面", "3": "中性", "4-5": "正面"},
            "note": "Three classes derive directly from students' 1-5 star ratings; this differs from the old MOOC aspect-polarity majority weak labels.",
        },
        "cleaning": cleaning,
        "new_rows_after_legacy_overlap_removal": len(new_frame),
        "new_class_counts": dict(Counter(new_frame["label"])),
        "new_split_rows": {
            "train": len(new_train),
            "validation": len(new_validation),
            "test": len(new_test),
        },
        "combined_split_rows": {
            "train": len(train),
            "validation": len(validation),
            "new_source_test": len(new_test),
            "legacy_mooc_test": len(old_test),
        },
        "device_mode": device_mode,
        "model_name": MODEL_NAME,
        "epochs": EPOCHS,
        "experiments": previous_results.get("experiments", {}),
    }
    results["experiments"]["expanded_tfidf_svm"] = fit_svm(
        train, validation, new_test, old_test
    )
    if not svm_only:
        results["experiments"]["expanded_chinese_roberta"] = fit_bert(
            train, validation, new_test, old_test, device_mode
        )
    if previous_results.get("baseline_comparison"):
        results["baseline_comparison"] = previous_results["baseline_comparison"]
    results_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Results: {results_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train expanded Chinese MOOC review models.")
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Device for RBT3 training; auto selects CUDA when available.",
    )
    parser.add_argument(
        "--svm-only",
        action="store_true",
        help="Retrain only the SVM candidate and preserve the existing RBT3 result.",
    )
    args = parser.parse_args()
    main(args.device, args.svm_only)
