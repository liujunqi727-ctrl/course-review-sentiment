import argparse
import hashlib
import json
import os
import re
import shutil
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
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

try:
    from .train_coursera_models import anonymize as anonymize_legacy
    from .train_coursera_models import hash_file
    from .train_coursera_models import load_reviews as load_legacy_reviews
except ImportError:
    from train_coursera_models import anonymize as anonymize_legacy
    from train_coursera_models import hash_file
    from train_coursera_models import load_reviews as load_legacy_reviews


OUT = Path(__file__).resolve().parent
WORK = OUT.parent / "work"
OLD_RAW = WORK / "source_coursera_reviews" / "coursera_reviews_label_3.csv"
OLD_SPLITS = {
    name: WORK / f"coursera_{name}.csv"
    for name in ("train", "validation", "test")
}
UPDATED_DATA = (Path(__file__).resolve().parents[1] / "work/cleaned_coursera_data.csv")
SOURCE_PAGE = "https://huggingface.co/datasets/majdm433/coursera-processed-dataset"
SOURCE_COMMIT = "02104067acc83e0d156462b6f0703d50c66c11ed"
SOURCE_URL = (
    "https://huggingface.co/datasets/majdm433/coursera-processed-dataset/resolve/"
    f"{SOURCE_COMMIT}/cleaned_coursera_data.csv"
)
SOURCE_LICENSE = "No explicit dataset license declared in the repository metadata."
SEED = 42
LABELS = ["负面", "中性", "正面"]
RATING_LABEL = {1: "负面", 2: "负面", 3: "中性", 4: "正面", 5: "正面"}
MODEL_NAME = "distilbert/distilbert-base-uncased"
MAX_LENGTH = 128
EPOCHS = 1
BATCH_SIZE = 32


def download_source(path):
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(
        SOURCE_URL, headers={"User-Agent": "course-sentiment-research/1.0"}
    )
    with urllib.request.urlopen(request, timeout=120) as response, path.open("wb") as handle:
        shutil.copyfileobj(response, handle, length=1024 * 1024)
    return path


def normalized_key(text):
    return "".join(
        ch.lower()
        for ch in text
        if not ch.isspace() and unicodedata.category(ch)[0] not in {"P", "S"}
    )


def load_new_reviews(path, old_keys):
    frame = pd.read_csv(
        path,
        usecols=["reviews", "date_reviews", "rating", "course_id"],
        dtype={"reviews": "string", "date_reviews": "string", "course_id": "string"},
    )
    raw_rows = len(frame)
    missing_rows = int(frame[["reviews", "rating", "course_id"]].isna().any(axis=1).sum())
    frame = frame.dropna(subset=["reviews", "rating", "course_id"]).copy()
    frame["rating"] = pd.to_numeric(frame["rating"], errors="coerce")
    valid_rating = frame["rating"].isin(RATING_LABEL)
    invalid_rating_rows = int((~valid_rating).sum())
    frame = frame[valid_rating].copy()

    frame["text"] = frame["reviews"].map(anonymize_legacy)
    frame["label"] = frame["rating"].astype(int).map(RATING_LABEL)
    frame["key"] = frame["text"].map(normalized_key)
    short_or_long = (frame["key"].str.len() < 3) | (frame["text"].str.len() > 2000)
    invalid_text_rows = int(short_or_long.sum())
    frame = frame[~short_or_long].copy()
    source_dates = pd.to_datetime(frame["date_reviews"], errors="coerce")
    date_min = source_dates.min().date().isoformat() if source_dates.notna().any() else None
    date_max = source_dates.max().date().isoformat() if source_dates.notna().any() else None

    label_counts_by_text = frame.groupby("key", sort=False)["label"].nunique()
    conflict_keys = set(label_counts_by_text[label_counts_by_text > 1].index)
    conflicting_rows = int(frame["key"].isin(conflict_keys).sum())
    frame = frame[~frame["key"].isin(conflict_keys)].copy()
    before_dedup = len(frame)
    frame = frame.drop_duplicates("key", keep="first").copy()
    duplicate_rows = before_dedup - len(frame)
    source_only = ~frame["key"].isin(old_keys)
    old_overlap_rows = int((~source_only).sum())
    frame = frame[source_only].copy()

    cleaning = {
        "raw_rows": raw_rows,
        "missing_rows_filtered": missing_rows,
        "invalid_rating_rows_filtered": invalid_rating_rows,
        "short_or_long_text_rows_filtered": invalid_text_rows,
        "conflicting_duplicate_groups_removed": len(conflict_keys),
        "conflicting_duplicate_rows_removed": conflicting_rows,
        "same_label_duplicate_rows_removed": duplicate_rows,
        "overlap_with_previous_coursera_data_removed": old_overlap_rows,
        "clean_rows_after_cross_source_dedup": len(frame),
        "rating_counts_after_cleaning": {
            str(rating): int(count)
            for rating, count in frame["rating"].value_counts().sort_index().items()
        },
        "label_counts_after_cleaning": dict(Counter(frame["label"])),
        "review_date_min": date_min,
        "review_date_max": date_max,
        "unique_courses": int(frame["course_id"].nunique()),
    }
    return frame[["text", "label", "course_id"]].reset_index(drop=True), cleaning


def load_old_data():
    old_frame, cleaning = load_legacy_reviews(OLD_RAW)
    old_splits = {
        name: pd.read_csv(path, encoding="utf-8-sig")
        for name, path in OLD_SPLITS.items()
    }
    keys = {normalized_key(text) for text in old_frame["text"]}
    return old_frame, old_splits, keys, cleaning


def course_group_split(frame):
    groups = frame["course_id"].fillna("unknown_course").astype(str).to_numpy()
    labels = set(frame["label"])
    for seed in range(SEED, SEED + 20):
        first = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
        train_idx, remainder_idx = next(first.split(frame, frame["label"], groups))
        remainder = frame.iloc[remainder_idx].reset_index(drop=True)
        remainder_groups = remainder["course_id"].fillna("unknown_course").astype(str).to_numpy()
        second = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed + 101)
        validation_idx, test_idx = next(
            second.split(remainder, remainder["label"], remainder_groups)
        )
        train = frame.iloc[train_idx].reset_index(drop=True)
        validation = remainder.iloc[validation_idx].reset_index(drop=True)
        test = remainder.iloc[test_idx].reset_index(drop=True)
        if all(set(split["label"]) == labels for split in (train, validation, test)):
            return train, validation, test
    raise RuntimeError("Could not create course-disjoint splits containing all three labels.")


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


def evaluate_model(model, frame):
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


def train_svm(train, validation, new_test, old_test):
    best_c, best_score = None, -1.0
    for c in (0.1, 1.0):
        candidate = make_svm(c)
        candidate.fit(train["text"], train["label"])
        score = f1_score(
            validation["label"],
            candidate.predict(validation["text"]),
            labels=LABELS,
            average="macro",
        )
        print(f"Updated Coursera SVM C={c:g}: validation macro F1={score:.4f}", flush=True)
        if score > best_score:
            best_c, best_score = c, score
    model = make_svm(best_c)
    model.fit(train["text"], train["label"])
    path = OUT / "coursera_updated_english_tfidf_svm.joblib"
    joblib.dump(model, path)
    return {
        "selected_C": best_c,
        "validation_macro_f1": best_score,
        "new_source_course_holdout": evaluate_model(model, new_test),
        "legacy_coursera_test": evaluate_model(model, old_test),
        "model_file": path.name,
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
    truth = [id_to_label[index] for index in truth_ids]
    predictions = [id_to_label[index] for index in prediction_ids]
    return {
        "rows": len(truth),
        "accuracy": accuracy_score(truth, predictions),
        "macro_f1": f1_score(truth, predictions, labels=LABELS, average="macro"),
        "labels_order": LABELS,
        "confusion_matrix": confusion_matrix(truth, predictions, labels=LABELS).tolist(),
        "classification_report": classification_report(
            truth, predictions, labels=LABELS, output_dict=True, zero_division=0
        ),
    }


def predict_bert(model_dir, frame, device):
    amp_dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir, local_files_only=True
    ).to(device)
    label_to_id = {label: index for index, label in enumerate(LABELS)}
    id_to_label = {index: label for label, index in label_to_id.items()}
    loader = DataLoader(
        make_tensors(frame, tokenizer, label_to_id),
        batch_size=BATCH_SIZE,
        shuffle=False,
        pin_memory=device.type == "cuda",
    )
    result = evaluate_bert(model, loader, id_to_label, device, amp_dtype)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def train_bert(
    train,
    validation,
    new_test,
    old_test,
    device_mode,
    epochs,
    continue_from_updated,
    previous_experiment,
):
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
    precision = str(amp_dtype).replace("torch.", "") if use_cuda else "float32"
    device_name = torch.cuda.get_device_name(0) if use_cuda else "CPU"
    print(f"Updated DistilBERT: using {device_name}, precision={precision}", flush=True)

    model_dir = OUT / "coursera_updated_english_distilbert"
    model_source = model_dir if continue_from_updated else MODEL_NAME
    tokenizer = AutoTokenizer.from_pretrained(
        model_source, local_files_only=continue_from_updated
    )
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
    weights = torch.tensor(
        compute_class_weight(
            class_weight="balanced",
            classes=np.array(LABELS),
            y=train["label"].to_numpy(),
        ),
        dtype=torch.float32,
        device=device,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        model_source,
        num_labels=len(LABELS),
        id2label=id_to_label,
        label2id=label_to_id,
        local_files_only=continue_from_updated,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    if continue_from_updated:
        previous_epochs = previous_experiment["epochs"]
        epoch_results = list(previous_epochs)
        start_epoch = max(item["epoch"] for item in previous_epochs) + 1
        best_score = previous_experiment["validation_macro_f1"]
        best_epoch = previous_experiment["best_epoch"]
        best_state = {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        }
        print(
            f"Continuing from epoch {start_epoch - 1}; "
            "AdamW optimizer state is reinitialized.",
            flush=True,
        )
    else:
        epoch_results = []
        start_epoch = 1
        best_score, best_epoch, best_state = -1.0, 0, None

    model_dir.mkdir(parents=True, exist_ok=True)
    last_epoch = start_epoch + epochs - 1
    for epoch in range(start_epoch, last_epoch + 1):
        model.train()
        total_loss = 0.0
        for step, (input_ids, attention_mask, targets) in enumerate(train_loader, start=1):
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
            if step % 500 == 0:
                print(
                    f"Updated DistilBERT epoch {epoch}/{last_epoch}: batch {step}/{len(train_loader)}",
                    flush=True,
                )

        validation_result = evaluate_bert(
            model, validation_loader, id_to_label, device, amp_dtype
        )
        epoch_result = {
            "epoch": epoch,
            "mean_train_loss": total_loss / max(1, len(train_loader)),
            "validation_macro_f1": validation_result["macro_f1"],
        }
        epoch_results.append(epoch_result)
        print(
            f"Updated DistilBERT epoch {epoch}/{last_epoch}: "
            f"loss={epoch_result['mean_train_loss']:.4f}, "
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
            model.save_pretrained(model_dir)
            tokenizer.save_pretrained(model_dir)

    model.load_state_dict(best_state)
    model.to(device)
    new_source_test = evaluate_bert(model, new_test_loader, id_to_label, device, amp_dtype)
    legacy_test = evaluate_bert(model, old_test_loader, id_to_label, device, amp_dtype)
    return {
        "model": MODEL_NAME,
        "device": device_name,
        "precision": precision,
        "continued_from_epoch": start_epoch - 1 if continue_from_updated else None,
        "best_epoch": best_epoch,
        "epochs": epoch_results,
        "validation_macro_f1": best_score,
        "new_source_course_holdout": new_source_test,
        "legacy_coursera_test": legacy_test,
        "model_dir": str(model_dir),
    }


def main(device_mode, data_path, svm_only, epochs, skip_svm, continue_from_updated):
    if continue_from_updated and svm_only:
        raise ValueError("--continue-from-updated cannot be combined with --svm-only.")
    WORK.mkdir(parents=True, exist_ok=True)
    results_path = OUT / "coursera_updated_training_results.json"
    previous = (
        json.loads(results_path.read_text(encoding="utf-8"))
        if (svm_only or continue_from_updated) and results_path.exists()
        else {}
    )
    previous_bert = previous.get("experiments", {}).get(
        "updated_coursera_english_distilbert", {}
    )
    if continue_from_updated:
        model_dir = OUT / "coursera_updated_english_distilbert"
        if not model_dir.joinpath("config.json").exists():
            raise FileNotFoundError(f"Updated model checkpoint not found: {model_dir}")
        if not previous_bert.get("epochs") or not previous_bert.get("validation_macro_f1"):
            raise RuntimeError("Prior DistilBERT training results are required to continue.")

    data_path = download_source(data_path)
    old_frame, old_splits, old_keys, old_cleaning = load_old_data()
    new_frame, new_cleaning = load_new_reviews(data_path, old_keys)

    new_train, new_validation, new_test = course_group_split(new_frame)
    train = pd.concat([old_splits["train"], new_train], ignore_index=True)
    validation = pd.concat([old_splits["validation"], new_validation], ignore_index=True)
    old_test = old_splits["test"].reset_index(drop=True)

    for name, frame in (
        ("train", train),
        ("validation", validation),
        ("new_test", new_test),
        ("legacy_test", old_test),
    ):
        frame[["text", "label"]].to_csv(
            WORK / f"coursera_updated_{name}.csv", index=False, encoding="utf-8-sig"
        )
    train_groups = set(new_train["course_id"])
    validation_groups = set(new_validation["course_id"])
    test_groups = set(new_test["course_id"])
    if train_groups & validation_groups or train_groups & test_groups or validation_groups & test_groups:
        raise RuntimeError("Course IDs overlap between new-source train, validation, and test splits.")

    completed_epoch = max(
        (item["epoch"] for item in previous_bert.get("epochs", [])), default=0
    )
    results = {
        "sources": {
            "new_dataset_page": SOURCE_PAGE,
            "new_download_url": SOURCE_URL,
            "new_repository_commit": SOURCE_COMMIT,
            "new_dataset_license": SOURCE_LICENSE,
            "new_dataset_license_note": "The dataset listing was updated in 2026, but the review dates span the range recorded below and the repository does not declare a dataset license. Local exploratory use only; verify rights before redistribution.",
            "old_dataset_page": "https://huggingface.co/datasets/MungunshagaiT/coursera-reviews",
            "old_dataset_license": "No explicit license declared in the repository metadata.",
            "new_raw_sha256": hash_file(data_path),
        },
        "labels": {
            "rating_mapping": {"1-2": "负面", "3": "中性", "4-5": "正面"},
            "note": "Uses original review text and star rating; reviewer names, course names, URLs, and other metadata are excluded from model features.",
        },
        "cleaning": {
            "previous_coursera_source": old_cleaning,
            "new_coursera_source": new_cleaning,
        },
        "split_rows": {
            "new_source_train": len(new_train),
            "new_source_validation": len(new_validation),
            "new_source_course_holdout_test": len(new_test),
            "old_source_train_added": len(old_splits["train"]),
            "old_source_validation_added": len(old_splits["validation"]),
            "legacy_coursera_test": len(old_test),
            "combined_train": len(train),
            "combined_validation": len(validation),
            "new_source_unique_courses": int(new_frame["course_id"].nunique()),
            "course_group_overlap": 0,
        },
        "class_counts": {
            "new_source": dict(Counter(new_frame["label"])),
            "combined_train": dict(Counter(train["label"])),
            "combined_validation": dict(Counter(validation["label"])),
        },
        "model_name": MODEL_NAME,
        "max_length": MAX_LENGTH,
        "epochs": completed_epoch + epochs if continue_from_updated else epochs,
        "experiments": previous.get("experiments", {}),
    }

    if skip_svm:
        svm_model = joblib.load(OUT / "coursera_updated_english_tfidf_svm.joblib")
        svm_result = {
            "selected_C": svm_model.named_steps["svm"].C,
            "validation_macro_f1": f1_score(
                validation["label"],
                svm_model.predict(validation["text"]),
                labels=LABELS,
                average="macro",
            ),
            "new_source_course_holdout": evaluate_model(svm_model, new_test),
            "legacy_coursera_test": evaluate_model(svm_model, old_test),
            "model_file": "coursera_updated_english_tfidf_svm.joblib",
        }
    else:
        svm_result = train_svm(train, validation, new_test, old_test)
    results["experiments"]["updated_coursera_english_tfidf_svm"] = svm_result

    baseline_svm = joblib.load(OUT / "coursera_english_tfidf_svm.joblib")
    results["baselines"] = {
        "old_tfidf_svm": {
            "new_source_course_holdout": evaluate_model(baseline_svm, new_test),
            "legacy_coursera_test": evaluate_model(baseline_svm, old_test),
        }
    }
    if not svm_only:
        device = torch.device(
            "cuda"
            if device_mode == "cuda" or (device_mode == "auto" and torch.cuda.is_available())
            else "cpu"
        )
        baseline_bert_dir = OUT / "coursera_english_distilbert"
        results["baselines"]["old_distilbert"] = {
            "new_source_course_holdout": predict_bert(
                baseline_bert_dir, new_test, device
            ),
            "legacy_coursera_test": predict_bert(baseline_bert_dir, old_test, device),
        }
        results["experiments"]["updated_coursera_english_distilbert"] = train_bert(
            train,
            validation,
            new_test,
            old_test,
            device_mode,
            epochs,
            continue_from_updated,
            previous_bert,
        )

    results_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Results: {results_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Refresh Coursera sentiment models with a course-disjoint rating dataset."
    )
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--data-file", type=Path, default=UPDATED_DATA)
    parser.add_argument("--svm-only", action="store_true")
    parser.add_argument("--skip-svm", action="store_true")
    parser.add_argument(
        "--continue-from-updated",
        action="store_true",
        help="Continue DistilBERT training from its saved updated model weights.",
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")
    main(
        args.device,
        args.data_file,
        args.svm_only,
        args.epochs,
        args.skip_svm,
        args.continue_from_updated,
    )
