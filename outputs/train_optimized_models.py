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
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


OUT = Path(__file__).resolve().parent
WORK = OUT.parent / "work"
SEED = 42
THREE_LABELS = ["负面", "中性", "正面"]
BINARY_LABELS = ["负面", "正面"]
MODEL_NAME = "hfl/rbt3"
MAX_LENGTH = 96
EPOCHS = 2
MOOC_URL = (
    "https://raw.githubusercontent.com/HayleyLiu97/"
    "ASQP-Dataset-For-Chinese-MOOC-Reviews/main/MOOC_QUAD_ALL.txt"
)
ICOURSE_BASE = "https://raw.githubusercontent.com/Applicant-AIED/BERT-POS-DATA/main"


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
        ch.lower() for ch in text
        if not ch.isspace() and unicodedata.category(ch)[0] not in {"P", "S"}
    )


def deduplicate(rows):
    chosen, conflicts = {}, set()
    for text, label, metadata in rows:
        text = anonymize(text)
        key = normalized_key(text)
        if len(key) < 3 or len(text) > 1000:
            continue
        if key in chosen and chosen[key]["label"] != label:
            conflicts.add(key)
        else:
            chosen[key] = {"text": text, "label": label, **metadata}
    for key in conflicts:
        chosen.pop(key, None)
    return list(chosen.values()), len(conflicts)


def read_icourse(path):
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    if not lines:
        return []
    header = [field.strip().lower() for field in lines[0].split("\t")]
    label_first = header[0] == "label"
    result = []
    for line in lines[1:]:
        fields = line.split("\t")
        if len(fields) < 2:
            continue
        label_raw = fields[0].strip() if label_first else fields[-1].strip()
        text = "\t".join(fields[1:]) if label_first else "\t".join(fields[:-1])
        if label_raw not in {"0", "1"}:
            continue
        result.append((text, "正面" if label_raw == "1" else "负面", {"source": path.name}))
    return result


def read_mooc(path):
    result, neutral_candidates = [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        if "####" not in line:
            continue
        text, raw_annotations = line.split("####", 1)
        try:
            annotations = ast.literal_eval(raw_annotations)
        except (ValueError, SyntaxError):
            continue
        positive = sum(len(item) > 2 and item[2] == "positive" for item in annotations)
        negative = sum(len(item) > 2 and item[2] == "negative" for item in annotations)
        if not positive and not negative:
            neutral_candidates.append((text, "unlabeled_no_aspects"))
        elif positive == negative:
            neutral_candidates.append((text, "weak_label_positive_negative_tie"))
            result.append((text, "中性", {"source": "MOOC_QUAD_ALL", "label_quality": "weak_tie"}))
        else:
            label = "正面" if positive > negative else "负面"
            result.append((text, label, {"source": "MOOC_QUAD_ALL", "label_quality": "aspect_majority"}))

    candidate_by_key = {}
    for text, reason in neutral_candidates:
        text = anonymize(text)
        key = normalized_key(text)
        if len(key) >= 3:
            candidate_by_key.setdefault(key, {"text": text, "candidate_reason": reason})
    return result, list(candidate_by_key.values())


def make_svm(c):
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            analyzer="char", ngram_range=(1, 3), min_df=2,
            max_features=250000, sublinear_tf=True,
        )),
        ("svm", LinearSVC(class_weight="balanced", C=c, random_state=SEED)),
    ])


def fit_svm(train, validation, test, labels, out_path):
    best_c, best_score = None, -1
    for c in [0.01, 0.1, 1.0, 10.0]:
        candidate = make_svm(c)
        candidate.fit(train["text"], train["label"])
        score = f1_score(validation["label"], candidate.predict(validation["text"]), labels=labels, average="macro")
        if score > best_score:
            best_c, best_score = c, score
    model = make_svm(best_c)
    model.fit(train["text"], train["label"])
    joblib.dump(model, out_path)
    return model, best_c, best_score, evaluate(model.predict(test["text"]), test["label"], labels)


def evaluate(prediction, truth, labels):
    return {
        "rows": len(truth),
        "accuracy": accuracy_score(truth, prediction),
        "macro_f1": f1_score(truth, prediction, labels=labels, average="macro"),
        "labels_order": labels,
        "confusion_matrix": confusion_matrix(truth, prediction, labels=labels).tolist(),
        "classification_report": classification_report(
            truth, prediction, labels=labels, output_dict=True, zero_division=0
        ),
    }


def fit_bert(train, validation, test, labels, model_dir, task_name, device_mode):
    import numpy as np
    import torch
    from sklearn.utils.class_weight import compute_class_weight
    from torch.utils.data import DataLoader, TensorDataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    if device_mode == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but this Python environment cannot access a CUDA GPU.")
    use_cuda = device_mode == "cuda" or (device_mode == "auto" and torch.cuda.is_available())
    device = torch.device("cuda" if use_cuda else "cpu")
    device_name = torch.cuda.get_device_name(0) if use_cuda else "CPU"
    print(f"{task_name}: using {device_name}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    label_to_id = {label: index for index, label in enumerate(labels)}
    id_to_label = {index: label for label, index in label_to_id.items()}

    def tensors(frame):
        encoded = tokenizer(
            frame["text"].tolist(), truncation=True, padding="max_length",
            max_length=MAX_LENGTH, return_tensors="pt",
        )
        targets = torch.tensor([label_to_id[label] for label in frame["label"]], dtype=torch.long)
        return TensorDataset(encoded["input_ids"], encoded["attention_mask"], targets)

    train_loader = DataLoader(tensors(train), batch_size=16, shuffle=True)
    val_data = tensors(validation)
    val_loader = DataLoader(val_data, batch_size=32, shuffle=False)
    test_data = tensors(test)
    test_loader = DataLoader(test_data, batch_size=32, shuffle=False)
    class_weights = compute_class_weight(
        class_weight="balanced", classes=np.array(labels), y=train["label"].to_numpy()
    )
    weights = torch.tensor(class_weights, dtype=torch.float32, device=device)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(labels), id2label=id_to_label, label2id=label_to_id
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)

    best_score, best_epoch, best_state = -1.0, 0, None
    epoch_results = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for input_ids, attention_mask, targets in train_loader:
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            targets = targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            loss = torch.nn.functional.cross_entropy(logits, targets, weight=weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        model.eval()
        val_pred, val_true = [], []
        with torch.no_grad():
            for input_ids, attention_mask, targets in val_loader:
                logits = model(input_ids.to(device), attention_mask=attention_mask.to(device)).logits
                val_pred.extend(logits.argmax(dim=1).cpu().tolist())
                val_true.extend(targets.tolist())
        val_labels = [id_to_label[index] for index in val_true]
        val_predictions = [id_to_label[index] for index in val_pred]
        score = f1_score(val_labels, val_predictions, labels=labels, average="macro")
        epoch_results.append({
            "epoch": epoch,
            "mean_train_loss": total_loss / max(1, len(train_loader)),
            "validation_macro_f1": score,
        })
        print(
            f"{task_name}: epoch {epoch}/{EPOCHS}, "
            f"train_loss={epoch_results[-1]['mean_train_loss']:.4f}, "
            f"validation_macro_f1={score:.4f}",
            flush=True,
        )
        if score > best_score:
            best_score, best_epoch = score, epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.to(device)
    model.eval()
    test_pred, test_true = [], []
    with torch.no_grad():
        for input_ids, attention_mask, targets in test_loader:
            logits = model(input_ids.to(device), attention_mask=attention_mask.to(device)).logits
            test_pred.extend(logits.argmax(dim=1).cpu().tolist())
            test_true.extend(targets.tolist())
    test_truth = [id_to_label[index] for index in test_true]
    test_predictions = [id_to_label[index] for index in test_pred]
    model_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)
    return {
        "model": f"{MODEL_NAME} fine-tuned classifier",
        "device": str(device),
        "best_epoch": best_epoch,
        "epochs": epoch_results,
        "validation_macro_f1": best_score,
        "test": evaluate(test_predictions, test_truth, labels),
        "model_dir": str(model_dir),
    }


def write_candidate_sheet(candidates, path):
    frame = pd.DataFrame(candidates)
    frame.insert(0, "candidate_id", [f"N{i:04d}" for i in range(1, len(frame) + 1)])
    frame["review_label"] = ""
    frame["review_note"] = ""
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    return len(frame)


def hash_texts(frame):
    digest = hashlib.sha256()
    for text, label in zip(frame["text"], frame["label"]):
        digest.update((normalized_key(text) + "\t" + label + "\n").encode("utf-8"))
    return digest.hexdigest()


def main(device_mode="auto"):
    WORK.mkdir(parents=True, exist_ok=True)
    mooc_path = download(MOOC_URL, WORK / "MOOC_QUAD_ALL.txt")
    manual_path = download(
        f"{ICOURSE_BASE}/Supervised/train_supervised.tsv", WORK / "icourse_manual_train.tsv"
    )
    external_path = download(
        f"{ICOURSE_BASE}/Test/test_label_5044.tsv", WORK / "icourse_test_5044.tsv"
    )
    mooc_rows, neutral_candidates = read_mooc(mooc_path)
    mooc, mooc_conflicts = deduplicate(mooc_rows)
    manual, manual_conflicts = deduplicate(read_icourse(manual_path))
    external, external_conflicts = deduplicate(read_icourse(external_path))

    mooc_keys = {normalized_key(row["text"]) for row in mooc}
    manual = [row for row in manual if normalized_key(row["text"]) not in mooc_keys]
    training_keys = mooc_keys | {normalized_key(row["text"]) for row in manual}
    external = [row for row in external if normalized_key(row["text"]) not in training_keys]

    mooc_frame = pd.DataFrame(mooc).sample(frac=1, random_state=SEED).reset_index(drop=True)
    mc_train, mc_remaining = train_test_split(
        mooc_frame, test_size=0.30, random_state=SEED, stratify=mooc_frame["label"]
    )
    mc_validation, mc_test = train_test_split(
        mc_remaining, test_size=0.50, random_state=SEED, stratify=mc_remaining["label"]
    )
    binary_frame = pd.DataFrame(manual).sample(frac=1, random_state=SEED).reset_index(drop=True)
    bi_train, bi_validation = train_test_split(
        binary_frame, test_size=0.15, random_state=SEED, stratify=binary_frame["label"]
    )
    external_frame = pd.DataFrame(external).reset_index(drop=True)

    candidate_path = OUT / "neutral_review_queue.csv"
    candidate_count = write_candidate_sheet(neutral_candidates, candidate_path)
    # Persist split records locally so all model runs can reuse identical examples.
    for name, frame in {
        "mooc_train": mc_train,
        "mooc_validation": mc_validation,
        "mooc_test": mc_test,
        "icourse_train": bi_train,
        "icourse_validation": bi_validation,
        "icourse_external_test": external_frame,
    }.items():
        frame[["text", "label"]].to_csv(WORK / f"optimized_{name}.csv", index=False, encoding="utf-8-sig")

    results = {
        "sources": {
            "mooc": MOOC_URL,
            "icourse": "https://github.com/Applicant-AIED/BERT-POS-DATA",
            "dataset_metadata_issue": "The repository README's prose assigns the 11,314 manual / 17,393 semi-supervised descriptions to filenames opposite the checked file row counts and folder names. This run uses Supervised/train_supervised.tsv as the manual 11k file based on path and observed rows; pseudo-label file is excluded.",
            "license_note": "The source repositories do not declare explicit licenses; raw source records stay in the local work directory.",
        },
        "labels": {
            "mooc": "positive/negative aspect majority; ties remain weak neutral/balanced labels",
            "icourse": "binary labels from the manually annotated training file, positive versus negative",
            "neutral_review_queue": "Blank review_label fields require human adjudication; no new human labels were fabricated.",
        },
        "preprocessing": {
            "pii_removal": ["email", "phone", "url", "ID-like strings", "names immediately before teacher/professor titles"],
            "deduplication": "Unicode NFKC, whitespace/punctuation/symbol-insensitive exact text keys; conflicting labels removed.",
            "cross_source_overlap": "MOOC and iCourse train overlap removed; external iCourse test overlaps with either train source removed.",
            "pseudo_labels": "Excluded from optimized main training because the earlier held-out experiment degraded three-class macro F1.",
        },
        "cleaned_counts": {
            "mooc_three_class": dict(Counter(row["label"] for row in mooc)),
            "icourse_manual_binary": dict(Counter(row["label"] for row in manual)),
            "icourse_external_test": dict(Counter(row["label"] for row in external)),
            "neutral_review_queue_rows": candidate_count,
            "conflicting_duplicates_removed": {
                "mooc": mooc_conflicts,
                "icourse_manual": manual_conflicts,
                "icourse_external": external_conflicts,
            },
        },
        "splits": {
            "mooc": {"train": len(mc_train), "validation": len(mc_validation), "test": len(mc_test)},
            "mooc_text_hashes": {
                "train": hash_texts(mc_train),
                "validation": hash_texts(mc_validation),
                "test": hash_texts(mc_test),
            },
            "icourse": {"train": len(bi_train), "validation": len(bi_validation), "external_test": len(external_frame)},
            "icourse_text_hashes": {
                "train": hash_texts(bi_train),
                "validation": hash_texts(bi_validation),
                "external_test": hash_texts(external_frame),
            },
        },
        "model_name": MODEL_NAME,
        "max_length": MAX_LENGTH,
        "epochs": EPOCHS,
        "requested_device_mode": device_mode,
        "experiments": {},
    }

    svm3_path = OUT / "optimized_mooc_tfidf_svm.joblib"
    model3, c3, val3, test3 = fit_svm(mc_train, mc_validation, mc_test, THREE_LABELS, svm3_path)
    results["experiments"]["mooc_three_class_tfidf_svm"] = {
        "selected_C": c3,
        "validation_macro_f1": val3,
        "test": test3,
        "model_file": svm3_path.name,
    }

    svm2_path = OUT / "optimized_icourse_tfidf_svm.joblib"
    model2, c2, val2, external_eval = fit_svm(
        bi_train, bi_validation, external_frame, BINARY_LABELS, svm2_path
    )
    results["experiments"]["icourse_binary_tfidf_svm"] = {
        "selected_C": c2,
        "validation_macro_f1": val2,
        "external_test": external_eval,
        "model_file": svm2_path.name,
    }

    results["experiments"]["mooc_three_class_chinese_roberta"] = fit_bert(
        mc_train, mc_validation, mc_test, THREE_LABELS,
        OUT / "optimized_mooc_chinese_roberta", "mooc_three_class", device_mode,
    )
    results["experiments"]["icourse_binary_chinese_roberta"] = fit_bert(
        bi_train, bi_validation, external_frame, BINARY_LABELS,
        OUT / "optimized_icourse_chinese_roberta", "icourse_binary", device_mode,
    )

    results_path = OUT / "optimized_model_comparison.json"
    results_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=True, indent=2))
    print(f"Results: {results_path}")
    print(f"Neutral adjudication sheet: {candidate_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train course-review sentiment models.")
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Device for RBT3 training: auto selects CUDA when available (default).",
    )
    main(parser.parse_args().device)
