import ast
import json
import re
import urllib.request
from collections import Counter
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


OUT = Path(__file__).resolve().parent
WORK = OUT.parent / "work"
SEED = 42
LABELS = ["负面", "中性", "正面"]
ICOURSE = "https://raw.githubusercontent.com/Applicant-AIED/BERT-POS-DATA/main"
MOOC_SOURCE = (
    "https://raw.githubusercontent.com/HayleyLiu97/"
    "ASQP-Dataset-For-Chinese-MOOC-Reviews/main/MOOC_QUAD_ALL.txt"
)


def fetch(url, path):
    if not path.exists():
        request = urllib.request.Request(url, headers={"User-Agent": "course-sentiment-research/1.0"})
        with urllib.request.urlopen(request, timeout=60) as response:
            path.write_bytes(response.read())
    return path


def anonymize(text):
    text = re.sub(r"https?://\S+|www\.\S+", "网址", text, flags=re.I)
    text = re.sub(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", "邮箱", text)
    text = re.sub(r"(?<!\d)1[3-9]\d{9}(?!\d)", "电话", text)
    text = re.sub(r"(?<!\d)\d{15,18}(?!\d)", "证件号", text)
    text = re.sub(r"[\u4e00-\u9fff]{1,3}(?:老师|教授)", "教师", text)
    return re.sub(r"\s+", " ", text).strip()


def deduplicate(rows):
    by_text, conflicts = {}, set()
    for text, label in rows:
        text = anonymize(text)
        if len(text) < 3 or len(text) > 1000:
            continue
        if text in by_text and by_text[text] != label:
            conflicts.add(text)
        else:
            by_text[text] = label
    for text in conflicts:
        by_text.pop(text, None)
    return [{"text": text, "label": label} for text, label in by_text.items()], len(conflicts)


def read_icourse_tsv(path):
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    header = lines[0].split("\t")
    label_first = header[0].strip().lower() == "label"
    result = []
    for line in lines[1:]:
        fields = line.split("\t")
        if len(fields) < 2:
            continue
        raw_label = fields[0].strip() if label_first else fields[-1].strip()
        raw_text = "\t".join(fields[1:]) if label_first else "\t".join(fields[:-1])
        try:
            label_id = int(raw_label)
        except ValueError:
            continue
        if label_id not in (0, 1):
            continue
        result.append((raw_text, "正面" if label_id == 1 else "负面"))
    return result


def read_mooc(path):
    result = []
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
        if positive + negative == 0:
            continue
        label = "正面" if positive > negative else "负面" if negative > positive else "中性"
        result.append((text, label))
    return result


def make_pipeline(model_kind, c):
    classifier = (
        LinearSVC(class_weight="balanced", C=c, random_state=SEED)
        if model_kind == "svm"
        else LogisticRegression(class_weight="balanced", C=c, max_iter=2000, random_state=SEED)
    )
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            analyzer="char", ngram_range=(1, 3), min_df=2,
            max_features=200000, sublinear_tf=True,
        )),
        ("classifier", classifier),
    ])


def tune(model_kind, base_rows, validation):
    best_c, best_score = None, -1
    train_texts = [row["text"] for row in base_rows]
    train_labels = [row["label"] for row in base_rows]
    for c in [0.01, 0.1, 1.0, 10.0]:
        candidate = make_pipeline(model_kind, c)
        candidate.fit(train_texts, train_labels)
        pred = candidate.predict(validation["text"])
        score = f1_score(validation["label"], pred, labels=LABELS, average="macro")
        if score > best_score:
            best_c, best_score = c, score
    return best_c, best_score


def evaluate_three_class(model, test):
    pred = model.predict(test["text"])
    return {
        "rows": len(test),
        "accuracy": accuracy_score(test["label"], pred),
        "macro_f1": f1_score(test["label"], pred, labels=LABELS, average="macro"),
        "labels_order": LABELS,
        "confusion_matrix": confusion_matrix(test["label"], pred, labels=LABELS).tolist(),
        "classification_report": classification_report(
            test["label"], pred, labels=LABELS, output_dict=True, zero_division=0
        ),
    }


def evaluate_binary_external(model, test):
    truth = test["label"].tolist()
    pred = model.predict(test["text"])
    covered = [p != "中性" for p in pred]
    return {
        "rows": len(test),
        "strict_accuracy_neutral_counts_as_wrong": accuracy_score(truth, pred),
        "non_neutral_coverage": sum(covered) / len(covered),
        "accuracy_when_model_predicts_positive_or_negative": (
            accuracy_score([y for y, c in zip(truth, covered) if c], [p for p, c in zip(pred, covered) if c])
            if any(covered) else None
        ),
        "predicted_neutral": sum(not value for value in covered),
    }


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    paths = {
        "manual": fetch(f"{ICOURSE}/Supervised/train_supervised.tsv", WORK / "icourse_manual_train.tsv"),
        "semi": fetch(f"{ICOURSE}/Semi-supervised/train_semi_supervised.tsv", WORK / "icourse_semi_train.tsv"),
        "icourse_test": fetch(f"{ICOURSE}/Test/test_label_5044.tsv", WORK / "icourse_test_5044.tsv"),
        "mooc": fetch(MOOC_SOURCE, WORK / "MOOC_QUAD_ALL.txt"),
    }

    manual, manual_conflicts = deduplicate(read_icourse_tsv(paths["manual"]))
    semi, semi_conflicts = deduplicate(read_icourse_tsv(paths["semi"]))
    external, external_conflicts = deduplicate(read_icourse_tsv(paths["icourse_test"]))
    mooc, mooc_conflicts = deduplicate(read_mooc(paths["mooc"]))

    external_texts = {row["text"] for row in external}
    mooc = [row for row in mooc if row["text"] not in external_texts]
    mooc_frame = pd.DataFrame(mooc).sample(frac=1, random_state=SEED).reset_index(drop=True)
    mooc_train, remainder = train_test_split(
        mooc_frame, test_size=0.30, random_state=SEED, stratify=mooc_frame["label"]
    )
    mooc_validation, mooc_test = train_test_split(
        remainder, test_size=0.50, random_state=SEED, stratify=remainder["label"]
    )
    holdout_texts = set(mooc_validation["text"]) | set(mooc_test["text"]) | external_texts
    manual = [row for row in manual if row["text"] not in holdout_texts]
    semi = [row for row in semi if row["text"] not in holdout_texts]
    manual_texts = {row["text"] for row in manual}
    semi = [row for row in semi if row["text"] not in manual_texts]
    external = [row for row in external if row["text"] not in manual_texts]

    train_rows = mooc_train.to_dict("records")
    valid_rows = mooc_validation.to_dict("records")
    test_rows = mooc_test.to_dict("records")
    mooc_train_valid = train_rows + valid_rows
    experiments = [
        ("mooc_3class_svm", "svm", mooc_train_valid),
        ("mooc_plus_icourse_manual_svm", "svm", mooc_train_valid + manual),
        ("mooc_plus_manual_and_pseudo_svm", "svm", mooc_train_valid + manual + semi),
        ("mooc_plus_manual_and_pseudo_logreg", "logreg", mooc_train_valid + manual + semi),
    ]

    results = {
        "sources": {
            "chinese_mooc": MOOC_SOURCE,
            "icourse_dataset": "https://github.com/Applicant-AIED/BERT-POS-DATA",
            "icourse_dataset_notes": "11,314 manually annotated train comments, 17,393 semi-supervised comments (30% manual / 70% generated labels), and labeled test files.",
        },
        "license_note": "Neither source repository declares an explicit data license; raw reviews are kept in the local work directory, not outputs.",
        "label_notes": {
            "icourse": "Dataset examples support label 1=positive and 0=negative; binary labels have no neutral class.",
            "mooc": "Aspect-polarity majority; positive/negative ties are labeled neutral/balanced. This is weak document-level labeling.",
        },
        "privacy_processing": "Removed email, phone, URL, ID-like strings, and names immediately before teacher/professor titles.",
        "dedup_conflict_counts": {
            "icourse_manual": manual_conflicts,
            "icourse_pseudo": semi_conflicts,
            "icourse_external_test": external_conflicts,
            "mooc": mooc_conflicts,
        },
        "data_counts": {
            "mooc_after_cleaning": dict(Counter(row["label"] for row in mooc)),
            "icourse_manual_after_cleaning": dict(Counter(row["label"] for row in manual)),
            "icourse_pseudo_after_cleaning": dict(Counter(row["label"] for row in semi)),
            "icourse_external_test_after_overlap_removal": dict(Counter(row["label"] for row in external)),
            "mooc_split_sizes": {"train": len(train_rows), "validation": len(valid_rows), "test": len(test_rows)},
        },
        "experiments": {},
    }

    for name, model_kind, final_train in experiments:
        # Tune on the same held-out validation split; fit the final model on train+validation.
        tuning_train = train_rows
        if name != "mooc_3class_svm":
            tuning_train = train_rows + manual
            if "pseudo" in name:
                tuning_train += semi
        best_c, validation_f1 = tune(model_kind, tuning_train, mooc_validation)
        model = make_pipeline(model_kind, best_c)
        model.fit([row["text"] for row in final_train], [row["label"] for row in final_train])
        result = {
            "model": "Character TF-IDF + " + ("LinearSVC" if model_kind == "svm" else "LogisticRegression"),
            "train_rows": len(final_train),
            "selected_C": best_c,
            "validation_macro_f1": validation_f1,
            "mooc_heldout_test": evaluate_three_class(model, pd.DataFrame(test_rows)),
            "icourse_external_binary_test": evaluate_binary_external(model, pd.DataFrame(external)),
        }
        model_path = OUT / f"{name}.joblib"
        joblib.dump(model, model_path)
        result["model_file"] = model_path.name
        results["experiments"][name] = result

    binary_frame = pd.DataFrame(manual).sample(frac=1, random_state=SEED).reset_index(drop=True)
    binary_train, binary_valid = train_test_split(
        binary_frame, test_size=0.15, random_state=SEED, stratify=binary_frame["label"]
    )
    binary_c, binary_val_f1 = None, -1
    binary_labels = ["负面", "正面"]
    for c in [0.01, 0.1, 1.0, 10.0]:
        candidate = make_pipeline("svm", c)
        candidate.fit(binary_train["text"], binary_train["label"])
        pred = candidate.predict(binary_valid["text"])
        score = f1_score(binary_valid["label"], pred, labels=binary_labels, average="macro")
        if score > binary_val_f1:
            binary_c, binary_val_f1 = c, score
    binary_model = make_pipeline("svm", binary_c)
    binary_model.fit(binary_frame["text"], binary_frame["label"])
    binary_test_df = pd.DataFrame(external)
    binary_pred = binary_model.predict(binary_test_df["text"])
    binary_name = "icourse_manual_binary_svm.joblib"
    joblib.dump(binary_model, OUT / binary_name)
    results["experiments"]["icourse_manual_binary_svm"] = {
        "model": "Character TF-IDF + LinearSVC",
        "train_rows": len(binary_frame),
        "selected_C": binary_c,
        "validation_macro_f1": binary_val_f1,
        "external_test_rows": len(binary_test_df),
        "external_test_accuracy": accuracy_score(binary_test_df["label"], binary_pred),
        "external_test_macro_f1": f1_score(binary_test_df["label"], binary_pred, labels=binary_labels, average="macro"),
        "labels_order": binary_labels,
        "confusion_matrix": confusion_matrix(binary_test_df["label"], binary_pred, labels=binary_labels).tolist(),
        "classification_report": classification_report(binary_test_df["label"], binary_pred, labels=binary_labels, output_dict=True, zero_division=0),
        "model_file": binary_name,
    }

    results_path = OUT / "multisource_training_results.json"
    results_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=True, indent=2))
    print(f"Results: {results_path}")


if __name__ == "__main__":
    main()
