import ast
import json
import random
import re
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


SOURCE_URL = (
    "https://raw.githubusercontent.com/HayleyLiu97/"
    "ASQP-Dataset-For-Chinese-MOOC-Reviews/main/MOOC_QUAD_ALL.txt"
)
SOURCE_PAGE = "https://github.com/HayleyLiu97/ASQP-Dataset-For-Chinese-MOOC-Reviews"
LABELS = ["负面", "中性", "正面"]
SEED = 42
OUT = Path(__file__).resolve().parent
WORK = OUT.parent / "work"


def anonymize(text):
    text = re.sub(r"https?://\S+|www\.\S+", "网址", text, flags=re.I)
    text = re.sub(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", "邮箱", text)
    text = re.sub(r"(?<!\d)1[3-9]\d{9}(?!\d)", "电话", text)
    text = re.sub(r"(?<!\d)\d{15,18}(?!\d)", "证件号", text)
    text = re.sub(r"[\u4e00-\u9fff]{1,3}(?:老师|教授)", "教师", text)
    return re.sub(r"\s+", " ", text).strip()


def download_source():
    WORK.mkdir(parents=True, exist_ok=True)
    raw_path = WORK / "MOOC_QUAD_ALL.txt"
    if not raw_path.exists():
        request = urllib.request.Request(SOURCE_URL, headers={"User-Agent": "course-sentiment-research/1.0"})
        with urllib.request.urlopen(request, timeout=60) as response:
            raw_path.write_bytes(response.read())
    return raw_path


def load_reviews(path):
    by_text = {}
    conflicts = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if "####" not in line:
            continue
        raw_text, raw_annotations = line.split("####", 1)
        try:
            annotations = ast.literal_eval(raw_annotations)
        except (ValueError, SyntaxError):
            continue
        positive = sum(item[2] == "positive" for item in annotations if len(item) > 2)
        negative = sum(item[2] == "negative" for item in annotations if len(item) > 2)
        if positive == negative == 0:
            continue
        label = "正面" if positive > negative else "负面" if negative > positive else "中性"
        text = anonymize(raw_text)
        if len(text) < 5 or len(text) > 500:
            continue
        if text in by_text and by_text[text] != label:
            conflicts.add(text)
        else:
            by_text[text] = label
    for text in conflicts:
        by_text.pop(text, None)
    return [{"text": text, "label": label} for text, label in by_text.items()]


def build_model(c):
    return Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char", ngram_range=(1, 3), min_df=2, sublinear_tf=True)),
        ("svm", LinearSVC(class_weight="balanced", C=c, random_state=SEED)),
    ])


def main():
    candidates = load_reviews(download_source())
    counts = Counter(row["label"] for row in candidates)
    frame = pd.DataFrame(candidates).sample(frac=1, random_state=SEED).reset_index(drop=True)
    if not all(label in counts for label in LABELS):
        raise RuntimeError(f"Missing one or more classes: {counts}")
    clean_data_path = WORK / "public_mooc_reviews_clean.csv"
    frame.to_csv(clean_data_path, index=False, encoding="utf-8-sig")

    train_df, temp_df = train_test_split(frame, test_size=0.30, random_state=SEED, stratify=frame["label"])
    valid_df, test_df = train_test_split(temp_df, test_size=0.50, random_state=SEED, stratify=temp_df["label"])

    best_c, best_f1 = None, -1
    for c in [0.01, 0.1, 1.0, 10.0, 100.0]:
        candidate = build_model(c)
        candidate.fit(train_df["text"], train_df["label"])
        score = f1_score(valid_df["label"], candidate.predict(valid_df["text"]), labels=LABELS, average="macro")
        if score > best_f1:
            best_c, best_f1 = c, score

    train_valid = pd.concat([train_df, valid_df])
    model = build_model(best_c)
    model.fit(train_valid["text"], train_valid["label"])
    prediction = model.predict(test_df["text"])
    results = {
        "source": SOURCE_PAGE,
        "source_note": "Public Chinese MOOC aspect-polarity corpus. The repository has no explicit license file.",
        "label_note": "Weak document labels: aspect-polarity majority; ties between positive and negative aspects are labeled neutral/balanced. Not manually annotated neutral sentiment.",
        "privacy_processing": "Removed email, phone, URL, ID-like strings, and names immediately before teacher/professor titles.",
        "candidate_counts_after_cleaning": dict(counts),
        "used_rows": len(frame),
        "class_counts": dict(Counter(frame["label"])),
        "split_sizes": {"train": len(train_df), "validation": len(valid_df), "test": len(test_df)},
        "model": "Character TF-IDF + LinearSVC",
        "selected_C": best_c,
        "validation_macro_f1": best_f1,
        "test_accuracy": accuracy_score(test_df["label"], prediction),
        "test_macro_f1": f1_score(test_df["label"], prediction, labels=LABELS, average="macro"),
        "labels_order": LABELS,
        "confusion_matrix": confusion_matrix(test_df["label"], prediction, labels=LABELS).tolist(),
        "classification_report": classification_report(test_df["label"], prediction, labels=LABELS, output_dict=True, zero_division=0),
    }
    model_path = OUT / "course_sentiment_svm_full_mooc.joblib"
    results_path = OUT / "full_mooc_training_results.json"
    joblib.dump(model, model_path)
    results_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=True, indent=2))
    print(f"Model: {model_path}")
    print(f"Results: {results_path}")
    print(f"Private working dataset: {clean_data_path}")


if __name__ == "__main__":
    main()
