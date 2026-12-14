import json
import random
from itertools import product
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


OUT = Path(__file__).resolve().parent
LABELS = ["负面", "中性", "正面"]
SEED = 42


def make_synthetic_reviews():
    positive_openers = ["老师讲解清楚", "课程内容实用", "课堂安排合理", "老师准备充分", "案例选择贴近实际",
                        "课程结构清晰", "课堂互动充分", "作业反馈及时", "学习资料完整", "课程节奏合适"]
    positive_topics = ["知识点容易理解", "能联系实际应用", "重点总结得明确", "讨论很有收获", "练习有助于巩固",
                       "示例讲得具体", "学习目标很明确", "答疑帮助很大", "内容安排有条理", "课堂体验不错"]
    positive_ends = ["整体很满意", "对学习很有帮助", "愿意推荐这门课", "比预期收获更多", "希望继续开设"]

    neutral_starts = ["本课程", "课程每周", "本学期课程", "课堂主要", "课程安排"]
    neutral_facts = ["每周安排两次课", "主要介绍基础概念", "包含讲授和练习环节", "期末有一次课程考核", "使用线上平台发布资料",
                     "课堂在教学楼进行", "课程共安排十六周", "平时需要提交作业", "教学内容分为若干单元", "课程提供阅读材料"]
    neutral_ends = ["以上是课程安排", "具体时间见课程通知", "按教学计划进行", "相关资料在平台查看", "考核方式以通知为准"]

    negative_openers = ["课程进度太快", "讲解不够清楚", "作业数量偏多", "课堂安排不太合理", "答疑回复不及时",
                        "案例内容比较陈旧", "课程资料不够完整", "课堂互动比较少", "考核要求不明确", "学习负担有些重"]
    negative_topics = ["很多内容没能理解", "练习和讲解衔接不好", "重点不够突出", "反馈信息比较少", "复习时间不充足",
                       "实际帮助有限", "部分知识点跳得太快", "课程体验不理想", "学习效果受到影响", "希望后续能够改进"]
    negative_ends = ["整体感受不太好", "这点比较影响学习", "希望下次调整", "目前不太满意", "和预期有些差距"]

    rng = random.Random(SEED)
    rows = []
    pools = [
        ("正面", product(positive_openers, positive_topics, positive_ends),
         lambda parts: f"{parts[0]}，{parts[1]}，{parts[2]}。"),
        ("中性", product(neutral_starts, neutral_facts, neutral_ends),
         lambda parts: f"{parts[0]}{parts[1]}，{parts[2]}。"),
        ("负面", product(negative_openers, negative_topics, negative_ends),
         lambda parts: f"{parts[0]}，{parts[1]}，{parts[2]}。"),
    ]
    for label, combinations, render in pools:
        samples = rng.sample(list(combinations), 200)
        rows.extend({"text": render(parts), "label": label} for parts in samples)
    rng.shuffle(rows)
    return pd.DataFrame(rows)


def make_model(c):
    return Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char", ngram_range=(1, 3), min_df=1, sublinear_tf=True)),
        ("svm", LinearSVC(class_weight="balanced", C=c, random_state=SEED)),
    ])


def main():
    data = make_synthetic_reviews()
    csv_path = OUT / "synthetic_course_reviews.csv"
    data.to_csv(csv_path, index=False, encoding="utf-8-sig")

    train_df, temp_df = train_test_split(data, test_size=0.30, random_state=SEED, stratify=data["label"])
    valid_df, test_df = train_test_split(temp_df, test_size=0.50, random_state=SEED, stratify=temp_df["label"])

    best_c, best_f1 = None, -1
    for c in [0.1, 1.0, 10.0]:
        candidate = make_model(c)
        candidate.fit(train_df["text"], train_df["label"])
        pred = candidate.predict(valid_df["text"])
        score = f1_score(valid_df["label"], pred, labels=LABELS, average="macro")
        if score > best_f1:
            best_c, best_f1 = c, score

    fit_df = pd.concat([train_df, valid_df])
    model = make_model(best_c)
    model.fit(fit_df["text"], fit_df["label"])
    pred = model.predict(test_df["text"])
    result = {
        "data_note": "合成示例数据，仅用于验证流程，不代表真实课程评价效果。",
        "total_rows": len(data),
        "class_counts": data["label"].value_counts().reindex(LABELS).to_dict(),
        "split_sizes": {"train": len(train_df), "validation": len(valid_df), "test": len(test_df)},
        "model": "Character TF-IDF + LinearSVC",
        "selected_C": best_c,
        "validation_macro_f1": best_f1,
        "test_accuracy": accuracy_score(test_df["label"], pred),
        "test_macro_f1": f1_score(test_df["label"], pred, labels=LABELS, average="macro"),
        "labels_order": LABELS,
        "confusion_matrix": confusion_matrix(test_df["label"], pred, labels=LABELS).tolist(),
        "classification_report": classification_report(test_df["label"], pred, labels=LABELS, output_dict=True, zero_division=0),
    }
    joblib.dump(model, OUT / "course_sentiment_svm.joblib")
    (OUT / "training_results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"CSV: {csv_path}")
    print(f"Model: {OUT / 'course_sentiment_svm.joblib'}")


if __name__ == "__main__":
    main()
