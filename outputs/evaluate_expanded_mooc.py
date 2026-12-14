import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from train_expanded_mooc import LABELS, OUT, WORK, evaluate, evaluate_bert, make_tensors


def main(device_mode):
    if device_mode == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable in this Python environment.")
    use_cuda = device_mode == "cuda" or (device_mode == "auto" and torch.cuda.is_available())
    device = torch.device("cuda" if use_cuda else "cpu")
    amp_dtype = torch.bfloat16 if use_cuda and torch.cuda.is_bf16_supported() else torch.float16

    new_test = pd.read_csv(WORK / "expanded_mooc_new_test.csv", encoding="utf-8-sig")
    old_test = pd.read_csv(WORK / "expanded_mooc_legacy_test.csv", encoding="utf-8-sig")
    old_metrics = json.loads((OUT / "optimized_model_comparison.json").read_text(encoding="utf-8"))
    training_results = json.loads(
        (OUT / "expanded_mooc_training_results.json").read_text(encoding="utf-8")
    )

    old_svm = joblib.load(OUT / "optimized_mooc_tfidf_svm.joblib")
    old_svm_new_test = evaluate(old_svm, new_test)

    old_bert_dir = OUT / "optimized_mooc_chinese_roberta"
    tokenizer = AutoTokenizer.from_pretrained(str(old_bert_dir), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(old_bert_dir), local_files_only=True
    ).to(device)
    id_to_label = {int(index): label for index, label in model.config.id2label.items()}
    loader = DataLoader(
        make_tensors(new_test, tokenizer, {label: index for index, label in id_to_label.items()}),
        batch_size=32,
        shuffle=False,
        pin_memory=use_cuda,
    )
    old_bert_new_test = evaluate_bert(model, loader, id_to_label, device, amp_dtype)
    del model
    if use_cuda:
        torch.cuda.empty_cache()

    baseline = {
        "device": torch.cuda.get_device_name(0) if use_cuda else "CPU",
        "new_source_test": {
            "optimized_tfidf_svm": old_svm_new_test,
            "optimized_chinese_roberta": old_bert_new_test,
        },
        "legacy_mooc_test": {
            "optimized_tfidf_svm": old_metrics["experiments"]["mooc_three_class_tfidf_svm"]["test"],
            "optimized_chinese_roberta": old_metrics["experiments"]["mooc_three_class_chinese_roberta"]["test"],
            "expanded_tfidf_svm": training_results["experiments"]["expanded_tfidf_svm"]["legacy_mooc_test"],
            "expanded_chinese_roberta": training_results["experiments"]["expanded_chinese_roberta"]["legacy_mooc_test"],
        },
    }
    training_results["baseline_comparison"] = baseline
    result_path = OUT / "expanded_mooc_training_results.json"
    result_path.write_text(
        json.dumps(training_results, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    comparison = {
        dataset: {
            model_name: {
                "rows": result["rows"],
                "accuracy": result["accuracy"],
                "macro_f1": result["macro_f1"],
                "per_class_f1": {
                    label: result["classification_report"][label]["f1-score"]
                    for label in LABELS
                },
            }
            for model_name, result in models.items()
        }
        for dataset, models in baseline.items()
        if dataset in {"new_source_test", "legacy_mooc_test"}
    }
    print(json.dumps(comparison, ensure_ascii=True, indent=2))
    print(f"Results: {result_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare baseline and expanded MOOC models.")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    main(parser.parse_args().device)
