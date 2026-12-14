"""Run controlled Udemy fine-tuning trials using only the fixed validation split."""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.utils.class_weight import compute_class_weight

import train_student_feedback as helper
from train_uom_feedback import write_json

ROOT = Path(__file__).resolve().parents[1]
DESKTOP = Path(__file__).resolve().parents[1]
DATA = DESKTOP / "training_data_local_only" / "udemy_20261112"
BASE = DESKTOP / "outputs" / "udemy_20261112_english_distilbert"
RUN = "udemy_20261211_optimization"
SEED = 20261211
LABELS = helper.ENGLISH_LABELS
CONFIGS = [
    {"name": "balanced_lr2e6", "learning_rate": 2e-6, "weight_mode": "balanced"},
    {"name": "balanced_lr5e6", "learning_rate": 5e-6, "weight_mode": "balanced"},
    {"name": "balanced_lr1e5", "learning_rate": 1e-5, "weight_mode": "balanced"},
    {"name": "sqrt_balanced_lr2e6", "learning_rate": 2e-6, "weight_mode": "sqrt_balanced"},
    {"name": "unweighted_lr2e6", "learning_rate": 2e-6, "weight_mode": "none"},
]
EPOCHS = 3
PATIENCE = 2


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)


def make_class_weights(frame, mode, device):
    if mode == "none":
        return None
    weights = compute_class_weight(
        class_weight="balanced", classes=np.array(LABELS), y=frame.sentiment
    )
    if mode == "sqrt_balanced":
        weights = np.sqrt(weights)
        weights /= weights.mean()
    return torch.tensor(weights, dtype=torch.float32, device=device)


def main(run, run_date):
    out_dir = DESKTOP / "outputs"
    report_path = out_dir / f"{run}_results.json"
    candidate_model_dir = out_dir / f"{run}_english_distilbert"
    if report_path.exists() or candidate_model_dir.exists():
        raise FileExistsError(f"Experiment output already exists: {run}")
    prep = json.loads(
        (DATA / "preparation_report.json").read_text(encoding="utf-8")
    )
    for name, expected in prep["split_sha256"].items():
        if sha256(DATA / f"{name}.csv") != expected:
            raise ValueError(f"Fixed split hash mismatch: {name}")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA with bfloat16 support is required.")
    if not (BASE / "model.safetensors").is_file():
        raise FileNotFoundError(BASE / "model.safetensors")

    torch.set_num_threads(8)
    device, dtype = torch.device("cuda"), torch.bfloat16
    helper.MAX_LENGTH, helper.BATCH_SIZE = 256, 16
    tokenizer = helper.AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    train_frame = pd.read_csv(DATA / "actual_training_data.csv")
    validation_frame = pd.read_csv(DATA / "validation.csv")

    set_seed()
    validation_loader = helper.make_loader(validation_frame, tokenizer)
    baseline_model = helper.AutoModelForSequenceClassification.from_pretrained(
        BASE, local_files_only=True
    ).to(device)
    if baseline_model.config.id2label != {0: "负面", 1: "中性", 2: "正面"}:
        raise ValueError("Unexpected model label order")
    baseline_validation = helper.evaluate(
        baseline_model, validation_loader, device, dtype, True
    )
    best = {
        "name": "baseline",
        "best_epoch": 0,
        "validation": baseline_validation,
        "state": helper.clone_state(baseline_model),
    }
    del baseline_model, validation_loader
    torch.cuda.empty_cache()
    trials = []

    for config in CONFIGS:
        print(f"Starting {config['name']}: {config}", flush=True)
        set_seed()
        model = helper.AutoModelForSequenceClassification.from_pretrained(
            BASE, local_files_only=True
        ).to(device)
        train_loader = helper.make_loader(train_frame, tokenizer, shuffle=True)
        validation_loader = helper.make_loader(validation_frame, tokenizer)
        weights = make_class_weights(train_frame, config["weight_mode"], device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=config["learning_rate"], weight_decay=0.01
        )
        trial_best = None
        stale = 0
        history = []
        for epoch in range(1, EPOCHS + 1):
            started = time.monotonic()
            model.train()
            losses = []
            for step, (ids, mask, targets) in enumerate(train_loader, start=1):
                ids, mask, targets = [
                    tensor.to(device, non_blocking=True)
                    for tensor in (ids, mask, targets)
                ]
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=dtype):
                    logits = model(input_ids=ids, attention_mask=mask).logits
                    loss = torch.nn.functional.cross_entropy(
                        logits, targets, weight=weights
                    )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                losses.append(loss.item())
                if step % 100 == 0:
                    print(
                        f"{config['name']} epoch {epoch}: {step}/{len(train_loader)} "
                        f"loss={np.mean(losses):.4f}",
                        flush=True,
                    )
            validation = helper.evaluate(
                model, validation_loader, device, dtype, True
            )
            row = {
                "epoch": epoch,
                "mean_train_loss": float(np.mean(losses)),
                "elapsed_seconds": round(time.monotonic() - started, 2),
                "validation": validation,
            }
            history.append(row)
            print(
                json.dumps(
                    {
                        "trial": config["name"],
                        "epoch": epoch,
                        "mean_train_loss": row["mean_train_loss"],
                        "validation_accuracy": validation["accuracy"],
                        "validation_macro_f1": validation["macro_f1"],
                        "elapsed_seconds": row["elapsed_seconds"],
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
            if trial_best is None or validation["macro_f1"] > trial_best["validation"]["macro_f1"]:
                trial_best = {
                    "name": config["name"],
                    "best_epoch": epoch,
                    "validation": validation,
                    "state": helper.clone_state(model),
                }
                stale = 0
            else:
                stale += 1
                if stale >= PATIENCE:
                    print(f"Early stopping {config['name']}.", flush=True)
                    break

        trials.append(
            {
                **config,
                "best_epoch": trial_best["best_epoch"],
                "best_validation": trial_best["validation"],
                "epoch_history": history,
            }
        )
        if trial_best["validation"]["macro_f1"] > best["validation"]["macro_f1"]:
            best = trial_best
        del model, optimizer, train_loader, validation_loader, weights
        torch.cuda.empty_cache()

    # Lock the validation choice before accessing any held-out test examples.
    selected_model = helper.AutoModelForSequenceClassification.from_pretrained(
        BASE, local_files_only=True
    ).to(device)
    selected_model.load_state_dict(best["state"])
    test_frames = {
        "udemy": pd.read_csv(DATA / "test.csv"),
        "uom": pd.read_csv(
            DESKTOP / "training_data_local_only" / "uom_feedback_20261103" / "test.csv"
        ),
        "student_feedback": pd.read_csv(
            DESKTOP / "training_data_local_only" / "splits" / "student_feedback_test.csv"
        ),
    }
    test_loaders = {
        name: helper.make_loader(frame, tokenizer)
        for name, frame in test_frames.items()
    }
    selected_tests = {
        name: helper.evaluate(selected_model, loader, device, dtype, True)
        for name, loader in test_loaders.items()
    }
    baseline_model = helper.AutoModelForSequenceClassification.from_pretrained(
        BASE, local_files_only=True
    ).to(device)
    baseline_tests = {
        name: helper.evaluate(baseline_model, loader, device, dtype, True)
        for name, loader in test_loaders.items()
    }

    improved = best["name"] != "baseline"
    model_dir = candidate_model_dir if improved else BASE
    if improved:
        selected_model.save_pretrained(model_dir)
        tokenizer.save_pretrained(model_dir)
    report = {
        "run_date": run_date,
        "dataset_run": "udemy_20261112",
        "base_model": str(BASE),
        "base_model_sha256": sha256(BASE / "model.safetensors"),
        "split_sha256": prep["split_sha256"],
        "device": torch.cuda.get_device_name(0),
        "precision": "bfloat16",
        "training_rows": len(train_frame),
        "selection_note": "Validation Macro-F1 is an internal diagnostic for balanced class behavior, not an official competition metric. Test partitions were excluded from trial selection.",
        "baseline_validation": baseline_validation,
        "trials": trials,
        "selected_trial": best["name"],
        "selected_epoch": best["best_epoch"],
        "selected_validation": best["validation"],
        "selected_model_improved_on_validation": improved,
        "model_dir": str(model_dir),
        "tests_after_selection": {
            name: {"baseline": baseline_tests[name], "selected": selected_tests[name]}
            for name in test_frames
        },
        "limitations": prep["limitations"] + [
            "Udemy labels are derived from star ratings, which can disagree with review text.",
            "The existing holdout partitions are reused and are not a fresh independent estimate.",
            "The Udemy split is not course-disjoint, so performance on unseen courses is uncertain.",
        ],
    }
    write_json(report_path, report)
    write_json(ROOT / "outputs" / report_path.name, report)
    print(
        json.dumps(
            {
                "selected_trial": best["name"],
                "selected_epoch": best["best_epoch"],
                "baseline_validation_macro_f1": baseline_validation["macro_f1"],
                "selected_validation_macro_f1": best["validation"]["macro_f1"],
                "improved": improved,
                "selected_model": str(model_dir),
                "udemy_test_macro_f1": selected_tests["udemy"]["macro_f1"],
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default=RUN, help="Unique run name; existing reports are preserved")
    parser.add_argument("--run-date", default="2026-12-11", help="Experiment date in YYYY-MM-DD form")
    arguments = parser.parse_args()
    if not arguments.run.startswith("udemy_") or not all(
        character.isalnum() or character in "_-" for character in arguments.run
    ):
        parser.error("--run must use letters, digits, underscores, or hyphens and start with udemy_")
    from datetime import date
    try:
        date.fromisoformat(arguments.run_date)
    except ValueError:
        parser.error("--run-date must use YYYY-MM-DD form")
    main(arguments.run, arguments.run_date)
