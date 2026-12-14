# 2026-12-11 Udemy optimization experiment

## Scope

This experiment optimizes the existing English Udemy three-class task because that was the model discussed. No official competition score metric was supplied. Validation Macro-F1 is reported only as an internal diagnostic for balanced class behavior; it is not claimed to be the competition metric.

The fixed 2026-11-12 splits were hash-verified and left unchanged. All five trials began from the same saved weights, used the same seed and data, and varied learning rate and class weighting. Each trial ran for up to three epochs with early stopping. The test partitions were not used to choose a configuration.

## Validation comparison

| Candidate | Best epoch | Accuracy | Macro-F1 | Negative F1 | Neutral F1 | Positive F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Existing model | 0 | 87.55% | 0.64415 | 0.5205 | 0.4659 | 0.9460 |
| Balanced weights, LR 2e-6 | 1 | 87.06% | 0.63954 | 0.5135 | 0.4615 | 0.9436 |
| Balanced weights, LR 5e-6 | 1 | 86.81% | 0.64115 | 0.5135 | 0.4681 | 0.9419 |
| Balanced weights, LR 1e-5 | 1 | 86.69% | 0.64115 | 0.5143 | 0.4688 | 0.9404 |
| Square-root balanced weights, LR 2e-6 | 1 | 87.55% | 0.64002 | 0.5135 | 0.4598 | 0.9468 |
| No class weights, LR 2e-6 | 1 | 88.40% | 0.64398 | 0.5135 | 0.4663 | 0.9522 |

The existing model remains selected. The unweighted run had higher accuracy, while the existing model had slightly better class-balanced validation performance and better negative-class F1. With no official metric, changing the model based on accuracy alone would be an unsupported assumption. No fine-tuned candidate is saved or connected to the interface.

## Holdout check

After the validation choice was locked, the selected existing model was checked on the saved holdouts: Udemy accuracy 85.45%, Macro-F1 0.60058, per-class F1 0.4533/0.4130/0.9354; UOM Macro-F1 0.79976; student feedback Macro-F1 0.79952. The selected weights are identical to the baseline, so these values are unchanged. These are previously used holdouts, not a new independent estimate.

The Udemy labels are inferred from star ratings, and the test set contains 26 negative, 88 neutral, and 704 positive reviews. The split keeps similar reviews together but is not course-disjoint. These factors limit what the reported numbers establish about the classroom task.

## Data quality follow-up

The file `training_data_local_only/udemy_20261112/manual_label_review_queue.csv` contains 150 randomly sampled examples from the Udemy training partition only, 50 per rating-derived class. Fill `reviewed_sentiment` after reading each review, without using the rating as the sentiment label. Do not fill labels by model prediction. Validation and test examples were not included. Once manually reviewed, compare the text-based labels with the rating-derived labels before using any corrections for training; keep a new untouched holdout for evaluation.

## Files and reproduction

- Search script: `outputs/tune_udemy_feedback.py`
- Full experiment report: `outputs/udemy_20261211_optimization_results.json`
- Review queue generator: `outputs/create_udemy_label_review_queue.py`
- Current model: `outputs/udemy_20261112_english_distilbert/` (unchanged)

From the package root on the configured RTX machine:

```powershell
py -X utf8 outputs\tune_udemy_feedback.py --run udemy_20261211_reproduction --run-date 2026-12-11
py -X utf8 outputs\create_udemy_label_review_queue.py
```

The tuning script refuses to overwrite its report. Different hardware or library builds can produce small numerical differences.
