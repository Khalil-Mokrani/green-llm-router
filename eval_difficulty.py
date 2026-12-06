# Owner: Person 1
# Scores the prompt classifier honestly: cross-validation on prompts_train.csv, then prompts_test.csv.
#   python eval_difficulty.py
import json
import warnings
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score

import difficulty

warnings.filterwarnings("ignore")
LABELS = ["easy", "medium", "hard"]


def main():
    train = pd.read_csv(difficulty.TRAIN_CSV)
    test = pd.read_csv("prompts_test.csv")

    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=0)
    cv_acc = cross_val_score(difficulty.build_pipeline(), train["prompt"], train["label"], cv=cv).mean()

    model = difficulty.build_pipeline().fit(train["prompt"], train["label"])
    pred = model.predict(test["prompt"])
    test_acc = float((pred == test["label"]).mean())
    rules_pred = test["prompt"].apply(difficulty.classify_v1)
    rules_acc = float((rules_pred == test["label"]).mean())
    cm = confusion_matrix(test["label"], pred, labels=LABELS).tolist()

    out = {
        "train_prompts": int(len(train)),
        "test_prompts": int(len(test)),
        "cv_accuracy_train": round(float(cv_acc), 3),
        "test_accuracy_ml": round(test_acc, 3),
        "test_accuracy_old_rules": round(rules_acc, 3),
        "test_confusion_matrix_rows_true_cols_pred_easy_medium_hard": cm,
        "note": "Small data. Labels are our own judgement, not from a benchmark. The old rules score 1.0 on the 27 test prompts, which suggests they were written with those prompts in mind.",
    }
    with open("difficulty_metrics.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
