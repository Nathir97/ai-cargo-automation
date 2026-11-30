from pathlib import Path
import json

import joblib
import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


DATA_FILE = Path("ml/data/cargo_email_dataset_500.csv")
MODEL_DIR = Path("ml/models")
REPORT_DIR = Path("ml/reports")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

df = pd.read_csv(DATA_FILE)

X = df["text"]
y = df["label"]

# First split: 70% training, 30% temporary
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=RANDOM_STATE,
    stratify=y
)

# Second split: 15% validation, 15% test
X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=RANDOM_STATE,
    stratify=y_temp
)

# Save splits for reproducibility and inspection
pd.DataFrame({
    "text": X_train,
    "label": y_train
}).to_csv("ml/data/train.csv", index=False)

pd.DataFrame({
    "text": X_val,
    "label": y_val
}).to_csv("ml/data/validation.csv", index=False)

pd.DataFrame({
    "text": X_test,
    "label": y_test
}).to_csv("ml/data/test.csv", index=False)

print("Dataset split:")
print("Training:", len(X_train))
print("Validation:", len(X_val))
print("Testing:", len(X_test))

# Majority-class baseline
baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train, y_train)

baseline_predictions = baseline.predict(X_val)

baseline_f1 = f1_score(
    y_val,
    baseline_predictions,
    average="macro"
)

# TF-IDF + Logistic Regression
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=2
    )),
    ("classifier", LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=RANDOM_STATE
    ))
])

model.fit(X_train, y_train)

# Validation evaluation
val_predictions = model.predict(X_val)

validation_f1 = f1_score(
    y_val,
    val_predictions,
    average="macro"
)

print("\nValidation comparison:")
print("Majority baseline macro-F1:", round(baseline_f1, 4))
print("Logistic Regression macro-F1:", round(validation_f1, 4))

# Save the fitted model
joblib.dump(model, MODEL_DIR / "cargo_email_classifier.joblib")

# Final test evaluation
test_predictions = model.predict(X_test)

test_accuracy = accuracy_score(y_test, test_predictions)

test_f1 = f1_score(
    y_test,
    test_predictions,
    average="macro"
)

report = classification_report(
    y_test,
    test_predictions,
    output_dict=True,
    zero_division=0
)

print("\nFinal test accuracy:", round(test_accuracy, 4))
print("Final test macro-F1:", round(test_f1, 4))

print("\nClassification report:")
print(classification_report(
    y_test,
    test_predictions,
    zero_division=0
))

labels = sorted(y.unique())

matrix = confusion_matrix(
    y_test,
    test_predictions,
    labels=labels
)

matrix_df = pd.DataFrame(
    matrix,
    index=labels,
    columns=labels
)

matrix_df.to_csv(REPORT_DIR / "confusion_matrix.csv")

with open(REPORT_DIR / "classification_report.json", "w") as f:
    json.dump(report, f, indent=4)

summary = {
    "dataset_examples": len(df),
    "training_examples": len(X_train),
    "validation_examples": len(X_val),
    "test_examples": len(X_test),
    "baseline_validation_macro_f1": baseline_f1,
    "model_validation_macro_f1": validation_f1,
    "test_accuracy": test_accuracy,
    "test_macro_f1": test_f1,
    "random_state": RANDOM_STATE
}

with open(REPORT_DIR / "summary.json", "w") as f:
    json.dump(summary, f, indent=4)

print("\nConfusion matrix:")
print(matrix_df)

print("\nModel saved:", MODEL_DIR / "cargo_email_classifier.joblib")
print("Reports saved:", REPORT_DIR)
