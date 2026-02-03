import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    ConfusionMatrixDisplay
)

#Paths

script_dir = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(script_dir, "data")

train_df = pd.read_csv(os.path.join(data_path, "sign_features_train.csv"))
test_df  = pd.read_csv(os.path.join(data_path, "sign_features_test.csv"))

X_train = train_df.drop(columns=["label"])
y_train = train_df["label"]

X_test = test_df.drop(columns=["label"])
y_test = test_df["label"]


#Output
out_dir = os.path.join(script_dir, "outputs", "random_forest")
os.makedirs(out_dir, exist_ok=True)


#BASELINE MODEL
print("\nRANDOM FOREST: BASELINE")

rf_baseline = RandomForestClassifier(
    random_state=42,
    n_estimators=100,     #sklearn default
    n_jobs=-1
)

rf_baseline.fit(X_train, y_train)
y_pred_base = rf_baseline.predict(X_test)

base_acc = accuracy_score(y_test, y_pred_base)
base_bal_acc = balanced_accuracy_score(y_test, y_pred_base)

print(f"Baseline Test Accuracy: {base_acc*100:.2f}%")
print(f"Baseline Test Balanced Accuracy: {base_bal_acc*100:.2f}%")

#Save baseline report
with open(os.path.join(out_dir, "baseline_classification_report.txt"), "w", encoding="utf-8") as f:
    f.write(classification_report(y_test, y_pred_base))

#Save baseline confusion matrix plot
plt.figure(figsize=(8, 6))
ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred_base,
    normalize="true",
    cmap=plt.cm.Blues
)
plt.title("Random Forest Baseline Confusion Matrix (Normalised)")
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "baseline_confusion_matrix.png"), dpi=200)
plt.show()


#HYPERPARAMETER TUNING (5-FOLD)

print("\nRANDOM FOREST: HYPERPARAMETER TUNING")

param_grid = {
    "n_estimators": [100, 200, 400],
    "max_depth": [None, 10, 20, 40],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4]
}

grid_search = GridSearchCV(
    estimator=RandomForestClassifier(random_state=42, n_jobs=-1),
    param_grid=param_grid,
    cv=5,
    scoring="accuracy",   # keep consistent with many labs; switch to "balanced_accuracy" if needed
    n_jobs=-1,
    verbose=1,
    return_train_score=True
)

grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_

print("Best Hyperparameters:", grid_search.best_params_)
print(f"Best Cross-Validation Score: {grid_search.best_score_*100:.2f}%")

#Save full CV results table
cv_results = pd.DataFrame(grid_search.cv_results_)
cv_results.sort_values("rank_test_score").to_csv(
    os.path.join(out_dir, "gridsearch_cv_results.csv"),
    index=False
)

#Save best params
pd.Series(grid_search.best_params_).to_csv(os.path.join(out_dir, "best_params.csv"))


#FINAL TEST EVALUATION

print("\nRANDOM FOREST: FINAL TEST EVALUATION")

y_pred_best = best_model.predict(X_test)

best_acc = accuracy_score(y_test, y_pred_best)
best_bal_acc = balanced_accuracy_score(y_test, y_pred_best)

print(f"Optimised Test Accuracy: {best_acc*100:.2f}%")
print(f"Optimised Test Balanced Accuracy: {best_bal_acc*100:.2f}%")

if best_acc > base_acc:
    print("Tuning improved the model vs baseline.")
else:
    print("Note: Tuning did not improve accuracy (or baseline was already strong).")

#Report
report_txt = classification_report(y_test, y_pred_best)
print("\nClassification Report:\n", report_txt)

with open(os.path.join(out_dir, "best_classification_report.txt"), "w", encoding="utf-8") as f:
    f.write(report_txt)

#confusion matrix plot
plt.figure(figsize=(8, 6))
ConfusionMatrixDisplay.from_estimator(
    best_model,
    X_test,
    y_test,
    normalize="true",
    cmap=plt.cm.Greens
)
plt.title("Random Forest Best Model Confusion Matrix (Normalised)")
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "best_confusion_matrix.png"), dpi=200)
plt.show()

summary = pd.DataFrame([{
    "baseline_accuracy": base_acc,
    "baseline_balanced_accuracy": base_bal_acc,
    "best_cv_score": grid_search.best_score_,
    "best_test_accuracy": best_acc,
    "best_test_balanced_accuracy": best_bal_acc
}])

summary.to_csv(os.path.join(out_dir, "summary_metrics.csv"), index=False)

print(f"\nAll Random Forest outputs saved in: {out_dir}")
