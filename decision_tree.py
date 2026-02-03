# -*- coding: utf-8 -*-
"""
Created on Tue Dec  9 14:47:36 2025

@author: chant
"""

from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
import pandas as pd
from sklearn.model_selection import GridSearchCV
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.metrics import classification_report

import os
script_dir = os.path.dirname(os.path.abspath(__file__))

# build the path to the data folder relative to the script
# looks for a folder named "data" inside the same folder as the script
data_path = os.path.join(script_dir, "data")


# this creates: .../AICW2/data/sign_features_train.csv
train_df = pd.read_csv(os.path.join(data_path, "sign_features_train.csv"))
test_df = pd.read_csv(os.path.join(data_path, "sign_features_test.csv"))

X_train = train_df.drop(columns=['label']) 
y_train = train_df['label']

X_test = test_df.drop(columns=['label'])
y_test = test_df['label']

dt_model = DecisionTreeClassifier(criterion='gini', max_depth=None, random_state=42)

# train the model (The "Fit" step)
dt_model.fit(X_train, y_train)

#  make predictions
y_pred = dt_model.predict(X_test)

#  check initial Accuracy
baseline_accuracy = accuracy_score(y_test, y_pred)
print(f"Decision Tree Baseline Accuracy: {baseline_accuracy * 100:.2f}%")

#HYPER PARAMETER TUNING


print("\n--- Tuning Hyperparameters (5-Fold CV) ---\n")

param_grid = {
    'max_depth': [None, 10, 20],
    'min_samples_split': [2, 10],
    'criterion': ['gini', 'entropy']
}



grid_search = GridSearchCV(estimator=DecisionTreeClassifier(random_state=42),
                           param_grid=param_grid,
                           cv=5,
                           scoring='accuracy')

grid_search.fit(X_train, y_train)

#RESULTS + COMPARE

best_model = grid_search.best_estimator_

print("Best Hyperparameters:", grid_search.best_params_)
print(f"Best Cross-Validation Score: {grid_search.best_score_ * 100:.2f}%")

#test the best model on the unseen test set
y_pred_optimized = best_model.predict(X_test)
optimized_accuracy = accuracy_score(y_test, y_pred_optimized)

print("-" * 30)
print(f"Optimized Test Accuracy: {optimized_accuracy * 100:.2f}%")
#comparison
if optimized_accuracy>baseline_accuracy:
    print("Tuning has improved the model.")
else:
    print("Note: Tuning did not improve accuracy (or the default was already optimal).")

print("-" * 30)

#REPORT
print("\nDetailed Classification Report (Sensitivity/Recall):")
print(classification_report(y_test, y_pred_optimized))

#VISUALISATION
#create plot for best model
#normalising true for easier interpretation

disp = ConfusionMatrixDisplay.from_estimator(best_model, X_test, y_test, display_labels=best_model.classes_, cmap=plt.cm.Blues, normalize='true')

plt.title("Confusion Matrix (Normalised)")
plt.show()


