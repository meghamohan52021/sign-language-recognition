#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Knn without using scikit learn, optimised 
with 5-fold cross validation
- k hyperparameter (number of neighbors)
- distance metric hyperparameter (euclidean vs cosine disatance)

@author: katrina
"""
import csv 
import math 
import random 
import os 

def load_csv(filename):
    """load csv file - features as floats, labels as strings"""
    data = [] 
    with open(filename, 'r') as f:
        reader = csv.reader(f)
        next(reader) # skip header row (column names)
        
        for row in reader: 
            features = [float(x) for x in row[:-1]] # convert all but last column to float numbers (features)
            label = str(row[-1]).strip() # convert last column to string (label) and remove whitespace
            data.append((features, label)) # store as tuple (features, label) in data list 
            
    print(f"Loaded {len(data)} samples from {filename}")
    return data 



def euclidean_distance(point1, point2):
    """calculate euclidean distance between two points"""
    distance = 0.0 # distance accumulator to 0.0
    for i in range(len(point1)): # loop through each dimension 
        distance += (point1[i] - point2[i]) ** 2 # squared difference for current dimension
    return math.sqrt(distance) # return square root for final distance 


def cosine_distance(point1, point2):
    """calculate cosine ditance between two points"""
    dot_product = sum(p1 * p2 for p1, p2 in zip(point1, point2))
    magnitude1 = math.sqrt(sum(p1 ** 2 for p1 in point1))
    magnitude2 = math.sqrt(sum(p2 ** 2 for p2 in point2))
    
    if magnitude1 == 0 or magnitude2 == 0:
        return 1.0
    
    cosine_sim = dot_product / (magnitude1 * magnitude2)
    return 1 - cosine_sim


# dictionary to map distance metric names to functions 
DISTANCE_METRICS = {
    'euclidean': euclidean_distance,
    'cosine': cosine_distance
} 



def get_neighbors(train_data, test_point, k, distance_metric='euclidean'):
    """find nearest k neighbors for a given test point"""
    distances = [] # store distances to all training points 
    distance_func = DISTANCE_METRICS[distance_metric] # get the distance function
    
    for train_features, train_label in train_data: # calculate distance to each training point
        dist = distance_func(train_features, test_point) # calculate distance with euclidean metric 
        distances.append((train_features, train_label, dist)) # store features, label and distance as tuple 
        
    distances.sort(key=lambda x: x[2]) # sort by distance at index 2 (last)
    
    neighbors = [(distances[i][0], distances[i][1]) for i in range(k)] # extract k closest neighbors (features and labels)
    return neighbors   
    
    
    
def predict_classification(neighbors):
    """make prediction"""
    labels = [label for _, label in neighbors] # extract labels from neighbors 
    
    label_counts = {} # dictionary counts label occurences
    for label in labels: 
        label_counts[label] = label_counts.get(label, 0) + 1 # increment count for the label (0 if not seen)
        
    # find label with highest count (majority vote)
    # max() with key functions returns (label, count) tuple, then get the label at index 0
    prediction = max(label_counts.items(), key=lambda x: x[1])[0] 
    return prediction # return predicted label



def knn_classify(train_data, test_point, k, distance_metric='euclidean'):
    """classify a single test point using knn"""
    neighbors = get_neighbors(train_data, test_point, k, distance_metric) # k nearest neighbor
    prediction = predict_classification(neighbors) # make prediction based on neighbor
    return prediction # return final prediction



def create_folds(data, n_folds):
    """split data into n-folds for cross-validation"""
    data_copy = list(data) # create copy and dont modify the original data
    random.shuffle(data_copy) # shuffle the data randomly (unbiased)
    
    fold_size = len(data_copy) // n_folds # calculate fold size through division
    folds = [] # store folds in list 
    
    for i in range(n_folds):
        start_idx = i * fold_size # calculate start index 
        if i == n_folds - 1: 
            end_idx = len(data_copy) # if it is the last fold, take all remaining data
        else:
            end_idx = start_idx + fold_size # calculate regular end index 
            
        folds.append(data_copy[start_idx:end_idx]) # slice data for this fold and add to folds list 
        
    return folds # return list of folds 



def cross_validation_split(folds, fold_idx):
    """create train/validation split for a given fold"""
    validation_fold = folds[fold_idx] # use specified fold as validation
    train_folds = []
    
    for i in range(len(folds)):
        if i != fold_idx: # if not the validation fold
            train_folds.extend(folds[i]) # add all data from this fold to training set 
    
    return train_folds, validation_fold # return train and validation sets 



def evaluate_fold(train_fold, validation_fold, k, distance_metric='euclidean'):
    """evaluate knn on a single fold"""
    correct = 0 # counter for correct predictions
    total = len(validation_fold) # number of validation samples
    
    for test_features, actual_label in validation_fold: # evaluate each sample in validation fold 
        predicted_label = knn_classify(train_fold, test_features, k, distance_metric) # classify current test sample
        
        if predicted_label == actual_label:
            correct += 1 # increment correct counter 
     
    accuracy = (correct / float(total)) * 100 # calculate accuracy percentage 
    return accuracy # return accuracy for this fold 



def cross_validate_knn(data, k, distance_metric='euclidean', n_folds=5):
    """k-fold cross-validation for a given k value"""
    folds = create_folds(data, n_folds) # split data into folds 
    fold_accuracies = [] # list to store accuracy of each fold
    
    print(f"Running {n_folds}-fold cross-validation for k={k}")
    
    for fold_idx in range(n_folds):
        train_fold, validation_fold = cross_validation_split(folds, fold_idx) # split data into train and validation for this fold 
        accuracy = evaluate_fold(train_fold, validation_fold, k, distance_metric) # evaluate model on this fold 
        fold_accuracies.append(accuracy) # store accuracy for this fold 
        
        print(f"Fold {fold_idx + 1}/{n_folds}: {accuracy:.2f}%")
        
    # calculate average accuracy across all folds 
    avg_accuracy = sum(fold_accuracies) / float(len(fold_accuracies))
    
    # return average accuracy and list of individual fold accuracies 
    return avg_accuracy, fold_accuracies



# def test_final_model(train_data, test_data, best_k, distance_metric='euclidean'):
#     """test the final model with best k on the test set"""
#     print(f"\n{'='*60}")
#     print(f"Final evaluation on test set (k={best_k}, metric={distance_metric})")
#     print(f"{'='*60}")

#     correct = 0 # counter for correct predictions
#     predictions = [] # store all predicted labels 
#     actuals = [] # store all actual labels 
    
#     for idx, (test_features, actual_label) in enumerate(test_data):
#         predicted_label = knn_classify(train_data, test_features, best_k, distance_metric) # classify current test sample
        
#         predictions.append(predicted_label) # store prediction label 
#         actuals.append(actual_label) # store actual label 
        
#         # check if prediction is correct -> increment correct counter by 1 
#         if predicted_label == actual_label:
#             correct += 1
        
#         # print progress every 100 samples
#         if (idx + 1) % 100 == 0: 
#             print(f"Processed {idx + 1}/{len(test_data)} test samples")
    
#     accuracy = (correct / float(len(test_data))) * 100 # calculate overall test accuracy 
    
#     print(f"\nFinal test accuracy: {accuracy:.2f}%")
#     print(f"Correct: {correct}/{len(test_data)}")
    
#     classes = sorted(list(set(actuals))) # get sorted, unique classes from actual labels 
#     print("\n---Per-class accuracy---")
#     for cls in classes:
#         # get indices where actual label equals current class
#         indices = [i for i in range(len(actuals)) if actuals[i] == cls]
#         if len(indices) > 0: # if class exists in test set
#             # count correct predictions for this class
#             correct_class = sum(1 for i in indices if predictions[i] == cls)
#             # calculate class accuracy 
#             class_acc = (correct_class / float(len(indices))) * 100
#             print(f"Class {cls}: {class_acc:.2f}%({correct_class}/{len(indices)})")
    
#     return accuracy # return overall accuracy



# def test_baseline_model(train_data, test_data):
#     """testing default model with default parameters (no optimisation yet)"""
#     baseline_k = 3 # common k default 
#     baseline_metric = 'euclidean' # euclidean common default 
    
#     print(f"\n{'='*60}")
#     print("Baseline, testing with default parameters (no optimisation)")
#     print(f"Using k={baseline_k} and metric={baseline_metric}")
#     print(f"{'='*60}")
    
#     correct = 0 # count of correct predictions
#     predictions = [] # store predicted labels 
#     actuals = [] # store actual labels 
    
#     for idx, (test_features, actual_label) in enumerate(test_data):
#         # knn_classify with fixed parameters 
#         predicted_label = knn_classify(train_data, test_features, baseline_k, baseline_metric)
        
#         predictions.append(predicted_label) # save what model predicted 
#         actuals.append(actual_label) # save the true label
        
#         if predicted_label == actual_label:
#             correct += 1 # increment correct counter
        
#         if (idx + 1) % 100 == 0:
#             print(f"Processed {idx + 1}/{len(test_data)} test samples")
            
#     accuracy = (correct / float(len(test_data))) * 100 # calculate overall accuracy
    
#     print(f"Baseline test accuracy: {accuracy:.2f}%")
#     print(f"Correct: {correct}/{len(test_data)}")
    
#     return accuracy # return accuracy to compare with optimised version 



def save_predictions_to_csv(train_data, test_data, k, distance_metric, model_name='baseline', results_dir='results'):
    os.makedirs(results_dir, exist_ok=True)
    
    # lists to store true labels, predicted labels, prediction details 
    y_true = []
    y_pred = []
    all_predictions = []
    
    # current model being evaluated
    print(f"\nPredictions for {model_name} model (k={k}, metric={distance_metric})")
    
    for idx, (test_features, actual_label) in enumerate(test_data):
        predicted_label = knn_classify(train_data, test_features, k, distance_metric)
        y_true.append(actual_label)
        y_pred.append(predicted_label)
        
        # csv export 
        all_predictions.append({
            'sample_id': idx + 1, # id for test sample
            'actual_label': actual_label, # truth label
            'predicted_label': predicted_label, # predicted lavel
            'is_correct': 1 if actual_label == predicted_label else 0 # 1 if correct 0 if wrong 
        })
        
        if (idx + 1) % 100 == 0:
            print(f"  Processed {idx + 1}/{len(test_data)} samples")
    
    classes = sorted(list(set(y_true + y_pred))) # sorted list of unique class labels from both true and predicted labels 
    
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    accuracy = (correct / len(y_true)) * 100
    
    csv_filename = os.path.join(results_dir, f'predictions_{model_name}.csv')
    with open(csv_filename, 'w', newline='') as csvfile:
        fieldnames = ['sample_id', 'actual_label', 'predicted_label', 'is_correct']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        
        writer.writeheader()
        for pred in all_predictions:
            writer.writerow(pred)
    
    summary_filename = os.path.join(results_dir, f'summary_{model_name}.csv')
    with open(summary_filename, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['Model Name', model_name])
        writer.writerow(['k Value', k])
        writer.writerow(['Distance Metric', distance_metric])
        writer.writerow(['Total Samples', len(y_true)])
        writer.writerow(['Correct Predictions', correct])
        writer.writerow(['Accuracy (%)', f'{accuracy:.2f}'])
        writer.writerow(['Classes', ', '.join(classes)])
    
    print(f"Predictions saved to: {csv_filename}")
    print(f"Summary saved to: {summary_filename}")
    print(f"Accuracy: {accuracy:.2f}% ({correct}/{len(y_true)})")
    
    return y_true, y_pred, classes, accuracy


def save_confusion_matrix_data(y_true, y_pred, classes, model_name='baseline', results_dir='results'):
    os.makedirs(results_dir, exist_ok=True)
    
    confusion_matrix = [[0 for _ in range(len(classes))] for _ in range(len(classes))]
    class_to_idx = {cls: i for i, cls in enumerate(classes)}
    
    for actual, predicted in zip(y_true, y_pred):
        actual_idx = class_to_idx[actual]
        predicted_idx = class_to_idx[predicted]
        confusion_matrix[actual_idx][predicted_idx] += 1
    
    cm_filename = os.path.join(results_dir, f'confusion_matrix_{model_name}.csv')
    
    with open(cm_filename, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        
        header = ['True \\ Predicted'] + classes
        writer.writerow(header)
        
        for i, cls in enumerate(classes):
            row = [cls] + confusion_matrix[i]
            writer.writerow(row)
    
    cm_norm_filename = os.path.join(results_dir, f'confusion_matrix_normalised_{model_name}.csv')
    
    with open(cm_norm_filename, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        
        header = ['True \\ Predicted'] + classes
        writer.writerow(header)
        
        for i, cls in enumerate(classes):
            row_total = sum(confusion_matrix[i])
            if row_total > 0:
                normalised_row = [cls] + [count/row_total for count in confusion_matrix[i]]
            else:
                normalised_row = [cls] + [0] * len(classes)
            writer.writerow(normalised_row)
    
    print(f"Confusion matrix data saved to: {cm_filename}")
    print(f"Normalised confusion matrix saved to: {cm_norm_filename}")


def classification_report(y_true, y_pred, classes, model_name):
    print("\n" + "="*60)
    print(f"Detailed classification report - {model_name.upper()} model")
    print("\n" + "="*60)
    
    class_metrics = []
    supports = []
    
    for cls in classes:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p == cls)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != cls and p == cls)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p != cls)
        
        # calculating precision, recall and f1 
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        support = sum(1 for t in y_true if t == cls)
        
        class_metrics.append({
            'class': cls, 
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'support': support
        })
        supports.append(support)
        
    accuracy = sum(1 for t, p in zip(y_true, y_pred) if t == p) / len(y_true) if len(y_true) > 0 else 0
    
    print(f"{'':<12} {'precision':<11} {'recall':<11} {'f1-score':<11} {'support':<10}")
    print()
    
    max_class_len = max(len(str(cls)) for cls in classes)
    
    for metrics in class_metrics:
        cls = metrics['class']
        precision = metrics['precision']
        recall = metrics['recall']
        f1 = metrics['f1']
        support = metrics['support']
        
        print(f"{cls:>{max_class_len+1}}     {precision:.2f}     {recall:.2f}     {f1:.2f}     {support:>6}")
        
    macro_precision = sum(m['precision'] for m in class_metrics) / len(class_metrics)
    macro_recall = sum(m['recall'] for m in class_metrics) / len(class_metrics)
    macro_f1 = sum(m['f1'] for m in class_metrics) / len(class_metrics)
    
    total_samples = sum(supports)
    weighted_precision = sum(m['precision'] * m['support'] for m in class_metrics) / total_samples
    weighted_recall = sum(m['recall'] * m['support'] for m in class_metrics) / total_samples
    weighted_f1 = sum(m['f1'] * m['support'] for m in class_metrics) / total_samples
    
    print(f"{'accuracy':<12}  {'':<11}  {'':<11} {accuracy:.2f} {total_samples:>6}")
    print(f"{'macro avg':<12}  {macro_precision:.2f}     {macro_recall:.2f}     {macro_f1:.2f}     {total_samples:>6}")
    print(f"{'weighted avg':<12}  {weighted_precision:.2f}     {weighted_recall:.2f}     {weighted_f1:.2f}     {total_samples:>6}")
    
    return class_metrics, accuracy, macro_precision, macro_recall, macro_f1


def save_classification_report(y_true, y_pred, classes, model_name='baseline', results_dir='results'):
    os.makedirs(results_dir, exist_ok=True)
    
    class_metrics, accuracy, macro_precision, macro_recall, macro_f1 = classification_report(y_true, y_pred, classes, model_name)
    
    report_filename = os.path.join(results_dir, f'detailed_report_{model_name}.csv')
    with open(report_filename, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['Class', 'Precision', 'Recall', 'F1-score', 'Support'])
        
        for metrics in class_metrics:
            writer.writerow([
                metrics['class'],
                f"{metrics['precision']:.3f}",
                f"{metrics['recall']:.3f}",
                f"{metrics['f1']:.3f}",
                metrics['support']
            ])
        writer.writerow([])
        writer.writerow(['Accuracy', f'{accuracy:.3f}', '', '', ''])
        writer.writerow(['Macro Avg', f'{macro_precision:.3f}', f'{macro_recall:.3f}', f'{macro_f1:.3f}', ''])
        
    print(f"Classification report saved to: {report_filename}")
    
    return {
        'accuracy': accuracy, 
        'macro_precision': macro_precision,
        'macro_recall': macro_recall,
        'macro_f1': macro_f1
    }
    
    

def main():
    """main results"""
    random.seed(42) 
    
    results_dir = 'knn results'
    os.makedirs(results_dir, exist_ok=True)
    
    # load training data
    print("Loading training data...")
    train_data = load_csv('data/sign_features_train.csv')
    print("\nTraining data loaded")
    print(f"Total training samples: {len(train_data)}")
    print(f"Number of features: {len(train_data[0][0])}")
    
    # load test data
    print("\nLoading test data...")
    test_data = load_csv('data/sign_features_test.csv')
    print("\nTest data loaded")
    
    # Save baseline results
    print("\n" + "="*60)
    print("SAVING BASELINE MODEL RESULTS")
    print("="*60)
    baseline_k = 3
    baseline_metric = 'euclidean'
    
    baseline_true, baseline_pred, baseline_classes, baseline_accuracy = save_predictions_to_csv(
        train_data, test_data, baseline_k, baseline_metric, 
        model_name='baseline', results_dir=results_dir
    )
    
    save_confusion_matrix_data(
        baseline_true, baseline_pred, baseline_classes,
        model_name='baseline', results_dir=results_dir
    )
    
    print(f"\n{'='*60}")
    print("Baseline model performace metrics")
    print(f"{'='*60}")
    baseline_metrics = save_classification_report(
        baseline_true, baseline_pred, 
        baseline_classes, model_name='baseline', results_dir=results_dir
    )
    
    k_values = [1, 3, 5, 7, 9, 11, 15]
    distance_metrics = ['euclidean', 'cosine']
    
    print(f"\n{'='*60}")
    print("Optimising k and distance metric using 5-fold cross-validation")
    print(f"{'='*60}")

    cv_results = {}
    
    for metric in distance_metrics:  
        for k in k_values:
            print(f"\nTesting k={k}, metric={metric}: ")
            avg_accuracy, fold_accuracies = cross_validate_knn(train_data, k, metric, n_folds=5)
            cv_results[(k, metric)] = avg_accuracy
            print(f"Average CV accuracy: {avg_accuracy:.2f}%")
    
    best_params = max(cv_results, key=cv_results.get)
    best_k, best_metric = best_params
    best_cv_accuracy = cv_results[best_params]
    
    print(f"\n{'='*60}")
    print("Cross validation results summary")
    print(f"{'='*60}")
    
    cv_results_file = os.path.join(results_dir, 'cross_validation_results.csv')
    with open(cv_results_file, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['k', 'metric', 'cv_accuracy'])
        for (k, metric), accuracy in cv_results.items():
            writer.writerow([k, metric, f'{accuracy:.2f}'])
    
    for metric in distance_metrics: 
        print(f"\n{metric.upper()} Distance:")
        for k in k_values:
            marker = " <-- Best" if (k, metric) == best_params else ""
            print(f"k={k:2d}: {cv_results[(k, metric)]:.2f}%{marker}")

    print(f"\n{'='*60}")
    print(f"Optimal k value: {best_k}")
    print(f"Optimal distance metric: {best_metric}")
    print(f"Cross-validation accuracy: {best_cv_accuracy:.2f}%")
    print(f"{'='*60}")
    
    print("\n" + "="*60)
    print("Saving optimised model results")
    print("="*60)
    
    optimised_true, optimised_pred, optimised_classes, final_accuracy = save_predictions_to_csv(
        train_data, test_data, best_k, best_metric, 
        model_name='optimised', results_dir=results_dir
    )
    
    save_confusion_matrix_data(
        optimised_true, optimised_pred, optimised_classes,
        model_name='optimised', results_dir=results_dir
    )
    
    print(f"\n{'='*60}")
    print("Optimised model performance metrics")
    print(f"{'='*60}")
    optimised_metrics = save_classification_report(
        optimised_true, optimised_pred, optimised_classes,
        model_name='optimised', results_dir=results_dir
    )
    
    comparison_file = os.path.join(results_dir, 'model_comparison.csv')
    with open(comparison_file, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['Model', 'k', 'Distance Metric', 'Accuracy (%)', 'Macro Precision', 'Macro Recall', 'Macro F1','Improvement'])
        
        writer.writerow(['Baseline', baseline_k, baseline_metric, 
                         f"{baseline_metrics['accuracy']:.3f}",
                         f"{baseline_metrics['macro_precision']:.3f}",
                         f"{baseline_metrics['macro_recall']:.3f}",
                         f"{baseline_metrics['macro_f1']:.3f}",
                         '0.000'])
       
        writer.writerow(['Optimised', best_k, best_metric, 
                         f"{optimised_metrics['accuracy']:.3f}",
                         f"{optimised_metrics['macro_precision']:.3f}",
                         f"{optimised_metrics['macro_recall']:.3f}",
                         f"{optimised_metrics['macro_f1']:.3f}",
                         f"{optimised_metrics['accuracy'] - baseline_metrics['accuracy']:.3f}"])
    
    print(f"\n{'='*60}")
    print("Final model comparison")
    print(f"{'='*60}")
    
    print(f"{'Metric':<20} {'Baseline':<12} {'Optimised':<12} {'Improvement':<12}")
    print(f"{'-'*60}")
    print(f"{'Accuracy':<20} {baseline_metrics['accuracy']:.3f} {optimised_metrics['accuracy']:.3f} +{optimised_metrics['accuracy'] - baseline_metrics['accuracy']:.3f}")
    print(f"{'Macro Precision':<20} {baseline_metrics['macro_precision']:.3f} {optimised_metrics['macro_precision']:.3f} +{optimised_metrics['macro_precision'] - baseline_metrics['macro_precision']:.3f}")
    print(f"{'Macro Recall':<20} {baseline_metrics['macro_recall']:.3f} {optimised_metrics['macro_recall']:.3f} +{optimised_metrics['macro_recall'] - baseline_metrics['macro_recall']:.3f}")
    print(f"{'Macro F1-score':<20} {baseline_metrics['macro_f1']:.3f} {optimised_metrics['macro_f1']:.3f} +{optimised_metrics['macro_f1'] - baseline_metrics['macro_f1']:.3f}")
    print(f"{'='*60}")
    
    print(f"\nAll results saved to directory: {results_dir}/")
    print("Files created:")
    print("- predictions_baseline.csv")
    print("- predictions_optimised.csv")
    print("- confusion_matrix_baseline.csv")
    print("- confusion_matrix_optimised.csv")
    print("- detailed_report_baseline.csv")
    print("- detailed_report_optimised.csv")
    print("- cross_validation_results.csv")
    print("- model_comparison.csv")
    
if __name__ == "__main__":
    main()
    
    