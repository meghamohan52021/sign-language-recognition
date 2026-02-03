#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Confusion matrix visualiser for the knn results 

@author: katrina
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

def load_and_plot_confusion_matrix(model_name, results_dir='knn results', normalised=True):
    """Load and plot a single confusion matrix"""
    try:
        if normalised: 
            # load the CSV file
            csv_file = os.path.join(results_dir, f'confusion_matrix_normalised_{model_name}.csv')
        else:
           csv_file = os.path.join(results_dir, f'confusion_matrix_{model_name}.csv')
           
        df = pd.read_csv(csv_file, index_col=0)
        
        # get data
        classes = df.columns.tolist()
        cm_array = df.values
        
        # create plot
        fig, ax = plt.subplots(figsize=(10, 8))
        
        if normalised:
            # heatmap
            im = ax.imshow(cm_array, interpolation='nearest', cmap='Reds', vmin=0, vmax=1)
        else:
            im = ax.imshow(cm_array, interpolation='nearest', cmap='Reds')
        
        plt.colorbar(im, ax=ax)
        
        # labels
        ax.set_xticks(np.arange(len(classes)))
        ax.set_yticks(np.arange(len(classes)))
        ax.set_xticklabels(classes)
        ax.set_yticklabels(classes)
        ax.set_xlabel('Predicted Label', fontsize=12)
        ax.set_ylabel('True Label', fontsize=12)
        
        title_suffix = ' (Normalised)' if normalised else ''
        ax.set_title(f'kNN Confusion Matrix: {model_name.capitalize()}{title_suffix}', fontsize=14, pad=20)
        
        plt.setp(ax.get_xticklabels(), rotation=0, ha="right", rotation_mode="anchor")
        
        # add numbers
        thresh = cm_array.max() / 2.
        for i in range(len(classes)):
            for j in range(len(classes)):
                if normalised:   
                    if cm_array[i, j] == 0:
                        text = '0'
                    else:
                        text = f'{cm_array[i, j]:.2f}'
                else:
                    text = f'{int(cm_array[i, j])}'
                    
                ax.text(j, i, text,
                        ha="center", va="center", 
                        color="white" if cm_array[i, j] > thresh else "black",
                        fontsize=10)
        
        plt.tight_layout()
        
        save_path = os.path.join(results_dir, f'confusion_{model_name}.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
        
        plt.show()
        
    except FileNotFoundError:
        print(f"File not found for {model_name}")
    except Exception as e:
        print(f"Error plotting {model_name}: {e}")

def main_simple():
    """Simple main function"""
    results_dir = 'knn results'
    
    print("Creating confusion matrix visualizations...")
    
    load_and_plot_confusion_matrix('baseline', results_dir) # plot baseline
    
    load_and_plot_confusion_matrix('optimised', results_dir) # plot optimised
    
    print("\nDone")

if __name__ == "__main__":
    main_simple()