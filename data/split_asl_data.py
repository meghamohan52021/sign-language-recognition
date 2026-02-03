#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Split the ASL data into 
    - 80% training data 
    - 20% test data

Results: 
    Total data: 3603
    Label distribution:
    label
    F    408
    B    402
    H    381
    D    358
    I    355
    E    354
    G    353
    J    352
    A    346
    C    294
    Name: count, dtype: int64

    Training set: 2882 data (80.0%)
    Testing set: 721 data (20.0%)

    Training label distribution:
    label
    F    326
    B    322
    H    305
    D    286
    I    284
    E    283
    J    282
    G    282
    A    277
    C    235
    Name: count, dtype: int64

    Testing label distribution:
    label
    F    82
    B    80
    H    76
    D    72
    G    71
    I    71
    E    71
    J    70
    A    69
    C    59
    Name: count, dtype: int64
    Saved to: sign_features_train.csv
    Saved to: sign_features_test.csv

@author: katrina
"""
import pandas as pd 
from sklearn.model_selection import train_test_split

df_clean = pd.read_csv('sign_features_cleaned.csv') # read the cleaned data 

print(f"Total data: {len(df_clean)}")
print(f"Label distribution:\n{df_clean['label'].value_counts()}\n")

# separate features (x) and labels (y)
x = df_clean.drop('label', axis=1) # feature value columns 
y = df_clean['label'] # ASL sign labels

# 80/20 train-test split 
x_train, x_test, y_train, y_test= train_test_split(
    x, y,
    test_size=0.2, # 20% testing, 80% training
    random_state=42, # random same split everytime 
    stratify=y # same proportion of ASL sign in train/test
)

print(f"Training set: {len(x_train)} data ({len(x_train)/len(df_clean)*100:.1f}%)")
print(f"Testing set: {len(x_test)} data ({len(x_test)/len(df_clean)*100:.1f}%)")

print(f"\nTraining label distribution:\n{y_train.value_counts()}")
print(f"\nTesting label distribution:\n{y_test.value_counts()}")

# saved in seperate csv files 
train_df = pd.concat([x_train, y_train], axis=1)
test_df = pd.concat([x_test, y_test], axis=1)

train_df.to_csv('sign_features_train.csv', index=False) # training 
print("Saved to: sign_features_train.csv") 

test_df.to_csv('sign_features_test.csv', index=False) # testing
print("Saved to: sign_features_test.csv") 