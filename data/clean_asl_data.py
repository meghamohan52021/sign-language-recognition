#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ASL hand features data cleaning  

Results: 
    Original data: 3661 rows
    Cleaned data: 3603 rows
    Rows removed: 58
    Saved to: sign_features_cleaned.csv

@author: katrina
"""
import pandas as pd

df = pd.read_csv('sign_features.csv') # read the csv file 

original_rows = len(df)
print(f"Original data: {original_rows} rows")

df = df.dropna(how='all') # remove any completely empty rows 
df = df.drop_duplicates() # remove any duplicate rows 

# extract feature column names (except ASL label)
coord_columns = [col for col in df.columns if col != 'label']

df_clean = df.dropna(subset=coord_columns) # remove rows with missing values 

for col in coord_columns: 
    df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')
    
df_clean = df_clean.dropna(subset=['label']) # remove rows with missing labels
df_clean['label'] = df_clean['label'].astype(str).str.strip() # whitespace
df_clean = df_clean.reset_index(drop=True) # reset index


cleaned_rows = len(df_clean)
print(f"Cleaned data: {cleaned_rows} rows")
print(f"Rows removed: {original_rows - cleaned_rows}")

df_clean.to_csv('sign_features_cleaned.csv', index=False) # save cleaned data
print("Saved to: sign_features_cleaned.csv") 




