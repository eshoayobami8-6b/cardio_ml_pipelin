import pandas as pd
import numpy as np
import os
from sklearn.datasets import fetch_openml

DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'cardio_train.csv')

def fetch_data():
    if not os.path.exists(DATA_PATH):
        print("Downloading dataset from OpenML (ID 45547)...")
        # Fetch data
        cardio = fetch_openml(data_id=45547, as_frame=True, parser='auto')
        df = cardio.frame
        df.to_csv(DATA_PATH, index=False)
        print("Download complete.")
    else:
        print("Dataset already exists.")

def load_data(clean=False):
    if not os.path.exists(DATA_PATH):
        fetch_data()
    df = pd.read_csv(DATA_PATH)
    
    # Ensure column names match expected lower case
    df.columns = df.columns.astype(str).str.lower()
    
    # Rename 'class' to 'cardio' if the openml dataset uses 'class' for target
    if 'class' in df.columns and 'cardio' not in df.columns:
        df = df.rename(columns={'class': 'cardio'})
    
    if clean:
        df = clean_and_preprocess(df)
    return df

def clean_and_preprocess(df):
    """
    Cleans the dataset by removing erroneous values based on standard physical and medical thresholds.
    """
    # Basic cleaning
    if 'id' in df.columns:
        df = df.drop(columns=['id'])
    
    # Age is typically in days in this dataset, convert to years if mean > 1000
    if 'age' in df.columns and df['age'].mean() > 1000:
        df['age'] = (df['age'] / 365.25).round().astype(int)
        
    # Remove obvious outliers if columns exist
    if 'height' in df.columns and 'weight' in df.columns:
        df = df[(df['height'] >= 100) & (df['height'] <= 230)]
        df = df[(df['weight'] >= 30) & (df['weight'] <= 200)]
    
    if 'ap_hi' in df.columns and 'ap_lo' in df.columns:
        df = df[(df['ap_hi'] >= 60) & (df['ap_hi'] <= 250)]
        df = df[(df['ap_lo'] >= 40) & (df['ap_lo'] <= 150)]
        df = df[df['ap_hi'] > df['ap_lo']]
        
    # Drop rows with any NaN values
    df = df.dropna()
    
    return df

if __name__ == "__main__":
    fetch_data()
    df = load_data(clean=False)
    print(f"Original shape: {df.shape}")
    
    df_clean = load_data(clean=True)
    print(f"Cleaned shape: {df_clean.shape}")
    
    clean_path = os.path.join(os.path.dirname(DATA_PATH), 'cardio_train_clean.csv')
    df_clean.to_csv(clean_path, index=False)
    print(f"Cleaned data saved to {clean_path}")
