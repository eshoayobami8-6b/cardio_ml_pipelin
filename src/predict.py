import os
import pickle
import pandas as pd
import argparse
import sys
import warnings

warnings.filterwarnings('ignore')

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'xgb_champion.pkl')
SCALER_PATH = os.path.join(BASE_DIR, 'models', 'scaler.pkl')

def load_artifacts():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
        print("Error: Model or Scaler not found. Please run src/train.py first.")
        sys.exit(1)
        
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
    with open(SCALER_PATH, 'rb') as f:
        scaler = pickle.load(f)
        
    return model, scaler

def predict(input_csv):
    """
    input_csv should match the raw clean schema without the 'cardio' target column.
    """
    model, scaler = load_artifacts()
    
    try:
        df = pd.read_csv(input_csv)
    except Exception as e:
        print(f"Failed to read {input_csv}: {e}")
        sys.exit(1)
        
    expected_cols = ['age', 'gender', 'height', 'weight', 'ap_hi', 'ap_lo', 
                     'cholesterol', 'gluc', 'smoke', 'alco', 'active']
                     
    if 'id' in df.columns:
        df = df.drop(columns=['id'])
        
    missing = [c for c in expected_cols if c not in df.columns]
    if missing:
        print(f"Error: Missing columns in input data: {missing}")
        sys.exit(1)
        
    # Format and scale
    X = df[expected_cols]
    X_scaled = scaler.transform(X)
    
    # Predict
    preds_prob = model.predict_proba(X_scaled)[:, 1]
    preds_class = (preds_prob > 0.5).astype(int)
    
    df['cardio_prob'] = preds_prob
    df['cardio_pred'] = preds_class
    
    # Generate Output
    output_path = input_csv.replace('.csv', '_predictions.csv')
    df.to_csv(output_path, index=False)
    
    print(f"Prediction successful for {len(df)} records.")
    print(f"Results saved to: {output_path}")

    # Print a summary
    print(f"Summary -> Positive Predictions: {preds_class.sum()} ({preds_class.mean():.1%})")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Inference script for Cardiovascular Prediction Model")
    parser.add_argument('--input', type=str, required=True, help="Path to input CSV file for predictions (cleaned format)")
    args = parser.parse_args()
    
    predict(args.input)
