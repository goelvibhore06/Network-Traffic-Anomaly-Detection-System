import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

def load_real_flow_data(csv_path, sample_size=50000):
    """Loads and cleans the CIC-IDS-2017 network flow dataset."""
    print(f"Loading dataset from {csv_path} (taking a sample of {sample_size} rows)...")
    
    # We sample the data to prevent your computer from running out of RAM
    df = pd.read_csv(csv_path).sample(n=sample_size, random_state=42)
    
    # CIC-IDS-2017 has leading spaces in column names. Let's strip them.
    df.columns = df.columns.str.strip()
    
    # Drop missing values and infinite numbers
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    
    # The target column in CIC-IDS-2017 is named 'Label'
    # 'BENIGN' is normal traffic (0), everything else is an attack/tunnel (1)
    if 'Label' in df.columns:
        df['is_vpn'] = df['Label'].apply(lambda x: 0 if x == 'BENIGN' else 1)
        df = df.drop('Label', axis=1)
        
    # Drop non-numeric columns (if any exist) so the math models don't crash
    df = df.select_dtypes(include=[np.number])
    
    return df

def preprocess_data(df):
    """Scales data for DL models and splits into train/test."""
    X = df.drop('is_vpn', axis=1).values
    y = df['is_vpn'].values
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Split into 80% training, 20% testing
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
    
    return X_train, X_test, y_train, y_test, scaler