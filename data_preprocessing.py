import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

def generate_synthetic_data(n_samples=10000):
    """Generate synthetic fraud detection dataset"""
    np.random.seed(42)
    
    # Normal transactions (90%)
    n_normal = int(n_samples * 0.9)
    normal_amount = np.random.exponential(scale=100, size=n_normal)
    normal_time = np.random.uniform(0, 86400, n_normal)
    normal_distance = np.random.normal(10, 5, n_normal)
    normal_freq = np.random.poisson(3, n_normal)
    
    # Fraudulent transactions (10%)
    n_fraud = n_samples - n_normal
    fraud_amount = np.random.exponential(scale=500, size=n_fraud)
    fraud_time = np.random.choice([0, 3600, 82800], n_fraud)  # Unusual hours
    fraud_distance = np.random.normal(100, 50, n_fraud)  # Far from usual location
    fraud_freq = np.random.poisson(10, n_fraud)  # High frequency
    
    # Combine data
    df = pd.DataFrame({
        'amount': np.concatenate([normal_amount, fraud_amount]),
        'time': np.concatenate([normal_time, fraud_time]),
        'distance_from_home': np.concatenate([normal_distance, fraud_distance]),
        'transaction_frequency': np.concatenate([normal_freq, fraud_freq]),
        'is_fraud': np.concatenate([np.zeros(n_normal), np.ones(n_fraud)])
    })
    
    return df.sample(frac=1).reset_index(drop=True)

def generate_random_transaction():
    """Generate a single random transaction for simulator"""
    is_fraud = np.random.random() < 0.15
    if is_fraud:
        return {
            'amount': np.random.exponential(scale=500),
            'time': np.random.choice([0, 3600, 82800]),
            'distance_from_home': np.random.normal(100, 50),
            'transaction_frequency': np.random.poisson(10)
        }
    else:
        return {
            'amount': np.random.exponential(scale=100),
            'time': np.random.uniform(0, 86400),
            'distance_from_home': np.random.normal(10, 5),
            'transaction_frequency': np.random.poisson(3)
        }

def preprocess_data(df):
    """Preprocess and split data"""
    X = df.drop('is_fraud', axis=1)
    y = df['is_fraud']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, X.columns

if __name__ == "__main__":
    # Generate and save dataset
    df = generate_synthetic_data()
    df.to_csv('fraud_data.csv', index=False)
    print(f"Dataset created: {len(df)} transactions")
    print(f"Fraud cases: {df['is_fraud'].sum()} ({df['is_fraud'].mean()*100:.1f}%)")
