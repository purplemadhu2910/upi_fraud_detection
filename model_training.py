import pandas as pd
import numpy as np
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_auc_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

def generate_synthetic_data(n_samples=10000):
    """Generate synthetic fraud detection dataset"""
    np.random.seed(42)
    n_normal = int(n_samples * 0.9)
    normal_amount = np.random.exponential(scale=100, size=n_normal)
    normal_time = np.random.uniform(0, 86400, n_normal)
    normal_distance = np.random.normal(10, 5, n_normal)
    normal_freq = np.random.poisson(3, n_normal)
    
    n_fraud = n_samples - n_normal
    fraud_amount = np.random.exponential(scale=500, size=n_fraud)
    fraud_time = np.random.choice([0, 3600, 82800], n_fraud)
    fraud_distance = np.random.normal(100, 50, n_fraud)
    fraud_freq = np.random.poisson(10, n_fraud)
    
    df = pd.DataFrame({
        'amount': np.concatenate([normal_amount, fraud_amount]),
        'time': np.concatenate([normal_time, fraud_time]),
        'distance_from_home': np.concatenate([normal_distance, fraud_distance]),
        'transaction_frequency': np.concatenate([normal_freq, fraud_freq]),
        'is_fraud': np.concatenate([np.zeros(n_normal), np.ones(n_fraud)])
    })
    return df.sample(frac=1).reset_index(drop=True)

def train_model():
    """Train both Random Forest and Logistic Regression models"""
    print("Generating synthetic dataset...")
    df = generate_synthetic_data()
    
    # Preprocess
    X = df.drop('is_fraud', axis=1)
    y = df['is_fraud']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    # Train Random Forest
    print("\nTraining Random Forest model...")
    rf_model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, class_weight='balanced')
    rf_model.fit(X_train, y_train)
    
    # Train Logistic Regression
    print("Training Logistic Regression model...")
    lr_model = LogisticRegression(random_state=42, max_iter=1000, class_weight='balanced')
    lr_model.fit(X_train, y_train)
    
    # Evaluate both models
    print("\n" + "="*50)
    print("MODEL COMPARISON")
    print("="*50)
    
    models = {'Random Forest': rf_model, 'Logistic Regression': lr_model}
    metrics = {}
    
    for name, model in models.items():
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        metrics[name] = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1': f1_score(y_test, y_pred),
            'roc_auc': roc_auc_score(y_test, y_pred_proba)
        }
        
        print(f"\n{name}:")
        print(f"  Accuracy:  {metrics[name]['accuracy']:.4f}")
        print(f"  Precision: {metrics[name]['precision']:.4f}")
        print(f"  Recall:    {metrics[name]['recall']:.4f}")
        print(f"  F1-Score:  {metrics[name]['f1']:.4f}")
        print(f"  ROC-AUC:   {metrics[name]['roc_auc']:.4f}")
    
    # Save models
    with open('fraud_model_rf.pkl', 'wb') as f:
        pickle.dump(rf_model, f)
    with open('fraud_model_lr.pkl', 'wb') as f:
        pickle.dump(lr_model, f)
    with open('scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    with open('model_metrics.pkl', 'wb') as f:
        pickle.dump(metrics, f)
    
    print("\n✅ Both models saved successfully!")

if __name__ == "__main__":
    train_model()
