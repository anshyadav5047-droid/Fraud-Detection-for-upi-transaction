import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import warnings
warnings.filterwarnings('ignore')

def load_and_clean_data(filepath='dataset.csv'):
    """Load and clean the dataset"""
    print("Loading dataset...")
    df = pd.read_csv(filepath)
    print(f"Dataset loaded with {len(df)} rows and {len(df.columns)} columns")
    print(f"Columns: {list(df.columns)}")
    return df

def feature_engineering(df):
    """Extract features and create new ones"""
    print("Performing feature engineering...")
    
    # Extract hour from step (step represents hours)
    df['hour'] = df['step'] % 24
    
    # Create balance change features
    df['balance_change_orig'] = df['oldbalanceOrg'] - df['newbalanceOrig']
    df['balance_change_dest'] = df['newbalanceDest'] - df['oldbalanceDest']
    
    # Create balance ratio features (handle division by zero)
    df['balance_ratio_orig'] = np.where(
        df['oldbalanceOrg'] > 0,
        df['newbalanceOrig'] / df['oldbalanceOrg'],
        0
    )
    
    # Amount to balance ratio
    df['amount_to_oldbalance_orig'] = np.where(
        df['oldbalanceOrg'] > 0,
        df['amount'] / df['oldbalanceOrg'],
        0
    )
    
    # Encode transaction type
    le = LabelEncoder()
    df['type_encoded'] = le.fit_transform(df['type'])
    
    print("Features created: hour, balance_change_orig, balance_change_dest, balance_ratio_orig, amount_to_oldbalance_orig, type_encoded")
    return df, le

def prepare_features(df):
    """Prepare features for training"""
    # Select features for model
    feature_columns = [
        'step',
        'type_encoded',
        'amount',
        'oldbalanceOrg',
        'newbalanceOrig',
        'oldbalanceDest',
        'newbalanceDest',
        'hour',
        'balance_change_orig',
        'balance_change_dest',
        'balance_ratio_orig',
        'amount_to_oldbalance_orig'
    ]
    
    X = df[feature_columns]
    y = df['isFraud']
    
    print(f"Features shape: {X.shape}")
    print(f"Target shape: {y.shape}")
    print(f"Fraud cases: {y.sum()} ({y.sum()/len(y)*100:.2f}%)")
    
    return X, y, feature_columns

def train_model(X, y):
    """Train Random Forest Classifier"""
    print("\nTraining Random Forest Classifier...")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Training set: {X_train.shape}")
    print(f"Test set: {X_test.shape}")
    
    # Train Random Forest
    rf_model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
        class_weight='balanced'
    )
    
    rf_model.fit(X_train, y_train)
    
    # Predictions
    y_train_pred = rf_model.predict(X_train)
    y_test_pred = rf_model.predict(X_test)
    
    # Metrics
    train_accuracy = accuracy_score(y_train, y_train_pred)
    test_accuracy = accuracy_score(y_test, y_test_pred)
    
    print(f"\n{'='*50}")
    print(f"Training Accuracy: {train_accuracy*100:.2f}%")
    print(f"Test Accuracy: {test_accuracy*100:.2f}%")
    print(f"{'='*50}")
    
    print("\nClassification Report (Test Set):")
    print(classification_report(y_test, y_test_pred))
    
    print("\nConfusion Matrix (Test Set):")
    print(confusion_matrix(y_test, y_test_pred))
    
    # Feature importance
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': rf_model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\nFeature Importance:")
    print(feature_importance)
    
    return rf_model

def save_model(model, le, feature_columns, filename='upi_fraud_detection_model.pkl'):
    """Save the trained model and preprocessing objects"""
    print(f"\nSaving model to {filename}...")
    
    model_data = {
        'model': model,
        'label_encoder': le,
        'feature_columns': feature_columns
    }
    
    joblib.dump(model_data, filename)
    print(f"Model saved successfully!")

def main():
    """Main training pipeline"""
    print("="*60)
    print("UPI FRAUD DETECTION MODEL TRAINING")
    print("="*60)
    
    # Load data
    df = load_and_clean_data()
    
    # Feature engineering
    df, le = feature_engineering(df)
    
    # Prepare features
    X, y, feature_columns = prepare_features(df)
    
    # Train model
    model = train_model(X, y)
    
    # Save model
    save_model(model, le, feature_columns)
    
    print("\n" + "="*60)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print("="*60)

if __name__ == "__main__":
    main()
