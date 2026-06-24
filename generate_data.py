import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

# Set random seed for reproducibility
np.random.seed(42)
random.seed(42)

# Configuration
NUM_ROWS = 8000  # Between 5,000 and 10,000
FRAUD_RATIO = 0.01  # 1% fraud rate (realistic for financial data)

# Transaction types
TRANSACTION_TYPES = ['TRANSFER', 'CASH_OUT', 'PAYMENT', 'DEBIT', 'CASH_IN']

def generate_step():
    """Generate step (hours from 1 to 743, representing 31 days)"""
    return np.random.randint(1, 744)

def generate_type(is_fraud):
    """Generate transaction type with fraud patterns"""
    if is_fraud:
        # Fraudulent transactions are more likely to be TRANSFER or CASH_OUT
        return np.random.choice(['TRANSFER', 'CASH_OUT'], p=[0.7, 0.3])
    else:
        # Normal transactions have more variety
        return np.random.choice(TRANSACTION_TYPES, p=[0.2, 0.25, 0.35, 0.1, 0.1])

def generate_amount(is_fraud):
    """Generate transaction amount with fraud patterns"""
    if is_fraud:
        # Fraudulent amounts tend to be larger
        return np.random.uniform(10000, 500000)
    else:
        # Normal amounts vary widely but tend to be smaller
        return np.random.choice([
            np.random.uniform(100, 1000),
            np.random.uniform(1000, 10000),
            np.random.uniform(10000, 50000)
        ], p=[0.5, 0.35, 0.15])

def generate_balances(amount, is_fraud):
    """Generate sender and receiver balances with fraud patterns"""
    if is_fraud:
        # Fraud patterns: sender balance often drops to 0 or very low
        old_balance_sender = np.random.uniform(amount, amount * 2)
        new_balance_sender = np.random.choice([
            0,  # Account emptied
            np.random.uniform(0, 100),  # Very small remainder
            old_balance_sender - amount  # Normal deduction
        ], p=[0.4, 0.3, 0.3])
        
        # Receiver balance might show unusual patterns
        old_balance_receiver = np.random.uniform(0, 100000)
        new_balance_receiver = old_balance_receiver + amount
    else:
        # Normal transactions
        old_balance_sender = np.random.uniform(amount, amount * 5)
        new_balance_sender = old_balance_sender - amount
        
        old_balance_receiver = np.random.uniform(0, 200000)
        new_balance_receiver = old_balance_receiver + amount
    
    return old_balance_sender, new_balance_sender, old_balance_receiver, new_balance_receiver

def is_midnight_fraud(step):
    """Check if transaction occurs at odd hours (midnight to 5 AM)"""
    hour_of_day = step % 24
    return hour_of_day >= 0 and hour_of_day <= 5

def generate_dataset():
    """Generate the complete dataset"""
    print(f"Generating {NUM_ROWS} rows of synthetic UPI transaction data...")
    
    data = []
    
    for i in range(NUM_ROWS):
        # Determine if this transaction is fraudulent
        is_fraud = np.random.random() < FRAUD_RATIO
        
        # Generate step (hour)
        step = generate_step()
        
        # Fraud is more likely at odd hours
        if not is_fraud and is_midnight_fraud(step):
            if np.random.random() < 0.15:  # 15% chance of fraud at odd hours
                is_fraud = True
        
        # Generate transaction type
        trans_type = generate_type(is_fraud)
        
        # Generate amount
        amount = generate_amount(is_fraud)
        
        # Generate balances
        old_balance_sender, new_balance_sender, old_balance_receiver, new_balance_receiver = generate_balances(amount, is_fraud)
        
        # Additional fraud pattern: very large amounts are more likely to be fraud
        if not is_fraud and amount > 200000:
            if np.random.random() < 0.3:  # 30% chance for very large amounts
                is_fraud = True
        
        # Additional fraud pattern: sender balance drops to 0
        if not is_fraud and new_balance_sender < 50:
            if np.random.random() < 0.4:  # 40% chance when balance near 0
                is_fraud = True
        
        data.append({
            'step': step,
            'type': trans_type,
            'amount': round(amount, 2),
            'oldbalanceOrg': round(old_balance_sender, 2),
            'newbalanceOrig': round(new_balance_sender, 2),
            'oldbalanceDest': round(old_balance_receiver, 2),
            'newbalanceDest': round(new_balance_receiver, 2),
            'isFraud': 1 if is_fraud else 0
        })
    
    # Create DataFrame
    df = pd.DataFrame(data)
    
    # Shuffle the data to mix fraud and non-fraud transactions
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    return df

def main():
    """Main function to generate and save the dataset"""
    # Generate dataset
    df = generate_dataset()
    
    # Save to CSV
    output_file = 'dataset.csv'
    df.to_csv(output_file, index=False)
    
    # Print statistics
    print(f"\nDataset saved to '{output_file}'")
    print(f"Total rows: {len(df)}")
    print(f"Fraudulent transactions: {df['isFraud'].sum()} ({df['isFraud'].sum()/len(df)*100:.2f}%)")
    print(f"Legitimate transactions: {len(df) - df['isFraud'].sum()} ({(1 - df['isFraud'].sum()/len(df))*100:.2f}%)")
    print(f"\nTransaction type distribution:")
    print(df['type'].value_counts())
    print(f"\nAmount statistics:")
    print(df['amount'].describe())
    print(f"\nStep (hour) range: {df['step'].min()} to {df['step'].max()}")
    
    # Show sample of fraud transactions
    fraud_samples = df[df['isFraud'] == 1].head(5)
    print(f"\nSample fraudulent transactions:")
    print(fraud_samples[['step', 'type', 'amount', 'oldbalanceOrg', 'newbalanceOrig', 'isFraud']].to_string(index=False))

if __name__ == "__main__":
    main()
