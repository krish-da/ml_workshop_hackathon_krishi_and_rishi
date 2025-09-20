import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

def clean_and_preprocess_data(file_path):
    """
    Clean and preprocess the car price dataset
    """
    # Load the dataset
    df = pd.read_csv(file_path)
    
    print(f"Original dataset shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    
    # Basic data info
    print("\nDataset Info:")
    print(f"Missing values:\n{df.isnull().sum()}")
    
    # Clean the data
    # 1. Remove rows with missing target variable (sale_price)
    df = df.dropna(subset=['sale_price'])
    
    # 2. Handle missing values in key features
    # Fill missing values for categorical columns
    categorical_cols = ['fuel_type', 'body_type', 'transmission', 'make', 'model', 'city']
    for col in categorical_cols:
        if col in df.columns:
            df[col] = df[col].fillna('Unknown')
    
    # Fill missing values for numerical columns
    numerical_cols = ['yr_mfr', 'kms_run', 'total_owners']
    for col in numerical_cols:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())
    
    # 3. Remove outliers in sale_price (keep prices between 1st and 99th percentile)
    price_lower = df['sale_price'].quantile(0.01)
    price_upper = df['sale_price'].quantile(0.99)
    df = df[(df['sale_price'] >= price_lower) & (df['sale_price'] <= price_upper)]
    
    # 4. Create new features
    current_year = 2021  # Based on the data
    df['car_age'] = current_year - df['yr_mfr']
    df['price_per_km'] = df['sale_price'] / (df['kms_run'] + 1)  # Add 1 to avoid division by zero
    
    # 5. Select relevant features for modeling
    feature_columns = [
        'yr_mfr', 'kms_run', 'car_age', 'total_owners',
        'fuel_type', 'body_type', 'transmission', 'make', 'model', 'city'
    ]
    
    # Keep only available columns
    available_features = [col for col in feature_columns if col in df.columns]
    df_clean = df[available_features + ['sale_price']].copy()
    
    # 6. Encode categorical variables
    label_encoders = {}
    categorical_features = ['fuel_type', 'body_type', 'transmission', 'make', 'model', 'city']
    
    for col in categorical_features:
        if col in df_clean.columns:
            le = LabelEncoder()
            df_clean[col] = le.fit_transform(df_clean[col].astype(str))
            label_encoders[col] = le
    
    print(f"\nCleaned dataset shape: {df_clean.shape}")
    print(f"Final features: {df_clean.columns.tolist()}")
    
    return df_clean, label_encoders

if __name__ == "__main__":
    # Test the preprocessing
    df_clean, encoders = clean_and_preprocess_data('Used_Car_Price_Prediction.csv')
    print("\nData preprocessing completed successfully!")
    print(f"Price range: ${df_clean['sale_price'].min():,.0f} - ${df_clean['sale_price'].max():,.0f}")
    print(f"Average price: ${df_clean['sale_price'].mean():,.0f}")