#!/usr/bin/env python3
"""
Car Price Prediction System - Main Runner
This script handles the complete workflow:
1. Data cleaning and preprocessing
2. Model training with multiple algorithms
3. Model evaluation and selection
4. Model saving in .pkl format
5. Web application launch
"""

import os
import sys
import subprocess
import pandas as pd
from data_preprocessing import clean_and_preprocess_data
from model_training import CarPricePredictionModel

def install_requirements():
    """Install required packages"""
    print("Installing required packages...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("All packages installed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"Error installing packages: {e}")
        return False

def run_data_analysis():
    """Run initial data analysis"""
    print("\n" + "="*50)
    print("STEP 1: DATA ANALYSIS & CLEANING")
    print("="*50)
    
    try:
        # Check if dataset exists
        if not os.path.exists('Used_Car_Price_Prediction.csv'):
            print("Dataset file 'Used_Car_Price_Prediction.csv' not found!")
            return False
        
        # Load and analyze data
        df = pd.read_csv('Used_Car_Price_Prediction.csv')
        print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
        
        # Basic statistics
        print(f"\nDataset Overview:")
        print(f"   - Total records: {len(df):,}")
        print(f"   - Price range: Rs.{df['sale_price'].min():,.0f} - Rs.{df['sale_price'].max():,.0f}")
        print(f"   - Average price: Rs.{df['sale_price'].mean():,.0f}")
        print(f"   - Missing values: {df.isnull().sum().sum()}")
        
        # Clean the data
        df_clean, encoders = clean_and_preprocess_data('Used_Car_Price_Prediction.csv')
        print(f"Data cleaned successfully! Final shape: {df_clean.shape}")
        
        return True
        
    except Exception as e:
        print(f"Error in data analysis: {e}")
        return False

def run_machine_learning():
    """Train and evaluate machine learning models"""
    print("\n" + "="*50)
    print("STEP 2: MACHINE LEARNING MODEL TRAINING")
    print("="*50)
    
    try:
        # Initialize model
        car_model = CarPricePredictionModel()
        
        # Train model
        print("Training multiple ML algorithms...")
        model, score = car_model.train_model('Used_Car_Price_Prediction.csv')
        
        # Save model
        model_filename = 'car_price_model.pkl'
        car_model.save_model(model_filename)
        
        print(f"\nModel training completed!")
        print(f"   - Best model R2 score: {score:.4f}")
        print(f"   - Model saved as: {model_filename}")
        print(f"   - File size: {os.path.getsize(model_filename)/1024:.1f} KB")
        
        # Test prediction
        sample_car = {
            'yr_mfr': 2018,
            'kms_run': 25000,
            'car_age': 6,
            'total_owners': 1,
            'fuel_type': 'petrol',
            'body_type': 'hatchback',
            'transmission': 'manual',
            'make': 'maruti',
            'model': 'swift',
            'city': 'noida'
        }
        
        predicted_price = car_model.predict_price(sample_car)
        print(f"\nSample Prediction Test:")
        print(f"   - Car: {sample_car['make'].title()} {sample_car['model'].title()} ({sample_car['yr_mfr']})")
        print(f"   - Predicted Price: Rs.{predicted_price:,.0f}")
        
        return True
        
    except Exception as e:
        print(f"Error in machine learning: {e}")
        return False

def launch_web_app():
    """Launch the web application"""
    print("\n" + "="*50)
    print("STEP 3: LAUNCHING WEB APPLICATION")
    print("="*50)
    
    try:
        print("Starting Flask web server...")
        print("The web application will open at: http://localhost:5000")
        print("Press Ctrl+C to stop the server")
        print("\n" + "-"*50)
        
        # Import and run Flask app
        from app import app, load_or_train_model
        
        # Load the model
        if load_or_train_model():
            app.run(debug=False, host='0.0.0.0', port=5000)
        else:
            print("❌ Failed to load model for web application")
            return False
            
    except KeyboardInterrupt:
        print("\nWeb application stopped by user")
        return True
    except Exception as e:
        print(f"Error launching web app: {e}")
        return False

def main():
    """Main execution function"""
    print("CAR PRICE PREDICTION SYSTEM")
    print("=" * 50)
    print("Complete AI-powered car price prediction with web interface")
    print("Features: Data Analysis -> ML Training -> Web App")
    
    # Step 1: Install requirements
    if not install_requirements():
        return
    
    # Step 2: Data Analysis
    if not run_data_analysis():
        print("Data analysis failed. Please check your dataset.")
        return
    
    # Step 3: Machine Learning
    if not run_machine_learning():
        print("Machine learning training failed.")
        return
    
    # Step 4: Launch Web App
    print("\nAll steps completed successfully!")
    print("Summary:")
    print("   - Data cleaned and preprocessed")
    print("   - ML model trained and saved (.pkl)")
    print("   - Web application ready")
    
    launch_choice = input("\nLaunch web application now? (y/n): ").lower().strip()
    if launch_choice in ['y', 'yes']:
        launch_web_app()
    else:
        print("You can launch the web app later by running: python app.py")
        print(f"Model saved as: car_price_model.pkl")

if __name__ == "__main__":
    main()