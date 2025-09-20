import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import pickle
import joblib
from data_preprocessing import clean_and_preprocess_data
import warnings
warnings.filterwarnings('ignore')

class CarPricePredictionModel:
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_names = []
        
    def train_model(self, file_path):
        """
        Train the car price prediction model
        """
        print("Starting model training...")
        
        # Load and preprocess data
        df_clean, self.label_encoders = clean_and_preprocess_data(file_path)
        
        # Prepare features and target
        X = df_clean.drop('sale_price', axis=1)
        y = df_clean['sale_price']
        
        self.feature_names = X.columns.tolist()
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Scale the features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Try different models and select the best one
        models = {
            'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
            'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
            'Linear Regression': LinearRegression()
        }
        
        best_model = None
        best_score = float('-inf')
        best_model_name = ""
        
        print("\nEvaluating different models:")
        for name, model in models.items():
            if name == 'Linear Regression':
                model.fit(X_train_scaled, y_train)
                y_pred = model.predict(X_test_scaled)
            else:
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
            
            # Calculate metrics
            mae = mean_absolute_error(y_test, y_pred)
            mse = mean_squared_error(y_test, y_pred)
            rmse = np.sqrt(mse)
            r2 = r2_score(y_test, y_pred)
            
            print(f"\n{name}:")
            print(f"  MAE: ${mae:,.0f}")
            print(f"  RMSE: ${rmse:,.0f}")
            print(f"  R² Score: {r2:.4f}")
            
            if r2 > best_score:
                best_score = r2
                best_model = model
                best_model_name = name
        
        self.model = best_model
        print(f"\nBest model selected: {best_model_name} (R² Score: {best_score:.4f})")
        
        # Feature importance (for tree-based models)
        if hasattr(self.model, 'feature_importances_'):
            feature_importance = pd.DataFrame({
                'feature': self.feature_names,
                'importance': self.model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            print("\nTop 10 Most Important Features:")
            print(feature_importance.head(10))
        
        return self.model, best_score
    
    def predict_price(self, car_features):
        """
        Predict car price for given features
        """
        if self.model is None:
            raise ValueError("Model not trained yet!")
        
        # Convert to DataFrame if it's a dictionary
        if isinstance(car_features, dict):
            car_features = pd.DataFrame([car_features])
        
        # Apply label encoding to categorical features
        for col, encoder in self.label_encoders.items():
            if col in car_features.columns:
                try:
                    car_features[col] = encoder.transform(car_features[col].astype(str))
                except ValueError:
                    # Handle unseen categories
                    car_features[col] = 0
        
        # Ensure all required features are present
        for feature in self.feature_names:
            if feature not in car_features.columns:
                car_features[feature] = 0
        
        # Reorder columns to match training data
        car_features = car_features[self.feature_names]
        
        # Scale features if using Linear Regression
        if isinstance(self.model, LinearRegression):
            car_features_scaled = self.scaler.transform(car_features)
            prediction = self.model.predict(car_features_scaled)
        else:
            prediction = self.model.predict(car_features)
        
        return prediction[0] if len(prediction) == 1 else prediction
    
    def save_model(self, filename='car_price_model.pkl'):
        """
        Save the trained model and preprocessors
        """
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'label_encoders': self.label_encoders,
            'feature_names': self.feature_names
        }
        
        with open(filename, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"Model saved as {filename}")
    
    def load_model(self, filename='car_price_model.pkl'):
        """
        Load a pre-trained model
        """
        with open(filename, 'rb') as f:
            model_data = pickle.load(f)
        
        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.label_encoders = model_data['label_encoders']
        self.feature_names = model_data['feature_names']
        
        print(f"Model loaded from {filename}")

def main():
    # Initialize and train the model
    car_model = CarPricePredictionModel()
    
    # Train the model
    model, score = car_model.train_model('Used_Car_Price_Prediction.csv')
    
    # Save the model
    car_model.save_model('car_price_model.pkl')
    
    # Test prediction with sample data
    sample_car = {
        'yr_mfr': 2018,
        'kms_run': 25000,
        'car_age': 3,
        'total_owners': 1,
        'fuel_type': 'petrol',
        'body_type': 'hatchback',
        'transmission': 'manual',
        'make': 'maruti',
        'model': 'swift',
        'city': 'noida'
    }
    
    try:
        predicted_price = car_model.predict_price(sample_car)
        print(f"\nSample Prediction:")
        print(f"Car: {sample_car['make']} {sample_car['model']} ({sample_car['yr_mfr']})")
        print(f"Predicted Price: ${predicted_price:,.0f}")
    except Exception as e:
        print(f"Prediction error: {e}")

if __name__ == "__main__":
    main()