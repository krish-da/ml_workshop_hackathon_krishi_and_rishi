from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import pickle
import os
from model_training import CarPricePredictionModel

app = Flask(__name__)

# Global variable to store the model
car_model = None

def load_or_train_model():
    """Load existing model or train a new one"""
    global car_model
    
    model_path = 'car_price_model.pkl'
    
    if os.path.exists(model_path):
        print("Loading existing model...")
        car_model = CarPricePredictionModel()
        car_model.load_model(model_path)
        print("Model loaded successfully!")
    else:
        print("Training new model...")
        car_model = CarPricePredictionModel()
        try:
            car_model.train_model('Used_Car_Price_Prediction.csv')
            car_model.save_model(model_path)
            print("Model trained and saved successfully!")
        except Exception as e:
            print(f"Error training model: {e}")
            return False
    
    return True

@app.route('/')
def index():
    """Render the main page"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle price prediction requests"""
    try:
        # Get data from request
        data = request.get_json()
        
        # Validate required fields
        required_fields = ['make', 'model', 'yr_mfr', 'kms_run', 'fuel_type', 
                          'transmission', 'body_type', 'total_owners', 'city']
        
        for field in required_fields:
            if field not in data or data[field] == '':
                return jsonify({
                    'success': False,
                    'error': f'Missing required field: {field}'
                })
        
        # Convert numeric fields
        try:
            data['yr_mfr'] = int(data['yr_mfr'])
            data['kms_run'] = int(data['kms_run'])
            data['total_owners'] = int(data['total_owners'])
            data['car_age'] = int(data.get('car_age', 2024 - data['yr_mfr']))
        except ValueError as e:
            return jsonify({
                'success': False,
                'error': f'Invalid numeric value: {e}'
            })
        
        # Make prediction
        if car_model is None:
            return jsonify({
                'success': False,
                'error': 'Model not loaded. Please try again later.'
            })
        
        predicted_price = car_model.predict_price(data)
        
        return jsonify({
            'success': True,
            'predicted_price': float(predicted_price),
            'car_details': {
                'make': data['make'],
                'model': data['model'],
                'year': data['yr_mfr'],
                'kms': data['kms_run'],
                'fuel_type': data['fuel_type'],
                'transmission': data['transmission']
            }
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Prediction error: {str(e)}'
        })

@app.route('/model-info')
def model_info():
    """Get information about the trained model"""
    if car_model is None:
        return jsonify({
            'success': False,
            'error': 'Model not loaded'
        })
    
    try:
        info = {
            'success': True,
            'model_type': type(car_model.model).__name__,
            'features': car_model.feature_names,
            'total_features': len(car_model.feature_names)
        }
        
        # Add feature importance if available
        if hasattr(car_model.model, 'feature_importances_'):
            feature_importance = list(zip(
                car_model.feature_names, 
                car_model.model.feature_importances_
            ))
            feature_importance.sort(key=lambda x: x[1], reverse=True)
            info['feature_importance'] = feature_importance[:10]  # Top 10
        
        return jsonify(info)
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })

@app.route('/health')
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': car_model is not None
    })

if __name__ == '__main__':
    print("Starting Car Price Prediction System...")
    
    # Load or train the model
    if load_or_train_model():
        print("Model ready!")
        print("Starting Flask server...")
        print("Open http://localhost:5000 in your browser")
        app.run(debug=True, host='0.0.0.0', port=5000)
    else:
        print("Failed to load/train model. Please check your data file.")