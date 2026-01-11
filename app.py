from flask import Flask, request, render_template
import joblib
import numpy as np
from tensorflow.keras.models import load_model

app = Flask(__name__)

# ================================
# Load Models and Scaler
# ================================
catboost_model = joblib.load('catboost_model.pkl')  # CatBoost model
nn_model = load_model('nn_model.h5')               # Neural Network model
meta_model = joblib.load('meta_model.pkl')         # Meta-model (Linear Regression)
scaler = joblib.load('scaler.pkl')                 # StandardScaler for preprocessing

@app.route('/')
def home():
    return render_template('home.html')  # Home page

@app.route('/Prediction')
def prediction_page():
    return render_template('index1.html')  # Input page

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get input features from the form
        input_features = [float(x) for x in request.form.values()]
        
        # Convert features to numpy array and reshape
        features = np.array(input_features).reshape(1, -1)
        
        # Preprocess the input using the scaler
        scaled_features = scaler.transform(features)
        
        # Get predictions from CatBoost and Neural Network
        catboost_pred = catboost_model.predict(features)
        nn_pred = nn_model.predict(scaled_features).flatten()  # Flatten to 1D array
        
        # Combine predictions for the meta-model
        combined_preds = np.column_stack((catboost_pred, nn_pred))
        
        # Meta-model makes the final prediction
        final_prediction = meta_model.predict(combined_preds)[0]
        
        return render_template(
            'result2.html',
            prediction_text=f'Predicted Concrete Strength: {final_prediction:.2f} MPa'
        )
    except Exception as e:
        return render_template(
            'result2.html',
            prediction_text=f'Error in prediction: {str(e)}'
        )

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8080, debug=True)
