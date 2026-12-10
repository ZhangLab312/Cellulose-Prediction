from flask import Flask, request, jsonify, render_template
from rdkit import Chem
from rdkit.Chem import AllChem
import numpy as np
import joblib
import os
from flask_cors import CORS
import warnings
from sklearn.exceptions import InconsistentVersionWarning


warnings.filterwarnings("ignore", category=InconsistentVersionWarning)

app = Flask(__name__, static_folder='static', template_folder='templates')
CORS(app)

# Model paths
ALPHA_MODEL_PATH = r'system\models\random_forest_model.joblib'  # alpha
BETA_MODEL_PATH = r'system\models\random_forest_model_beta.joblib'  # beta
PI_STAR_MODEL_PATH = r'system\models\random_forest_model_pai.joblib'  # pi_star

# Global variables to store models
alpha_model = None
beta_model = None
pi_star_model = None


def load_models():
    """Load all models"""
    global alpha_model, beta_model, pi_star_model

    try:
        alpha_model = joblib.load(ALPHA_MODEL_PATH)
        print(f"Alpha model loaded: {ALPHA_MODEL_PATH}")

        try:
            beta_model = joblib.load(BETA_MODEL_PATH)
            print(f"Beta model loaded: {BETA_MODEL_PATH}")
        except Exception as e:
            beta_model = alpha_model
            print(f"Beta model loading failed: {e}, temporarily using alpha model instead")

        try:
            pi_star_model = joblib.load(PI_STAR_MODEL_PATH)
            print(f"Pi_star model loaded: {PI_STAR_MODEL_PATH}")
        except Exception as e:
            pi_star_model = alpha_model
            print(f"Pi_star model loading failed: {e}, temporarily using alpha model instead")

        return True
    except Exception as e:
        print(f"Failed to load models: {e}")
        return False


def get_molecular_features(smiles, radius=2, n_bits=1024):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return np.zeros(n_bits)
    features = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
    return np.array(features)


@app.route('/')
def home():
    """Home page route"""
    return render_template('home.html')


@app.route('/predict')
def predict_page():
    """Prediction page route"""
    return render_template('predict.html')


@app.route('/cases')
def cases_page():
    """Case analysis page route"""
    return render_template('cases.html')



@app.route('/multi-predict')
def multi_predict_page():
    """Multiple prediction page route"""
    return render_template('multiple_predict.html')


@app.route('/api/test', methods=['GET'])
def test_api():
    """Test if the API is working properly"""
    return jsonify({'status': 'ok', 'message': 'API is working properly'})

@app.route('/introduction')
def introduction_page():
    """Background introduction page route"""
    return render_template('introduction.html')


@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        # Get input data
        data = request.json
        if not data:
            return jsonify({'error': 'No valid JSON data received'}), 400

        anion_smiles = data.get('anion')
        cation_smiles = data.get('cation')
        temperature = data.get('temperature')

        # Validate input
        if not anion_smiles or not cation_smiles or temperature is None:
            return jsonify({'error': 'Missing required input parameters'}), 400

        # Convert temperature to float
        try:
            temperature = float(temperature)
        except ValueError:
            return jsonify({'error': 'Temperature must be a valid number'}), 400

        # Check if SMILES are valid
        anion_mol = Chem.MolFromSmiles(anion_smiles)
        cation_mol = Chem.MolFromSmiles(cation_smiles)

        if anion_mol is None or cation_mol is None:
            return jsonify({'error': 'Invalid SMILES structure'}), 400

        # Extract features
        anion_features = get_molecular_features(anion_smiles)
        cation_features = get_molecular_features(cation_smiles)

        # Combine features
        features = np.concatenate([anion_features, cation_features, [temperature]])

        # Ensure models are loaded
        if alpha_model is None:
            if not load_models():
                return jsonify({'error': 'Failed to load models'}), 500

        # Use models for prediction
        alpha_prediction = alpha_model.predict([features])[0]
        beta_prediction = beta_model.predict([features])[0]
        pi_star_prediction = pi_star_model.predict([features])[0]

        # Return results
        return jsonify({
            'alpha': float(alpha_prediction),
            'beta': float(beta_prediction),
            'pi_star': float(pi_star_prediction)
        })

    except Exception as e:
        import traceback
        traceback.print_exc()  # Print detailed error information to console
        return jsonify({'error': f'Error during prediction: {str(e)}'}), 500


@app.route('/api/validate_smiles', methods=['POST'])
def validate_smiles():
    """Validate if SMILES structure is valid"""
    data = request.json
    smiles = data.get('smiles')

    if not smiles:
        return jsonify({'valid': False, 'error': 'No SMILES provided'})

    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return jsonify({'valid': False, 'error': 'Invalid SMILES structure'})

        canonical_smiles = Chem.MolToSmiles(mol)
        return jsonify({
            'valid': True,
            'canonical_smiles': canonical_smiles
        })
    except Exception as e:
        return jsonify({'valid': False, 'error': str(e)})


if __name__ == '__main__':
    print("Starting application, loading models...")
    load_models()

    print("Starting Flask application...")
    print(f"Home page: http://127.0.0.1:5000/")
    print(f"Prediction tool: http://127.0.0.1:5000/predict")
    print(f"API endpoint: http://127.0.0.1:5000/api/predict")
    print(f"Test API: http://127.0.0.1:5000/api/test")

    app.run(debug=True, port=5000)