Machine Learning for Molecular Science: Property Prediction and Drug-Target Interaction
📖 Overview
This project provides a framework for applying machine learning models to solve two fundamental problems in computational chemistry and drug discovery:

Molecular Property Prediction: Predicting quantitative physicochemical properties of a molecule (e.g., solubility, boiling point) by generating features from its chemical structure (SMILES).

Drug-Target Interaction (DTI) Prediction: Predicting whether a given small molecule (drug) will bind to a specific biological target (protein) using a pre-featurized dataset of molecular and protein descriptors.

The goal is to provide a clear, modular, and extensible pipeline for data preprocessing, model training, evaluation, and inference for both scenarios.

✨ Features
Dual-Task Framework: Handles both regression (property prediction) and classification (DTI) tasks.

Flexible Data Handling: Supports both on-the-fly featurization from SMILES (for property prediction) and the use of pre-featurized datasets (for DTI).

Modular Pipeline: Code is organized into distinct steps for data loading, preprocessing, training, and evaluation.

Model Flexibility: Easily swap different machine learning models (e.g., Random Forest, Gradient Boosting, Deep Neural Networks).

Clear Evaluation: Uses standard industry metrics (RMSE, R², Accuracy, AUC) to assess model performance.

📂 Project Structure
.
├── data/
│   ├── property_dataset.csv              # Example dataset for property prediction
│   └── drug_discovery_virtual_screening.csv # Pre-featurized DTI dataset
├── notebooks/
│   ├── 1_data_exploration.ipynb
│   └── 2_model_training.ipynb
├── src/
│   ├── preprocess.py                     # Functions for data cleaning and featurization
│   ├── models.py                         # Model architecture definitions
│   ├── train.py                          # Main script for training models
│   └── predict.py                        # Script for making predictions on new data
├── requirements.txt                      # Project dependencies
└── README.md                             # This file

⚙️ Installation
To set up the project environment, follow these steps. It is recommended to use a virtual environment.

Clone the repository:

git clone [https://github.com/your-username/molecular-ml-project.git](https://github.com/your-username/molecular-ml-project.git)
cd molecular-ml-project

Create and activate a virtual environment (optional but recommended):

python -m venv venv
source venv/bin/activate  # On Windows, use `venv\Scripts\activate`

Install the required packages:

pip install -r requirements.txt

Note: The rdkit library is essential for the property prediction task (to process SMILES strings). It is not required for the DTI task if you are using the provided drug_discovery_virtual_screening.csv file. The easiest way to install it is often via Conda: conda install -c conda-forge rdkit.

🚀 Usage
1. Data Preparation
Place your datasets in the data/ directory.

Property Prediction (property_dataset.csv):
A CSV file with smiles and property columns. The script will generate features from the SMILES strings.

smiles

solubility

CCO

-0.77

C1CCCCC1

-3.45

DTI Prediction (drug_discovery_virtual_screening.csv):
A pre-featurized CSV file where each row contains numerical descriptors for a compound-protein pair and a label. The target variable is active (binary classification).

molecular_weight

logp

h_bond_donors

protein_length

binding_affinity

active

499.67

2.48

1

678

5.99

0

436.17

3.28

3

1148

7.38

1

2. Training a Model
To train a new model, run the train.py script.

Example: Train a property prediction model

python src/train.py --task property --data_path data/property_dataset.csv --model RandomForestRegressor --output_dir models/

Example: Train a DTI prediction model

python src/train.py --task dti --data_path data/drug_discovery_virtual_screening.csv --model RandomForestClassifier --output_dir models/

3. Making Predictions
Use the predict.py script to run inference with a trained model.

Example: Predict the solubility of a new molecule

python src/predict.py --task property --model_path models/property_model.pkl --smiles "c1ccccc1"

Example: Predict interactions for a new set of candidates

# The input file must have the same feature columns as the training data
python src/predict.py --task dti --model_path models/dti_model.pkl --input_csv data/new_screen_candidates.csv

🤖 Models & Methods
Property Prediction:

Featurization: We use Extended-Connectivity Fingerprints (ECFP), generated via RDKit, to convert SMILES strings into fixed-size binary vectors.

Model: A Random Forest Regressor is used as a robust baseline.

DTI Prediction:

Featurization: The model uses pre-calculated physicochemical and structural descriptors provided in the input CSV file.

Model: A Random Forest Classifier or a Deep Neural Network (DNN) can be used to learn the relationship between the features and the interaction label (active).

📈 Evaluation
Model performance is assessed using the following metrics:

Property Prediction (Regression):

Root Mean Squared Error (RMSE): Measures the average magnitude of the prediction errors.

R-squared (R²): Represents the proportion of the variance in the dependent variable that is predictable from the independent variable(s).

DTI Prediction (Classification):

Accuracy: The proportion of correct predictions.

Area Under the ROC Curve (AUC): Measures the model's ability to distinguish between classes.

F1-Score: The harmonic mean of precision and recall, useful for imbalanced datasets.

💡 Future Work
[ ] Implement more advanced graph-based models like Graph Convolutional Networks (GCNs).

[ ] Integrate pre-trained protein language models (e.g., ESM, ProtBERT) for featurization.

[ ] Add support for multi-task learning (predicting several properties simultaneously).

[ ] Develop a simple web interface or API for interactive predictions.

[ ] Incorporate uncertainty quantification to estimate the confidence of predictions.