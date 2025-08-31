# ------------------------------------------------------------------------------
# Machine Learning for Drug-Target Interaction (DTI) Prediction
# ------------------------------------------------------------------------------
# This script is based on the "Drug-Target Interaction Prediction" task
# described in the provided ReadMe.md file.
#
# It performs the following steps:
#   1. Loads the pre-featurized dataset (`drug_discovery_virtual_screening.csv`).
#   2. Preprocesses the data by separating features and the target variable.
#   3. Splits the data into training and testing sets.
#   4. Trains a Random Forest Classifier model.
#   5. Evaluates the model's performance using Accuracy, AUC, and F1-Score.
#   6. Prints a classification report with the results.
#
# To run this code:
#   1. Make sure you have pandas and scikit-learn installed:
#      pip install pandas scikit-learn
#   2. Place this script in the same directory as your
#      `drug_discovery_virtual_screening.csv` file.
#   3. Execute the script from your terminal:
#      python your_script_name.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import KNN
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, classification_report

# first we need to train a model that will take and load the data 
# primarily from the drug target interaction
# we need argments like the datapath as a string
def train_drug_inter_model(data_path:str):
    print("Staring the Drug_target Intercation prediction")

    # now we start with the data loading through the pandas library
    # we will use try except for proper file handling errors
    try:
        print(f"\n1/5 Loading Data from '{data_path}' ...")
        df = pd.read_csv(data_path)
        print("Data Loaded Successfully")
        print(f"Dataset shape: {df.shape[0]} rows, {df.shape[1]}")
    except FileNotFoundError:
        print(f"Error, The file {data_path} is not found")
        print("Please ensure the script is in the same directory as shown")
        return
    
    """
    Now we need to preprocess the data by sepearting x from y
    The target variable is active 
    and the non-feature columns like 'compound_id' and 'protein_id' will be dropped
    """
    print("\n[2/5] Preporcessing data...")
    target_column = 'active'
    # this will be the columns we have to drop
    features = df.drop(columns=[target_column,'compund_id','protein_id'])
    target = df[target_column]
    
    print(f"Features created with {features.shape[1]} columns.")
    print(f"Target variable: '{target_column}'")
    
    """
    Now we need to split the data into training and testing data with a 80/20 split 
    """
    
    print("\n splitting data into training and testing sets")
    X_train, X_test, Y_train, Y_test = train_test_split(features, target, test_size=0.2, random_state=42, stratify=target)
    # now we are going to show the split size and samples that are going to be shown
    print(f"Training dataset: {len(X_train)} samples")
    print(f"Test dataset: {len(X_test)} samples")
    
    """ 
    this is where train the model
    we are figuring out which model to use
    the first case we will use random forest
    """
    
    print("\n[4/5] Training the RandomForestClassifier model...")
    model = RandomForestClassifier(n_estimators=100,random_state = 42, n_jobs =-1) # the n jobs will be better for utilizing all of the CPU
    model.fit(X_train,Y_train)
    modelo = KNN(n_estimators=100,random_state = 42, n_jobs =-1)
    # this is use of the K_nearest Neighbors
    modelo.fit(X_train,Y_train)
    print("model training is complete")
    
    # now we need to evalate the model of the random forest classifier
    y_predictor = model.predict(X_test)
    # this will give probabilities for the psitive class
    Y_predictor_probabiliy = model.predict_proba(X_test[:1])
    
    # now we need the metrics like accuracy, precision, and F1
    accuracy = accuracy_score(Y_test, y_predictor)
    area_under_curve = roc_auc_score(Y_test, Y_predictor_probabiliy)
    f1 = f1_score(Y_test, y_predictor)
    
    print("Evaluation complete.")
    print("\n--- Model Performance ---")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"AUC Score: {area_under_curve:.4f}")
    print(f"F1-Score: {f1:.4f}")
    print("-------------------------")
    
    # Display a detailed classification report
    print("\nClassification Report:")
    print(classification_report(Y_test, y_predictor, target_names=['Inactive (0)', 'Active (1)']))
    
if __name__ == '__main__':
    # Define the path to the dataset.
    # This assumes the CSV file is in the same directory as the script.
    DATA_FILE_PATH = 'drug_discovery_virtual_screening.csv'
    train_drug_inter_model(DATA_FILE_PATH)