
# ANN – Customer Churn Prediction

## Project Overview

This project implements an **Artificial Neural Network (ANN)** to predict whether a bank customer is likely to leave the bank based on customer demographics and banking behaviour.

The project demonstrates an end-to-end deep learning workflow, from data exploration and preprocessing to ANN model development, training, and customer churn prediction.

## Problem Statement

Customer churn is a major challenge for banks. Losing customers can affect revenue and business growth.

The objective of this project is to develop an ANN-based binary classification model that identifies customers who are likely to leave the bank.

This can help banks understand customer behaviour and take proactive steps to improve customer retention.

## Dataset

**Dataset:** `Churn_Modelling.csv`

The dataset contains 10,000 customer records and 14 original columns.

### Features

| Feature | Description |
|---|---|
| CreditScore | Customer's credit score |
| Geography | Customer's country |
| Gender | Customer's gender |
| Age | Customer's age |
| Tenure | Number of years with the bank |
| Balance | Account balance |
| NumOfProducts | Number of bank products |
| HasCrCard | Whether the customer has a credit card |
| IsActiveMember | Whether the customer is an active member |
| EstimatedSalary | Customer's estimated salary |

**Target Variable:** `Exited`

- `0` – Customer stays with the bank.
- `1` – Customer leaves the bank.

## Technologies and Libraries

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- TensorFlow
- Keras
- Streamlit
- Jupyter Notebook

## Project Implementation

### 1. Data Loading and Exploration

- Loaded the dataset using Pandas.
- Explored the dataset using `head()`, `info()`, `describe()`, and `shape`.
- Checked the data types and basic statistical information.
- Identified unnecessary columns for model training.

### 2. Data Preprocessing

Removed the following columns because they do not contribute useful predictive information to the model:

- RowNumber
- CustomerId
- Surname

### 3. Categorical Feature Encoding

Converted categorical features into numerical representations.

**Label Encoding – Gender**

Used `LabelEncoder` to convert Gender into numerical values.

**One-Hot Encoding – Geography**

Used `OneHotEncoder` to transform Geography into three separate features:

- Geography_France
- Geography_Germany
- Geography_Spain

### 4. Feature Selection

Separated the independent variables (X) and dependent variable (y).

- **X:** Customer features used for prediction.
- **y:** Exited (target variable).

After removing unnecessary columns and encoding categorical variables, the final dataset contained 12 input features.

### 5. Train-Test Split

Split the dataset into training and testing sets using an 80:20 ratio.

- Training data: 8,000 records.
- Testing data: 2,000 records.

### 6. Feature Scaling

Applied feature scaling to standardize numerical input features before passing them to the neural network.

### 7. ANN Model Building

Built an Artificial Neural Network using TensorFlow and Keras with a Sequential model.

**Model Architecture**

| Layer | Neurons | Activation |
|---|---:|---|
| Input Layer | 12 features | — |
| Hidden Layer 1 | 64 | ReLU |
| Hidden Layer 2 | 32 | ReLU |
| Output Layer | 1 | Sigmoid |

**Why these activation functions?**

- ReLU: Introduces non-linearity in hidden layers.
- Sigmoid: Produces a probability between 0 and 1 for binary classification.

### 8. Model Training

- Trained the ANN using the training dataset.
- Configured the model for binary classification.
- Used validation data to monitor training performance.
- Monitored training progress across epochs.

### 9. Model Evaluation

Model evaluation is used to understand how well the ANN performs on unseen customer data.

Relevant classification metrics include:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- ROC-AUC

### 10. Model and Preprocessing Object Saving

Saved preprocessing objects using Pickle so that the same transformations can be applied to new customer data.

Saved objects include:

- `label_encoder_gender.pkl`
- `onehot_encoder.pkl`
- Feature scaler (if generated)
- Trained ANN model (if saved)

### 11. Customer Churn Prediction

The trained ANN model can be used to predict whether a new customer is likely to leave the bank.

The prediction workflow involves:

1. Accepting customer details.
2. Converting categorical inputs using the saved encoders.
3. Applying the same feature scaling used during training.
4. Passing the processed data to the ANN model.
5. Generating a churn probability.
6. Classifying the customer as likely to churn or not likely to churn.

## Project Structure

```text
ANN-Customer-Churn-Prediction/
│
├── experiments.ipynb
├── Churn_Modelling.csv
├── label_encoder_gender.pkl
├── onehot_encoder.pkl
├── requirement.txt
├── app.py
├── model.h5
├── scaler.pkl
└── README.md

## Author

**Dharani Kaligi**

GitHub: [Dharani-kaligi](https://github.com/Dharani-kaligi)
