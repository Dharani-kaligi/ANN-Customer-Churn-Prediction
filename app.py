import numpy as np
import pandas as pd
import pickle
import streamlit as st
import tensorflow as tf
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder


# Load the trained model

# Load the model

model = tf.keras.models.load_model('model.h5')

# Load the scaler encoder

with open('label_encoder_gender.pkl','rb') as file:
    label_encoder_gender = pickle.load(file)

with open('onehot_encoder.pkl', 'rb') as file:
    onehot_encoder = pickle.load(file)

with open('scale.pkl', 'rb') as file:
    scaler = pickle.load(file)


# streamlit app

st.title("Customer Churn Prediction")

credit_score = st.number_input("Credit Score")
geography = st.selectbox("Geography", onehot_encoder.categories_[0])
gender = st.selectbox("Gender", label_encoder_gender.classes_)
age = st.number_input("Age", 18, 40)
tenure = st.number_input("Tenure", 0, 10, 5)
balance = st.number_input("Balance")
num_products = st.slider("Number of Products", 1, 4)
has_cr_card = st.selectbox("Has Credit Card?", [1, 0])
is_active = st.selectbox("Is Active Member?", [1, 0])
salary = st.number_input("Estimated Salary", min_value=0.0, value=120000.0)


# Prepare input data

input_data = pd.DataFrame({
    'CreditScore': [credit_score],
    'Geography': [onehot_encoder.transform([[geography]])[0]],
    'Gender': [label_encoder_gender.transform([gender])[0]],
    'Age': [age],
    'Tenure': [tenure],
    'Balance': [balance],
    'NumOfProducts': [num_products],
    'HasCrCard': [has_cr_card],
    'IsActiveMember': [is_active],
    'EstimatedSalary': [salary]
})

# scale the input data

input_data_scaled = scaler.transform(input_data)

# Make prediction

prediction = model.predict(input_data_scaled)
prediction_proba = prediction[0][0]

if prediction_proba > 0.5:
    st.write("The customer is likely to churn.")
else:
    st.write("The customer is unlikely to churn.")
