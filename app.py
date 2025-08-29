import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from pymongo import MongoClient
from sklearn.preprocessing import StandardScaler, LabelEncoder

# Connect to MongoDB
client = MongoClient("mongodb://localhost:27017/")
db = client["ad_click_db"]  # Database
collection = db["ad_predictions"]  # Collection

# Load trained model and preprocessors
model = joblib.load("ad_click_model.pkl")
scaler = joblib.load("scaler.pkl")
label_encoders = joblib.load("label_encoders.pkl")

# Streamlit UI
st.title("Ad Click Prediction System")
st.write("Enter user details to predict ad click behavior.")

# Input form
with st.form("user_input_form"):
    age = st.number_input("Age", min_value=0, max_value=100, value=None, placeholder="Enter age")
    gender = st.selectbox("Gender", ["Select"] + list(label_encoders["gender"].classes_))
    device_type = st.selectbox("Device Type", ["Select"] + list(label_encoders["device_type"].classes_))
    ad_position = st.selectbox("Ad Position", ["Select"] + list(label_encoders["ad_position"].classes_))
    browsing_history = st.selectbox("Browsing History", ["Select"] + list(label_encoders["browsing_history"].classes_))
    time_of_day = st.selectbox("Time of Day", ["Select"] + list(label_encoders["time_of_day"].classes_))
    
    # Submit button
    submitted = st.form_submit_button("Predict")

# Process prediction if form is submitted
if submitted:
    if None in [age] or "Select" in [gender, device_type, ad_position, browsing_history, time_of_day]:
        st.error("Please fill all fields correctly.")
    else:
        # Prepare input data
        input_data = pd.DataFrame([[age, gender, device_type, ad_position, browsing_history, time_of_day]],
                                  columns=["age", "gender", "device_type", "ad_position", "browsing_history", "time_of_day"])

        # Encode categorical features
        for col in ["gender", "device_type", "ad_position", "browsing_history", "time_of_day"]:
            input_data[col] = label_encoders[col].transform(input_data[col])

        # Scale numerical features
        input_scaled = scaler.transform(input_data)

        # Make prediction
        prediction = model.predict(input_scaled)[0]
        prediction_prob = model.predict_proba(input_scaled)[0][1]

        # Display result
        if prediction == 1:
            st.success(f"User is likely to click the ad! (Confidence: {prediction_prob:.2f})")
        else:
            st.error(f"User is unlikely to click the ad. (Confidence: {1 - prediction_prob:.2f})")

        # Save to MongoDB
        user_data = {
            "age": age,
            "gender": gender,
            "device_type": device_type,
            "ad_position": ad_position,
            "browsing_history": browsing_history,
            "time_of_day": time_of_day,
            "prediction": int(prediction),
            "confidence": float(prediction_prob)
        }
        collection.insert_one(user_data)
        st.info("Prediction saved to MongoDB!")

# Display saved predictions from MongoDB
if st.button("Show Previous Predictions"):
    data = list(collection.find({}, {"_id": 0}))  # Fetch all records, exclude MongoDB ID
    if data:
        df = pd.DataFrame(data)
        st.dataframe(df)

        # Visualization: Click Distribution
        fig, ax = plt.subplots()
        sns.countplot(x='prediction', data=df, palette='coolwarm', ax=ax)
        ax.set_xticklabels(['Not Clicked', 'Clicked'])
        ax.set_title("Ad Click Predictions Distribution")
        st.pyplot(fig)

        # Visualization: Age vs Click Prediction
        fig, ax = plt.subplots()
        sns.histplot(data=df, x='age', hue='prediction', multiple='stack', bins=20, palette='coolwarm', ax=ax)
        ax.set_title("Age Distribution by Ad Click Prediction")
        st.pyplot(fig)
    else:
        st.warning("No records found.")