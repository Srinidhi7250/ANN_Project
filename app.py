import os
import pickle
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

# 1. Page Configuration (Must be the very first Streamlit command)
st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="centered"
)

# 2. Inject Custom CSS Styling
def load_css(file_name):
    if os.path.exists(file_name):
        with open(file_name, "r") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_css("style.css")

# 3. Path Configurations
MODEL_PATH = os.path.join("models", "ann_model.h5")
SCALER_PATH = os.path.join("models", "scaler.pkl")

# 4. Cached Resource Loading (Prevents reloading on every user click)
@st.cache_resource
def load_project_assets():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
        return None, None
    
    # Load Keras ANN model safely
    model = tf.keras.models.load_model(MODEL_PATH)
    
    # Load Preprocessing Scaler
    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)
        
    return model, scaler

model, scaler = load_project_assets()

# --- Main Application UI ---
st.title("🚢 Titanic Survival Predictor")
st.markdown("Predict passenger survival probability using an **Artificial Neural Network (ANN)** model.")

# Visual Validation check to verify models exist
if model is None or scaler is None:
    st.error("⚠️ Model or Scaler files not found! Please run `implementation/train_model.py` first to generate your neural network artifacts.")
    st.stop()

st.write("---")

# 5. User Input Interface Split into Form Columns
st.subheader("Passenger Information")

col1, col2 = st.columns(2)

with col1:
    pclass = st.selectbox("Ticket Class (Pclass)", options=[1, 2, 3], format_func=lambda x: f"Class {x}")
    sex = st.selectbox("Gender", options=["Male", "Female"])
    age = st.number_input("Age in Years", min_value=0, max_value=100, value=30, step=1)
    fare = st.number_input("Ticket Fare ($)", min_value=0.0, max_value=600.0, value=32.20, step=0.5)

with col2:
    sibsp = st.number_input("Siblings / Spouses Aboard (SibSp)", min_value=0, max_value=10, value=0, step=1)
    parch = st.number_input("Parents / Children Aboard (Parch)", min_value=0, max_value=10, value=0, step=1)
    embarked = st.selectbox("Port of Embarkation", options=["Cherbourg", "Queenstown", "Southampton"])

# 6. Transform User Inputs to Match Train Pipeline (One-Hot Encoded features)
# Expected structure array sequence from training layout:
# ['Pclass', 'Age', 'SibSp', 'Parch', 'Fare', 'Sex_male', 'Embarked_Q', 'Embarked_S']

sex_male = 1 if sex == "Male" else 0

embarked_q = 0
embarked_s = 0
if embarked == "Queenstown":
    embarked_q = 1
elif embarked == "Southampton":
    embarked_s = 1

# Compile inputs into raw data vector matching training sequence layout
input_data = np.array([[pclass, age, sibsp, parch, fare, sex_male, embarked_q, embarked_s]])

# 7. Execution and Inference Activation
if st.button("Analyze Survival Likelihood"):
    with st.spinner("Processing through Neural Network..."):
        # Scale inputs using the fitted training scaler matrix
        scaled_input = scaler.transform(input_data)
        
        # Pass scaled metrics directly to ANN 
        prediction_prob = model.predict(scaled_input)[0][0]
        prediction_percentage = prediction_prob * 100
        
        st.write("### Result Analysis")
        
        # Display customized beautiful dynamic metrics boxes utilizing your style.css custom classes
        if prediction_prob >= 0.5:
            st.markdown(
                f"""
                <div class="prediction-card survival-positive">
                    <h3>🎉 Result: Survived</h3>
                    <p>The Artificial Neural Network estimates a <strong>{prediction_percentage:.2f}%</strong> probability of survival.</p>
                </div>
                """, 
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f"""
                <div class="prediction-card survival-negative">
                    <h3>⚠️ Result: Did Not Survive</h3>
                    <p>The Artificial Neural Network estimates a <strong>{(100 - prediction_percentage):.2f}%</strong> probability of casualty (Survival Chance: {prediction_percentage:.2f}%).</p>
                </div>
                """, 
                unsafe_allow_html=True
            )

# Optional Footer Info Layout
st.sidebar.markdown("### Model Properties")
st.sidebar.info("Type: Artificial Neural Network (ANN)\n\nFramework: TensorFlow Keras\n\nDataset: Titanic Data")