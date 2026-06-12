import os
import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout

# 1. Set up file paths based on your project structure
DATA_DIR = os.path.join('..', 'data')
DATA_PATH = os.path.join(DATA_DIR, 'titanic.csv')
MODEL_DIR = os.path.join('..', 'models')

# Fallback paths if running the script directly from the root folder instead of /implementation
if not os.path.exists(os.path.join('..', 'implementation')):
    DATA_DIR = os.path.join('data')
    DATA_PATH = os.path.join(DATA_DIR, 'titanic.csv')
    MODEL_DIR = os.path.join('models')

# Ensure the data directory exists
os.makedirs(DATA_DIR, exist_ok=True)

# 2. Automatically download dataset if it doesn't exist
if not os.path.exists(DATA_PATH):
    print("Dataset not found locally. Downloading Titanic dataset automatically...")
    url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
    try:
        df = pd.read_csv(url)
        df.to_csv(DATA_PATH, index=False)
        print(f"Dataset successfully saved to: {DATA_PATH}")
    except Exception as e:
        raise Exception(f"Failed to download the dataset automatically: {e}")
else:
    print(f"Dataset found locally at: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)

# 3. Basic Preprocessing & Feature Engineering
df = df.drop(columns=['PassengerId', 'Name', 'Ticket', 'Cabin'])

# Handle missing values
df['Age'] = df['Age'].fillna(df['Age'].median())
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
df['Fare'] = df['Fare'].fillna(df['Fare'].median())

# Convert categorical variables to numeric (One-Hot Encoding)
df = pd.get_dummies(df, columns=['Sex', 'Embarked'], drop_first=True)

# Separate features (X) and target (y)
X = df.drop(columns=['Survived'])
y = df['Survived']

# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Feature Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Ensure models directory exists
os.makedirs(MODEL_DIR, exist_ok=True)

# Save the scaler to the models folder for Streamlit
scaler_path = os.path.join(MODEL_DIR, 'scaler.pkl')
with open(scaler_path, 'wb') as f:
    pickle.dump(scaler, f)
print(f"Scaler saved successfully to {scaler_path}")

# 5. Build the Artificial Neural Network (ANN)
model = Sequential([
    Dense(units=16, activation='relu', input_dim=X_train_scaled.shape[1]),
    Dropout(0.2),
    Dense(units=8, activation='relu'),
    Dropout(0.2),
    Dense(units=1, activation='sigmoid')  # Binary classification
])

# Compile the ANN
model.compile(optimizer='adam', 
              loss='binary_crossentropy', 
              metrics=['accuracy'])

# 6. Train the Model
print("\nTraining the Artificial Neural Network...")
model.fit(X_train_scaled, y_train, epochs=30, batch_size=32, validation_split=0.1, verbose=1)

# Evaluate on test data
loss, accuracy = model.evaluate(X_test_scaled, y_test, verbose=0)
print(f"\nModel Training Complete.")
print(f"Test Accuracy: {accuracy * 100:.2f}%")

# 7. Save the ANN Model
model_path = os.path.join(MODEL_DIR, 'ann_model.h5')
model.save(model_path)
print(f"ANN model saved successfully to {model_path}")