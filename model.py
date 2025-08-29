import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder

# Load dataset
df = pd.read_csv("dataset/ad_click_dataset.csv")

# Check available columns
print("Dataset Columns:", df.columns)

# Drop unnecessary columns
df.drop(columns=["id", "full_name"], errors="ignore", inplace=True)

# Handle missing values
df["age"].fillna(df["age"].median(), inplace=True)

for col in ["gender", "device_type", "ad_position", "browsing_history", "time_of_day"]:
    df[col].fillna(df[col].mode()[0], inplace=True)

# Encode categorical features
label_encoders = {}
for col in ["gender", "device_type", "ad_position", "browsing_history", "time_of_day"]:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le  # Store for later use

# Define features and target
X = df.drop(columns=["click"], errors="ignore")
y = df["click"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale numerical features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train_scaled, y_train)

# Save model and preprocessors
joblib.dump(model, "ad_click_model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(label_encoders, "label_encoders.pkl")

print("Model trained and saved successfully!")
