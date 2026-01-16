import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import pickle

# Load dataset
data = pd.read_csv("Sonar_Data.csv", header=None)

X = data.drop(columns=60)
Y = data[60]

# Split data
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, stratify=Y, random_state=42
)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, Y_train)

# Save model
pickle.dump(model, open("sonar_model.pkl", "wb"))

print("Model saved successfully")
