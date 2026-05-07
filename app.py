from flask import Flask, request, jsonify
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import joblib
import os

app = Flask(__name__)


data = {
    "fever": [1,1,0,1,0,1,0,1],
    "cough": [1,1,0,0,1,1,0,0],
    "headache": [1,0,1,1,0,1,0,0],
    "fatigue": [1,1,1,0,1,1,0,0],
    "disease": [
        "Flu",
        "Covid",
        "Migraine",
        "Typhoid",
        "Cold",
        "Covid",
        "Healthy",
        "Healthy"
    ]
}

df = pd.DataFrame(data)

X = df.drop("disease", axis=1)
y = df["disease"]



encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)



model = RandomForestClassifier()

model.fit(X, y_encoded)



joblib.dump(model, "disease_model.pkl")
joblib.dump(encoder, "label_encoder.pkl")


def check_severity(count):

    if count <= 1:
        return "Low"

    elif count <= 3:
        return "Medium"

    else:
        return "High"



def recommend_hospital(severity):

    hospitals = {
        "Low": "Primary Health Center",
        "Medium": "City Care Hospital",
        "High": "Emergency Multi-Speciality Hospital"
    }

    return hospitals[severity]



def save_patient_history(name, disease):

    file_exists = os.path.isfile("patient_history.csv")

    history = pd.DataFrame({
        "Patient": [name],
        "Disease": [disease]
    })

    history.to_csv(
        "patient_history.csv",
        mode='a',
        header=not file_exists,
        index=False
    )


@app.route('/')

def home():
    return "Smart Hospital AI Running Successfully"



@app.route('/predict', methods=['POST'])

def predict():

    data = request.json

    name = data["name"]

    symptoms = [
        data["fever"],
        data["cough"],
        data["headache"],
        data["fatigue"]
    ]

    symptom_count = sum(symptoms)

    prediction = model.predict([symptoms])[0]

    disease = encoder.inverse_transform([prediction])[0]

    severity = check_severity(symptom_count)

    hospital = recommend_hospital(severity)

    save_patient_history(name, disease)

    return jsonify({

        "Patient Name": name,
        "Predicted Disease": disease,
        "Severity Level": severity,
        "Recommended Hospital": hospital

    })



if __name__ == '__main__':
    app.run(debug=True)