from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load the trained model
model = joblib.load("iris_model.pkl")

@app.route("/")
def home():
    return render_template("index.html")  # loads HTML form

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get input values from form
        features = [
            float(request.form["f1"]),
            float(request.form["f2"]),
            float(request.form["f3"]),
            float(request.form["f4"])
        ]
        prediction = model.predict([features])[0]

        # Map numeric label to species name
        species_map = {0: "Setosa", 1: "Versicolor", 2: "Virginica"}
        return f"<h2>Predicted Species: {species_map[prediction]}</h2>"

    except Exception as e:
        return f"Error: {e}"

if __name__ == "__main__":
    app.run(debug=True)
