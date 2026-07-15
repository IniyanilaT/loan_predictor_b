from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

model = joblib.load('model.pkl')
scaler = joblib.load('scaler.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    features = [
        float(request.form['RevolvingUtilizationOfUnsecuredLines']),
        float(request.form['age']),
        float(request.form['NumberOfTime30_59DaysPastDueNotWorse']),
        float(request.form['DebtRatio']),
        float(request.form['MonthlyIncome']),
        float(request.form['NumberOfOpenCreditLinesAndLoans']),
        float(request.form['NumberOfTimes90DaysLate']),
        float(request.form['NumberRealEstateLoansOrLines']),
        float(request.form['NumberOfTime60_89DaysPastDueNotWorse']),
        float(request.form['NumberOfDependents']),
    ]

    features_scaled = scaler.transform([features])
    prediction = model.predict(features_scaled)[0]
    probability = model.predict_proba(features_scaled)[0][1]

    result = "Risky" if prediction == 1 else "Safe"
    return render_template('index.html', prediction=result, probability=round(probability*100, 2))

if __name__ == '__main__':
    app.run(debug=True)