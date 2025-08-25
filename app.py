from flask import Flask, render_template, request
import pandas as pd
import joblib
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

class SafeFeatureEngineer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        if 'age' in X.columns:
            X['is_elderly'] = (X['age'] > 60).astype(int)
        else:
            X['is_elderly'] = 0

        health_related = [col for col in X.columns 
                          if ('health' in col.lower() or 
                              'disease' in col.lower() or 
                              'chronic' in col.lower())]

        binary_cols = [col for col in health_related 
                       if X[col].nunique() == 2 and X[col].dtype in ['int64', 'float64']]

        if len(binary_cols) >= 2:
            X['health_risk'] = (X[binary_cols[0]].astype(bool) & 
                                X[binary_cols[1]].astype(bool)).astype(int)
        else:
            X['health_risk'] = 0

        return X

app = Flask(__name__)
model = joblib.load("model_pipeline.pkl")

category_maps = {
    "age_group": {
        '18 - 34 Years': 0,
        '35 - 44 Years': 1,
        '45 - 54 Years': 2,
        '55 - 64 Years': 3,
        '65+ Years': 4
    },
    "education": {
        '< 12 Years': 0,
        '12 Years': 1,
        'Some College': 2,
        'College Graduate': 3
    },
    "race": {
        'White': 0,
        'Black': 1,
        'Other or Multiple': 2
    },
    "sex": {
        'Female': 0,
        'Male': 1
    },
    "income_poverty": {
        'Below Poverty': 0,
        '<= $75,000, Above Poverty': 1,
        '> $75,000': 2
    },
    "marital_status": {
        'Not Married': 0,
        'Married': 1
    },
    "rent_or_own": {
        'Own': 1,
        'Rent': 0
    },
    "employment_status": {
        'Employed': 0,
        'Unemployed': 1,
        'Not in Labor Force': 2
    },
    "hhs_geo_region": {
        'xjpbphf': 0, 'bhuqouq': 1, 'qufhix': 2, 'lrircsnp': 3,
        'atmpeygn': 4, 'oxchjgsf': 5, 'kbazzjca': 6,
        'lzgpxyit': 7, 'fpwskwrf': 8, 'mlyzmhmf': 9
    },
    "census_msa": {
        'MSA, Not Principle  City': 0,
        'MSA, Principle City': 1,
        'Non-MSA': 2
    },
    "employment_industry": {
        'missing': -1,
        'pxcmvidr': 0, 'xsavczh': 1, 'emcorrs': 2, 'mcubkhph': 3,
        'fcxhlnwr': 4, 'haxffmxo': 5, 'oijqvulv': 6, 'vjjrobsf': 7,
        'xqicxuve': 8, 'cfqqtusy': 9, 'momjbouy': 10, 'dotnnunm': 11,
        'wlfvacwt': 12, 'nduyfdeo': 13, 'dcjcmpih': 14
    },
    "employment_occupation": {
        'missing': -1,
        'xtkaffoo': 0, 'emcorrs': 1, 'xgwztkwe': 2, 'oijqvulv': 3,
        'xqicxuve': 4, 'cfqqtusy': 5, 'mcubkhph': 6, 'vjjrobsf': 7,
        'qxajmpny': 8, 'haxffmxo': 9, 'wlfvacwt': 10, 'dotnnunm': 11,
        'nduyfdeo': 12, 'dcjcmpih': 13
    }
}

@app.route('/')
def index():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    raw_data = {k: request.form[k] for k in request.form}

    numeric_data = {}
    for key, value in raw_data.items():
        if key in category_maps:
            numeric_data[key] = category_maps[key].get(value, -1)  
        else:
            try:
                numeric_data[key] = float(value)
            except:
                numeric_data[key] = 0

    input_df = pd.DataFrame([numeric_data])

    h1n1_pred = model.predict(input_df)[0]
    seasonal_pred = model.predict(input_df)[0]
    h1n1_proba = model.predict_proba(input_df)[0][1]
    seasonal_proba = model.predict_proba(input_df)[0][1]

    return render_template(
    'report.html',
    prediction_h1n1=h1n1_pred,
    prediction_seasonal=seasonal_pred,
    proba_h1n1=round(h1n1_proba * 100, 2),
    proba_seasonal=round(seasonal_proba * 100, 2)
)

if __name__ == '__main__':
    app.run(debug=True)
