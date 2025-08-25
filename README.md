🦠 Flu Vaccine Uptake Predictor (H1N1 & Seasonal)
=================================================

This is a Flask-based web application that predicts whether a person is likely to get H1N1 and/or Seasonal Flu vaccines based on demographic, behavioral, and health-related inputs. The model is trained on the Flu Shot Learning dataset from a real-world data competition.

--------------------------------------------------
🧠 Model Details

The app uses a stacked ensemble model built with:
- LightGBM
- XGBoost
- Random Forest

Each vaccine (H1N1 & Seasonal) has its own trained pipeline using:
- Stratified cross-validation
- SMOTE oversampling
- Feature selection
- Hyperparameter tuning

--------------------------------------------------
🧰 Features

- Web interface built with HTML/CSS/Jinja2
- Input form for all model features
- Displays predictions: Yes / No
- Displays prediction confidence as percentages
- Back button to return to the input form
- Separate predictions for H1N1 and Seasonal Flu

--------------------------------------------------
📁 Project Structure

FluVaccinePredictor/
│
├── app.py                 # Main Flask web application
├── model_pipeline.pkl     # Trained stacked ML model pipeline
├── train_model.py         # Script used to train and save the model
├── templates/
│   ├── index.html         # Form input page
│   └── report.html        # Prediction results page
├── static/
│   └── style.css          # Custom CSS styles
├── requirements.txt       # Python dependencies
└── README.md              # Project description

--------------------------------------------------
🛠️ Installation & Running Locally

1. Clone the repo:
   git clone https://github.com/YOUR_USERNAME/flu-vaccine-predictor.git
   cd flu-vaccine-predictor

2. Install the dependencies:
   pip install -r requirements.txt

3. Run the app:
   python app.py


--------------------------------------------------
📊 Input Features

The app allows input for:
- age_group, education, race, sex, income_poverty
- marital_status, rent_or_own, employment_status
- hhs_geo_region, census_msa
- household_adults, household_children
- opinion_h1n1_vacc_effective, opinion_h1n1_risk, opinion_h1n1_sick_from_vacc
- opinion_seas_vacc_effective, opinion_seas_risk, opinion_seas_sick_from_vacc
- chronic_med_condition, health_worker, health_insurance, behavioral_antiviral_meds, and more

--------------------------------------------------
📸 Screenshots

(Include screenshots here if available)

--------------------------------------------------
📜 License

This project is open-source and available under the MIT License.

--------------------------------------------------
🙋‍♂️ Author

Aatif Ahamed Jafer Ali  
Machine Learning Engineer  
Puducherry, India  
Email: amal.aathif@gmail.com

--------------------------------------------------
🌟 Star This Repo!

If you found this project helpful or interesting, please give it a ⭐ on GitHub!
