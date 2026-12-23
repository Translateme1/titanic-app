# Titanic Survival App

A Streamlit web app to explore the Titanic dataset and predict passenger survival using trained Random Forest classifier.

## Data
- Source: Kaggle *Titanic - Machine Learning from Disaster* (`data/train.csv`, 891 passengers).
- Features used: `Pclass`, `Sex`, `Age`, `SibSp`, `Parch`, `Fare`, `Embarked`.

## Usage
1. Install dependencies:
   pip install -r requirements.txt
2. Train and save the model:
   python train_model.py
3. Run the app:
   streamlit run app.py