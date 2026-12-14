# Student Burnout Predictor

Predicts a student's burnout level (Low, Medium or High) from academic, lifestyle and behavioural factors, using the `student_mental_health_burnout` dataset in this repo.

## What is here

- `student burnout.ipynb` - the notebook behind the app: exploring the data, encoding the categorical columns, and training and comparing the classifiers.
- `app.py` - a Streamlit app with three pages: **Prediction**, **Data Explorer** and **Model Performance**.
- `student_mental_health_burnout.csv` - the dataset both of them use.

## Tools

Python, pandas, NumPy, scikit-learn, Streamlit, Matplotlib, Seaborn, joblib.

## Running the app

```bash
pip install streamlit pandas numpy scikit-learn matplotlib seaborn joblib
streamlit run app.py
```

The app needs only `student_mental_health_burnout.csv`, which is in this repo. On the first run it rebuilds the model from that file, following the notebook: LabelEncoder on every object column, an 80/20 split with random_state=42, and a Random Forest with random_state=42. The rebuild takes a few seconds and is cached for the rest of the session, so no `model.pkl` has to be committed.

## About the models

The app's Model Performance page compares three classifiers trained on this data: Logistic Regression, Decision Tree and Random Forest. It shows the comparison table and marks the best performing one.
