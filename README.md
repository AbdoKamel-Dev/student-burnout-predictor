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

The app needs `student_mental_health_burnout.csv` and `model.pkl` in the same folder as `app.py`. `model.pkl` is not committed here, so the app will stop at startup until it is added.

## About the models

The app's Model Performance page compares three classifiers trained on this data: Logistic Regression, Decision Tree and Random Forest. It shows the comparison table and marks the best performing one.
