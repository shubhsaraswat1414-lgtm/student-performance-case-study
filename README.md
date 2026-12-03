# Student Academic Performance Prediction

Machine Learning Fundamentals, B.Tech CSE Semester III · Case Study 184

This Streamlit app uses attendance, internal marks out of 30, assignment completion, previous term marks, and weekly study hours to predict **Needs Support**, **Satisfactory**, or **Strong**. It is a classroom demonstration built with fictional student records.

[Open the live Streamlit app](https://student-performance-case-study-184.streamlit.app/).

[One-page report](output/pdf/case-study-184-report.pdf) · [Deployed form](output/demo/streamlit-form.jpg) · [Example prediction](output/demo/streamlit-prediction.jpg)

## Run locally

Use Python 3.13. From the project directory, install the dependencies and start the app:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL printed by Streamlit. You can submit the prefilled example or enter your own fictional values. Keep `student_performance_model.joblib` next to `app.py`.

## Dataset and model

The notebook creates 800 fictional student records and uses the final score to assign the target: below 50% is Needs Support, 50% to below 75% is Satisfactory, and 75% or higher is Strong. Final score is excluded from the model inputs. There are 640 training records and 160 held-out test records.

The notebook selects the model using five-fold stratified cross-validation on the training records. Logistic Regression had the highest mean macro F1 (0.6976), so its preprocessing and classifier are saved together in the Joblib file.

| Model | Test accuracy | Macro precision | Macro recall | Macro F1 | Needs Support recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.7500 | 0.7355 | 0.7491 | 0.7404 | 0.6944 |
| Decision Tree | 0.7000 | 0.6891 | 0.6579 | 0.6628 | 0.4444 |
| Random Forest | 0.7500 | 0.7370 | 0.7325 | 0.7318 | 0.6111 |

The selected model flagged 25 of the 36 Needs Support records in the test set. Shuffling internal marks or previous term marks caused the biggest drops in macro F1 for this simulation. The results reflect the assumptions used to generate the records. A mentor should use the estimate to guide a check-in and consider the student's circumstances before making decisions.

## Project files

- `app.py` contains the Streamlit form and prediction display.
- `student_performance.ipynb` generates and validates the data, compares the models, and saves the selected pipeline.
- `student_performance.csv` contains the fictional dataset.
- `student_performance_model.joblib` contains the fitted scaler and classifier.
- `requirements.txt` pins the runtime dependencies.

## Community Cloud configuration

Use `main` as the branch, `app.py` as the entry point, and Python 3.13 in Advanced settings. The app needs no secrets. See the [Streamlit Community Cloud deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy).
