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

In the initial five-fold stratified comparison, Logistic Regression had the highest mean macro F1 (0.6976). The table below records the initial comparison on 160 held-out records.

| Model | Test accuracy | Macro precision | Macro recall | Macro F1 | Needs Support recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.7500 | 0.7355 | 0.7491 | 0.7404 | 0.6944 |
| Decision Tree | 0.7000 | 0.6891 | 0.6579 | 0.6628 | 0.4444 |
| Random Forest | 0.7500 | 0.7370 | 0.7325 | 0.7318 | 0.6111 |

## Deployed model

The app uses a tuned support vector machine with a radial basis function kernel. Repeated stratified cross-validation on the original 640 training records compared 78 configurations. The deployed pipeline uses `C=1.0`, `gamma=0.05`, and a class weight of `1.5` for Needs Support versus `1.0` for each other category. Feature scaling is saved with the classifier in the Joblib file.

Both finalists were scored on the same fresh cohort of 3,000 fictional records, including 591 Needs Support cases. The tuned model flagged 18 more of those students and generated 24 more false support flags.

| Model | Accuracy | Macro F1 | Needs Support precision | Needs Support recall | True / false support flags |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original Logistic Regression | 72.33% | 0.7152 | 73.25% | 62.10% | 367 / 134 |
| Tuned support vector machine | 71.93% | 0.7135 | 70.90% | 65.14% | 385 / 158 |

The tuned pipeline prioritizes identifying more students who may need support, with a small reduction in precision and overall accuracy. The cohorts use the same simulation assumptions, including a cap of 25 weekly study hours. The app explains this limit for entries above 25. A mentor should use the estimate to guide a check-in and consider the student's circumstances before making decisions.

## Project files

- `app.py` contains the Streamlit form and prediction display.
- `student_performance.ipynb` generates and validates the data, compares the models, and saves the selected pipeline.
- `student_performance.csv` contains the fictional dataset.
- `student_performance_model.joblib` contains the fitted scaler and tuned classifier.
- `requirements.txt` pins the runtime dependencies.

## Community Cloud configuration

Use `main` as the branch, `app.py` as the entry point, and Python 3.13 in Advanced settings. The app needs no secrets. See the [Streamlit Community Cloud deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy).
