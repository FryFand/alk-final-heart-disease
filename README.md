# Heart disease – how many mistakes can we accept?

Final project · Introduction to Python and Machine Learning · Kozminski University, 2026/27
Team 3 (topic 14): Maksym, Szymon, Maciej

**Website:** https://heart-disease-team3.streamlit.app

## Our question

A model helps doctors decide whether a patient has heart disease. Which mistakes does it make, and where should we set
the threshold? A **missed sick patient** (false negative) can go home without treatment. An **unnecessary further test**
(false positive) costs time and money but harms nobody. So the two mistakes are not equally bad.

## Our hypothesis (written on 13.12.2026, before we looked at the data)

1. Sick patients have a **lower maximum heart rate** in the exercise test and a **higher ST depression** (`oldpeak`).
   Exercise-induced angina and **asymptomatic** chest pain (type 4) are more common among the sick.
2. A logistic regression will be right for about **80–85%** of the test patients. SVM and an MLP will not be clearly better,
   because 303 patients are too few for a complex model.
3. With the default threshold 0.5, the model will still **miss some sick patients**. To miss fewer than 1 in 10, we expect
   to lower the threshold to about **0.3**. The price is many more false alarms.

## Data plan

- Source: the **Heart Disease (Cleveland)** dataset from the UCI Machine Learning Repository,
  file `processed.cleveland.data` (303 patients, 14 columns), with its description `heart-disease.names`.
  https://archive.ics.uci.edu/dataset/45/heart+disease
- The raw file has **no column names**, uses `?` for missing values and numbers for categories (e.g. chest pain 1–4).
  `tools.py → load_data()` adds the names, turns `?` into missing values, maps the numbers to readable categories and
  makes the target "disease: no (0) / yes (1–4)".
- Raw file: `data/processed.cleveland.data`, clean table: `data/heart_clean.csv`.

## Who does what

| Member | Part | On the website |
|---|---|---|
| Szymon | data and cleaning: `tools.py`, the description file, missing values | 2. Our data |
| Maciej | charts and statistical tests (t-tests, chi-square) | 3. What the data shows |
| Maksym | models (logistic regression, SVM, MLP, GridSearchCV), the threshold, the Keras network | 4. Our model, 5. Try it yourself |
| all three | "Is our result real?", the presentation, the questions | 1. and 6. |

## How to run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

Part I (Keras) runs only on our computers: `keras_part.ipynb` saves the learning curve and the scores to `results/`,
and the website shows them.

**This is a school project, not medical advice.**
