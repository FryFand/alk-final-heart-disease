"""app.py - our final project website: Heart disease - how many mistakes can we accept?

Run it on your computer with:   streamlit run app.py
The six sections are the six parts of our 10-minute presentation - from top to bottom.
"""
import json
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats
from sklearn.metrics import roc_auc_score


from tools import (CATEGORICAL, LABELS, NUMERIC, TARGET, choose_threshold, cleaning_summary, load_data, make_features, read_raw,
                   split, threshold_report, train_models)


warnings.filterwarnings("ignore", category=UserWarning)        # sklearn: "X has feature names" on one-row inputs
st.set_page_config(page_title="Heart disease - how many mistakes can we accept?", page_icon="🫀", layout="wide")
HERE = Path(__file__).resolve().parent
COLORS = {"no": "#4C9F70", "yes": "#C8553D"}                      # healthy = green, sick = red - the same on every chart
BEST = "Logistic regression (GridSearchCV)"
MIN_RECALL = 0.9                                                 # our rule: find at least 9 of 10 sick patients


@st.cache_data                          # read and clean the data ONCE, not on every click
def get_data():
    return load_data()


@st.cache_resource                      # train the models ONCE (classes 9+10)
def get_models(data):
    X_train, X_test, y_train, y_test = split(data)
    models = train_models(X_train, y_train)
    threshold = choose_threshold(models[BEST].best_estimator_, X_train, y_train, min_recall=MIN_RECALL)
    return models, threshold, X_train, X_test, y_train, y_test


data = get_data()
models, our_threshold, X_train, X_test, y_train, y_test = get_models(data)
best = models[BEST]
p_test = best.predict_proba(X_test)[:, 1]

st.title("🫀 Heart disease: how many mistakes can we accept?")
st.caption("Final project · Introduction to Python and Machine Learning · Kozminski University · Team: Maksym, Szymon, Maciej")
st.warning("This is a school project, **not medical advice**. Do not use it to decide anything about your health.")
st.video(str(HERE / "assets" / "film.mp4"))                         # our two-minute film about the project

# ---------------------------------------------------------------- 1. the question
st.header("1️⃣ Our question")
st.markdown(f"""
A model helps doctors decide whether a patient has heart disease. **Which mistakes does it make, and where should we set
the threshold?**

The two mistakes are not equally bad:
- 🔴 **a missed sick patient** (*false negative*): they go home without treatment;
- 🟡 **an unnecessary further test** (*false positive*): it costs time and money, but harms nobody.

**Our hypothesis** (in the [README](https://github.com/FryFand/alk-final-heart-disease/blob/main/README.md), written on
13.12.2026 before we looked at the data): sick patients have a lower maximum heart rate and more ST depression; a logistic
regression is right for 80–85% of the patients; SVM and an MLP are not clearly better; to miss fewer than 1 in 10 sick
patients we must lower the threshold to about 0.3.
""")

# ---------------------------------------------------------------- 2. the data

st.header("2️⃣ Our data")
raw = read_raw()
cleaning = cleaning_summary()

st.markdown(f"""
**Source:** the *Heart Disease (Cleveland)* dataset, UCI Machine Learning Repository: the file `processed.cleveland.data`
with **{len(raw)} patients** of the Cleveland Clinic (1988) and its description file `heart-disease.names`.
This is what the raw file looks like: **no column names**, **`?`** for a missing value, **numbers** for categories.
""")
st.dataframe(raw[raw.eq("?").any(axis=1)], hide_index=True)
st.markdown(f"""
**What `load_data()` in `tools.py` does:**
1. adds the 14 column names from the description file;
2. reads `?` as a missing value: **{cleaning["missing_ca"]} patients have no `ca`, {cleaning["missing_thal"]} have no `thal`**. We remove incomplete rows instead of inventing values;
3. checks impossible values (blood pressure, cholesterol, heart rate > 0; age 18–100): there are none;
4. turns the numbers into readable categories, e.g. chest pain `4` → *asymptomatic*, `thal` `7` → *reversible defect*;
5. makes the target: `num` 0 = **no** disease, 1–4 = **yes** (the file has 4 levels of severity; we only ask yes/no).

**Result: {len(data)} patients, {(data[TARGET] == 'yes').sum()} sick ({(data[TARGET] == 'yes').mean():.0%})** – a balanced
data set. The clean table is also saved as `data/heart_clean.csv`.
""")

st.subheader("Data cleaning summary")

cleaning_table = pd.DataFrame({
    "Step": ["Original data", "Removed rows", "Clean data"],
    "Patients": [
        cleaning["original"],
        cleaning["removed"],
        cleaning["clean"],
    ],
})

st.dataframe(cleaning_table, hide_index=True)
st.caption(f"Duplicate rows in original data: {raw.duplicated().sum()}")
with st.expander("The clean table"):
    st.dataframe(data, hide_index=True)


# ---------------------------------------------------------------- 3. what the data shows
st.header("3️⃣ What the data shows")
def chance(p):
  """p-value in plain words."""
  return "less than 1 time in 1,000" if p < 0.001 else f"about {p * 1000:.0f} times in 1,000"
summary = data.groupby(TARGET)[NUMERIC].agg(["mean", "median", "std"]).T.round(1)
summary.columns = ["healthy (no)", "sick (yes)"]
st.dataframe(summary)
with st.expander("ℹ️ What is a p-value? (in plain words)"):
    st.markdown("""
Imagine that the disease has **nothing to do** with a measurement. Even then, healthy and sick patients would not have
exactly the same numbers: some difference always appears **by luck**, just because of which patients happened to come
to the hospital.

The **p-value** answers one question: *if there were no real connection, how often would luck alone give a difference
at least this big?*

- **p = 0.30** → 30 times in 100. Luck explains it easily, so we **do not** trust the difference.
- **p = 0.01** → 1 time in 100. Luck is an unlikely explanation, so we say the difference is **real**.
- Our rule: **p < 0.05** (less than 5 times in 100) counts as a real difference.

The p-value does **not** say how big or how important the difference is. It only says how hard it is to explain it by luck.
""")

left, right = st.columns(2)
with left:
    column = st.selectbox("Choose a measurement", NUMERIC, index=NUMERIC.index("thalach"),
                          format_func=lambda c: LABELS[c])           # the chart changes with this widget
    fig, ax = plt.subplots(figsize=(6, 3.8))
    groups = [data[data[TARGET] == g][column] for g in ["no", "yes"]]
    box = ax.boxplot(groups, patch_artist=True, widths=0.5)
    ax.set_xticks([1, 2], ["healthy", "sick"])
    for patch, g in zip(box["boxes"], ["no", "yes"]):
        patch.set_facecolor(COLORS[g])
    ax.set(ylabel=LABELS[column], title=f"{LABELS[column].capitalize()}: healthy vs sick")
    st.pyplot(fig)
    plt.close(fig)
    test = stats.ttest_ind(groups[1], groups[0])
    st.markdown(f"""
**How to read the chart:** each box holds the middle half of the patients, the line inside is the median (the patient
in the middle), the whiskers show the usual range and the dots are unusual patients. **The less the two boxes overlap,
the more the groups differ.**

**t-test.** H₀: the mean *{LABELS[column]}* is the same for healthy and sick patients.
Means: healthy **{groups[0].mean():.1f}**, sick **{groups[1].mean():.1f}** · p-value = **{test.pvalue:.2g}**.
In plain words: if there were no real difference, luck would give a gap this big {chance(test.pvalue)} →
{"**we reject H₀**: the difference is too big to be chance." if test.pvalue < 0.05 else "we **cannot** reject H₀: the difference could be chance."}
""")
with right:
    category = st.selectbox("Choose a category", CATEGORICAL, index=CATEGORICAL.index("cp"))
    table = pd.crosstab(data[category], data[TARGET])
    share = table.div(table.sum(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=(6, 3.8))
    share.plot(kind="barh", stacked=True, color=[COLORS["no"], COLORS["yes"]], ax=ax)
    ax.set(xlabel="share of patients", ylabel=category, title=f"Share of sick patients by {category}")
    ax.legend(["healthy", "sick"], loc="lower right")
    st.pyplot(fig)
    plt.close(fig)
    chi2 = stats.chi2_contingency(table)
    top = share["yes"].idxmax()
    st.markdown(f"""
**How to read the chart:** each bar is one group of patients, and the red part is the share of sick patients in that
group. **If the red parts are very different from bar to bar, this category is connected to the disease.** Here the
highest share of sick patients is in the group *{top}*: **{share.loc[top, "yes"]:.0%}**.

**Chi-square test.** H₀: `{category}` and the disease are independent. p-value = **{chi2.pvalue:.2g}**.
In plain words: if there were no connection, luck would give differences this big {chance(chi2.pvalue)} →
{"**they are connected**." if chi2.pvalue < 0.05 else "we see **no connection**."}
""")

fig, ax = plt.subplots(figsize=(12, 3.4))
for g in ["no", "yes"]:
    part = data[data[TARGET] == g]
    ax.scatter(part["age"], part["thalach"], color=COLORS[g], alpha=0.7, label="sick" if g == "yes" else "healthy")
ax.set(xlabel="age (years)", ylabel="maximum heart rate", title="Older patients reach a lower maximum heart rate - and sick ones even lower")
ax.legend()
st.pyplot(fig)
plt.close(fig)
st.markdown("""
**How to read the chart:** each dot is one patient. The dots go **down from left to right**: older people reach a lower
maximum heart rate, healthy or not. But at the same age, the **red dots (sick) are mostly below the green ones
(healthy)**. So a low maximum heart rate is a warning sign, and it is not only because sick patients tend to be older.
""")

all_tests = []
for c in NUMERIC:
    all_tests.append((c, "t-test", stats.ttest_ind(data[data.sick == 1][c], data[data.sick == 0][c]).pvalue))
for c in CATEGORICAL:
    all_tests.append((c, "chi-square", stats.chi2_contingency(pd.crosstab(data[c], data[TARGET])).pvalue))
tests = pd.DataFrame(all_tests, columns=["column", "test", "p-value"]).sort_values("p-value")
MEANING = {**LABELS, "sex": "sex", "cp": "type of chest pain", "fbs": "fasting blood sugar above 120 mg/dl",
           "restecg": "result of the resting ECG", "exang": "chest pain during the exercise test",
           "slope": "slope of the ST segment in the exercise test", "thal": "thallium scan of the heart"}
tests.insert(1, "what it is", tests["column"].map(MEANING))      # the short names of the file, in plain words
tests["significant (p < 0.05)"] = tests["p-value"] < 0.05
tests["still significant (p < 0.05/13)"] = tests["p-value"] < 0.05 / len(tests)
with st.expander(f"All {len(tests)} tests at once - and why some could be 'significant' by chance"):
    st.dataframe(tests.style.format({"p-value": "{:.2g}"}), hide_index=True)
    st.markdown(f"""
With 13 tests and p < 0.05, about **1 in 20 tests is "significant" by pure chance** even if nothing is going on.
A strict fix (Bonferroni): demand p < 0.05 / 13 ≈ 0.004. **{tests['still significant (p < 0.05/13)'].sum()} of 13** columns
pass even that. Only **cholesterol** and **fasting blood sugar** show no clear difference, which surprised us.
""")

# ---------------------------------------------------------------- 4. our model
st.header("4️⃣ Our model")
st.markdown(f"""
**Split:** {len(X_train)} patients to train, **{len(X_test)} to test** (25%, `random_state=0`, `stratify` = the same share
of sick patients in both parts). The {X_train.shape[1]} inputs: 6 numbers + 0/1 columns for the categories (`pd.get_dummies`).
**Baseline:** always say "healthy", the most common answer. It is right {(y_test == 0).mean():.0%} of the time and finds **0**
sick patients.
""")
rows = []
for name, model in models.items():
    p = model.predict_proba(X_test)[:, 1]
    r = threshold_report(y_test, p, 0.5)
    rows.append({"model": name, "accuracy": r["accuracy"], "recall (sick found)": r["recall"],
                 "precision": r["precision"], "ROC AUC": roc_auc_score(y_test, p)})
results = pd.DataFrame(rows).set_index("model")
st.dataframe(results.style.format("{:.1%}", na_rep="—", subset=["accuracy", "recall (sick found)", "precision"])
             .format("{:.3f}", subset=["ROC AUC"]))
st.markdown(f"""
- **Scaling matters for SVM:** without `StandardScaler` it drops from {results.loc['SVM, with scaling', 'accuracy']:.0%} to
  **{results.loc['SVM, no scaling', 'accuracy']:.0%}**. Cholesterol (~250) and blood pressure (~130) would dominate the
  distances, while `oldpeak` (0–6) would hardly count. The logistic regression is almost unaffected.
- **Our choice:** logistic regression. It is as good as SVM and the MLP, and we can **explain** it: every input has one weight.
  GridSearchCV (5-fold) picked the regularisation **C = {best.best_params_['logisticregression__C']}**.
- **Metric:** at threshold 0.5 it finds **{results.loc[BEST, 'recall (sick found)']:.0%}** of the sick patients. It sends
  {threshold_report(y_test, p_test, 0.5)['fn']} of {int(y_test.sum())} sick test patients home. That is the number the
  threshold has to fix.
""")

st.subheader("🎚️ The threshold: which mistake do we accept?")
threshold = st.slider("Say 'sick' when the probability is at least ...", 0.05, 0.95, 0.5, 0.05)
r = threshold_report(y_test, p_test, threshold)
left, right = st.columns([1, 1.2])
with left:
    matrix = pd.DataFrame([[r["tn"], r["fp"]], [r["fn"], r["tp"]]],
                          index=["really healthy", "really sick"], columns=["model: healthy", "model: sick"])
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    ax.imshow([[0, 1], [2, 0]], cmap=plt.matplotlib.colors.ListedColormap(["#E8F4EC", "#FCEBC2", "#F6C6BC"]))
    for (i, j), value in np.ndenumerate(matrix.values):
        ax.text(j, i, value, ha="center", va="center", fontsize=22, weight="bold")
    ax.set_xticks([0, 1], matrix.columns)
    ax.set_yticks([0, 1], matrix.index)
    ax.set_title(f"Confusion matrix, threshold {threshold:.2f} ({len(y_test)} test patients)")
    st.pyplot(fig)
    plt.close(fig)
with right:
    c1, c2, c3 = st.columns(3)
    c1.metric("🔴 Missed sick patients", r["fn"], f"of {int(y_test.sum())} sick", delta_color="off")
    c2.metric("🟡 Unnecessary tests", r["fp"], f"of {int((y_test == 0).sum())} healthy", delta_color="off")
    c3.metric("Accuracy", f"{r['accuracy']:.0%}")
    c1.metric("Recall", f"{r['recall']:.0%}", help="of the sick patients, how many we find")
    c2.metric("Precision", f"{r['precision']:.0%}", help="of the patients we call sick, how many are sick")
    c3.metric("Specificity", f"{r['specificity']:.0%}", help="of the healthy patients, how many we call healthy")
    curve = pd.DataFrame([{"threshold": t, **threshold_report(y_test, p_test, t)} for t in np.arange(0.05, 0.96, 0.05)])
    fig, ax = plt.subplots(figsize=(6, 2.8))
    ax.plot(curve["threshold"], curve["recall"], "o-", color=COLORS["yes"], label="recall (sick found)")
    ax.plot(curve["threshold"], curve["precision"], "s-", color="#3D5A80", label="precision")
    ax.axvline(threshold, color="gray", linestyle="--")
    ax.set(xlabel="threshold", ylabel="share", title="Lower threshold: more sick found, more false alarms", ylim=(0, 1.05))
    ax.legend(loc="lower left")
    st.pyplot(fig)
    plt.close(fig)

ours = threshold_report(y_test, p_test, our_threshold)
st.success(f"""
**Our recommendation: threshold {our_threshold:.2f}.** We chose it on the **training** patients only (5-fold
`cross_val_predict`): it is the highest threshold that still finds at least {MIN_RECALL:.0%} of the sick. On the test
patients it finds **{ours['tp']} of {int(y_test.sum())} sick ({ours['recall']:.0%})** and misses {ours['fn']}. The price:
**{ours['fp']} of {int((y_test == 0).sum())} healthy** patients get an unnecessary further test (instead of
{threshold_report(y_test, p_test, 0.5)['fp']} at 0.5). A further test is cheaper than a missed disease, so we accept it.
""")

st.subheader("🧠 Our Keras network (part I)")
results_file = HERE / "results" / "keras_results.json"            # made by keras_part.ipynb on our computer
if results_file.exists():
    keras_results = json.loads(results_file.read_text())
    col1, col2, col3 = st.columns(3)
    col1.metric("Keras network: accuracy", f"{keras_results['keras_score']:.1%}")
    col2.metric(f"{keras_results['sklearn_model']}: accuracy", f"{keras_results['sklearn_score']:.1%}")
    col3.metric(f"Missed sick at threshold {keras_results['threshold']:.2f}",
                f"Keras {keras_results['keras_missed']} · ours {keras_results['sklearn_missed']}")
    st.caption(f"Network: {keras_results['network']} · {keras_results['epochs']} epochs · trained in keras_part.ipynb "
               "(TensorFlow is too big for this free server, so the website only shows the saved results)")
    st.image(str(HERE / "results" / "keras_learning_curve.png"))
    st.markdown(keras_results.get("conclusion", ""))
else:
    st.warning("No Keras results yet: run keras_part.ipynb. It saves results/keras_results.json and the learning curve.")

# ---------------------------------------------------------------- 5. try it yourself
st.header("5️⃣ Try it yourself")
st.markdown("Change a patient and watch the probability. Everything you do not set is a typical patient (the median / the most common value).")
patient = data.iloc[[0]].copy()                                  # one row with the right columns ...
for c in NUMERIC:
    patient[c] = data[c].median()                                # ... filled with a typical patient
for c in CATEGORICAL:
    patient[c] = data[c].mode()[0]
cols = st.columns(5)
patient["age"] = cols[0].slider("Age", 29, 77, 55)
patient["thalach"] = cols[1].slider("Max heart rate", 70, 205, 150)
patient["oldpeak"] = cols[2].slider("ST depression (oldpeak)", 0.0, 6.2, 0.8, 0.1)
patient["cp"] = cols[3].selectbox("Chest pain", ["typical angina", "atypical angina", "non-anginal pain", "asymptomatic"], 3)
patient["ca"] = cols[4].selectbox("Vessels coloured (ca)", [0, 1, 2, 3], 0)
patient["exang"] = cols[3].radio("Pain during exercise?", ["no", "yes"], horizontal=True)
patient["sex"] = cols[4].radio("Sex", ["male", "female"], horizontal=True)
X_patient = make_features(pd.concat([data, patient]))[0].tail(1)   # the same dummy columns as in training
probability = float(best.predict_proba(X_patient)[0, 1])
c1, c2 = st.columns(2)
c1.metric("Probability of heart disease", f"{probability:.0%}")
if probability >= our_threshold:
    c2.error(f"≥ {our_threshold:.2f}: **send to a further test**")
else:
    c2.success(f"< {our_threshold:.2f}: no further test needed")

weights = pd.Series(best.best_estimator_[-1].coef_[0], index=X_train.columns).sort_values()
with st.expander("Why? The weights of our logistic regression (after scaling: bigger = stronger)"):
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(weights.index, weights.values, color=[COLORS["yes"] if w > 0 else COLORS["no"] for w in weights])
    ax.set(xlabel="weight (red = more likely sick, green = more likely healthy)", title="What pushes the prediction")
    st.pyplot(fig)
    plt.close(fig)

# ---------------------------------------------------------------- 6. is our result real?
st.header("6️⃣ Is our result real?")
st.markdown(f"""
- **Limitations of our data:** 297 patients from **one hospital in 1988**, mostly men ({(data.sex == 'male').mean():.0%}),
  people who were **already sent to a heart test**. The share of sick patients ({(data.sick).mean():.0%}) is far higher than
  in the general population, so the probabilities would be too high for an ordinary patient.
- **Limitations of our model:** only **{len(X_test)} test patients** ({int(y_test.sum())} sick). One patient more or less
  moves the recall by ~3 points. Our threshold is a choice for this data set, not a medical rule.
- **What surprised us:** cholesterol hardly matters here (p = {tests.set_index('column').loc['chol', 'p-value']:.2f}).
  And to find 9 of 10 sick patients we had to go down to **{our_threshold:.2f}**, lower than the 0.3 we guessed.
- **What the AI got wrong (and how we noticed):** the AI first let GridSearchCV pick C by ROC AUC and got C = 0.01. That
  model squeezes every probability towards the middle: no test patient got below 13% or above 89%. With such squeezed
  numbers our threshold would mean something else. We printed the lowest and highest probability, saw the problem, and
  switched GridSearchCV to **log loss** (it rewards honest probabilities). It picked C = 0.1, and the probabilities now
  go from 2% to 99%.
- **With more time we would:** test the model on the other 3 hospitals in the UCI data (Hungary, Switzerland, Long Beach)
  to see whether it works outside Cleveland.
""")
