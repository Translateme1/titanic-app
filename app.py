from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Titanic Survival App", page_icon="🚢", layout="wide")

st.title("Titanic Survival App 🚢")
st.write("Explore the Titanic data, then predict whether a passenger **survived**.")
st.markdown("Data: *Titanic - Machine Learning from Disaster* (`train.csv`, Kaggle)")

HERE = Path(__file__).parent

@st.cache_data
def load_data():
    return pd.read_csv(HERE / "data" / "train.csv")


df = load_data()
st.dataframe(df, hide_index=True, height=250)

# the four numeric columns
NUMERIC = ["Age", "Fare", "SibSp", "Parch"]

### SIDEBAR 
with st.sidebar:
    chosen_column = st.selectbox("Numeric column", NUMERIC, index=0)
    pclass_options = sorted(df["Pclass"].unique())
    pclass = st.multiselect("Pclass", pclass_options,
                            default=pclass_options)
    view = df[df["Pclass"].isin(pclass)]
    st.download_button("Download filtered CSV",
                       view.to_csv(index=False),
                       file_name="titanic_filtered.csv",
                       mime="text/csv")

if view.empty:
    st.warning("Select at least one Pclass in the sidebar.")
    st.stop()

col1, col2, col3 = st.columns(3)
col1.metric("Passengers", len(view))
col2.metric("Survival rate", f"{view['Survived'].mean():.0%}")
col3.metric("Missing values", int(view.isna().sum().sum()))


tab_bar, tab_box, tab_predict = st.tabs(
    ["Bar chart", "Box plot", "Predict survival"])

def explain(why, what, so_what):
    st.info(f"**WHY this chart?** {why}\n\n"
            f"**WHAT it shows:** {what}\n\n"
            f"**SO WHAT?** {so_what}")


with tab_bar:
    counts = view["Survived"].value_counts().reset_index()
    counts["Survived"] = counts["Survived"].astype(str)
    st.plotly_chart(px.bar(counts, x="Survived", y="count",
                           text="count", color="Survived"))
    share = view["Survived"].value_counts(normalize=True)
    explain(why="The target (Survived: 0 = no, 1 = yes) is categorical: counts show imbalance.",
            what=f"Class {share.idxmax()} is {share.max():.0%} of rows, "
                 f"class {share.idxmin()} only {share.min():.0%}.",
            so_what="Use a stratified split; report F1 per class.")

with tab_box:
    box_df = view.copy()
    box_df["Survived"] = box_df["Survived"].astype(str)
    st.plotly_chart(px.box(box_df, x="Survived", y=chosen_column,
                           color="Survived", points="all"))
    medians = view.groupby("Survived")[chosen_column].median()
    explain(why="Box plots compare groups and flag outliers.",
            what=", ".join(f"Survived {name}: median {value:.1f}"
                           for name, value in medians.items()),
            so_what="Clear gaps between groups: a useful feature.")



    MODELS = HERE / "models"
if not (MODELS / "titanic.joblib").exists():
    st.error("No model file in models/. Run train_model.py first.")
    st.stop()


@st.cache_resource
def load_model(name):
    return joblib.load(MODELS / name)


titanic_model = load_model("titanic.joblib")

LABELS = {"Age": "Age (years)",
          "SibSp": "Siblings / spouses aboard (count)",
          "Parch": "Parents / children aboard (count)",
          "Fare": "Ticket fare (£)"}
PCLASSES = sorted(df["Pclass"].unique())
SEXES = sorted(df["Sex"].dropna().unique())
EMBARKED = sorted(df["Embarked"].dropna().unique())


def measurement(container, column):
    return container.number_input(LABELS[column], value=None)


def prepare(values, model):
    """Same steps as train_model.py: get_dummies, same columns."""
    X = pd.get_dummies(pd.DataFrame([values]), dtype=int)
    return X.reindex(columns=model.feature_names_in_, fill_value=0)


with tab_predict:
    with st.form("titanic_form"):
        left, right = st.columns(2)
        pclass = left.selectbox(
            "Passenger class (1 = 1st, 2 = 2nd, 3 = 3rd)",
            PCLASSES, index=None)
        sex = right.selectbox("Sex", SEXES, index=None)
        age = measurement(left, "Age")
        fare = measurement(right, "Fare")
        sibsp = measurement(left, "SibSp")
        parch = measurement(right, "Parch")
        embarked = left.selectbox(
            "Port of embarkation (C / Q / S)",
            EMBARKED, index=None)
        submitted = st.form_submit_button("Predict survival")

    values = {"Pclass": pclass, "Sex": sex, "Age": age,
              "SibSp": sibsp, "Parch": parch,
              "Fare": fare, "Embarked": embarked}
    ready = submitted and None not in values.values()
    if submitted and not ready:
        st.error("Please fill in every field.")

    if ready:
        X_new = prepare(values, titanic_model)
        prediction = titanic_model.predict(X_new)[0]
        if prediction == 1:
            st.success("Survived")
        else:
            st.success("Did not survive")


        prob = float(titanic_model.predict_proba(X_new)[0][1])
        st.metric("Chance of survival", f"{prob:.0%}")
        st.write(
            f"The model estimates a **{prob:.0%}** chance of survival "
            "for a passenger with these features."
        )