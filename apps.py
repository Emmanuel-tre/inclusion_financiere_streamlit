import streamlit as st
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report

st.title("Financial_inclusion")


#   Chargement du dataset local

DATA_PATH = "Financial_inclusion_dataset.csv"

try:
    df = pd.read_csv(DATA_PATH)
    st.success(f"Dataset chargé : {DATA_PATH}")
    st.dataframe(df.head())
except Exception as e:
    st.error(f"Erreur lors du chargement : {e}")
    st.stop()

# Nettoyage du dataset 
df = df.drop_duplicates()
# Supprimer colonne unique
df = df.drop(columns=["uniqueid"])

# Cible en 0/1
df["bank_account"] = df["bank_account"].map({"Yes": 1, "No": 0})

# Séparer X et y
y = df["bank_account"]
X = df.drop("bank_account", axis=1)


# Colonnes

numeric_features = ["year", "household_size", "age_of_respondent"]

categorical_features = [
    "country",
    "location_type",
    "cellphone_access",
    "gender_of_respondent",
    "relationship_with_head",
    "marital_status",
    "education_level",
    "job_type"
]

# Préprocessing

preprocess = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)

# 4. Pipeline

model = Pipeline([
    ("preprocess", preprocess),
    ("model", RandomForestClassifier())
])


# Train/Test Split



X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)


# Training

st.subheader("Entraînement du modèle")

model.fit(X_train, y_train)

st.success("Modèle entraîné !")


#  Performance

st.subheader("Performance du modèle")

pred = model.predict(X_test)
acc = accuracy_score(y_test, pred)

st.write(f"### Accuracy : **{acc:.4f}**")
st.code(classification_report(y_test, pred))


# Interface de prédiction

st.subheader("Prédiction d'un nouveau client")

user_inputs = {}

# Séparer les types de colonnes
numeric_cols = X.select_dtypes(include=['int64', 'float64']).columns
categorical_cols = X.select_dtypes(exclude=['int64', 'float64']).columns

for col in X.columns:

    # CHAMPS NUMÉRIQUES
    if col in numeric_cols:
        default_value = float(df[col].median())
        user_inputs[col] = st.number_input(
            f"{col}",
            value=default_value
        )

    # CHAMPS CATÉGORIELS AVEC SELECTBOX
    else:
        categories = sorted(df[col].unique())
        default_cat = df[col].mode()[0]

        user_inputs[col] = st.selectbox(
            f"{col}",
            options=categories,
            index=categories.index(default_cat)
        )

# BOUTON DE PREDICTION
if st.button("Prédire"):
    user_df = pd.DataFrame([user_inputs])

    # Le modèle Pipeline gère tout : encoding + normalisation
    pred_user = model.predict(user_df)[0]

    if pred_user == 1:
        st.error("Ce profil est susceptible de posséder un compte bancaire.")
    else:
        st.success("Ce profil est peu susceptible de posséder un compte bancaire.")


