"""
Entrenamiento y serializacion del modelo de prediccion de fallas en paneles solares.

Reusa la misma metodologia de la Tarea de la clase 8 (Emily Tandazo):
SVM + StandardScaler dentro de un Pipeline, optimizado con GridSearchCV,
que fue el metodo con mejor F1-Score en ese trabajo previo.

Salida: modelo_fallas_paneles.pkl (pipeline completo: scaler + SVC)
"""

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score

np.random.seed(42)

# 1. Cargar datos
df = pd.read_csv("fallas_paneles_solares.csv")

FEATURES = [
    "voltaje_salida",
    "corriente_salida",
    "temperatura_panel",
    "temperatura_ambiente",
    "humedad_relativa",
    "irradiancia_solar",
    "horas_operacion",
    "polvo_acumulado",
    "resistencia_aislamiento",
    "eficiencia_actual",
]
TARGET = "falla"

X = df[FEATURES]
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# 2. Pipeline (mismo enfoque que en la tarea de clase 8)
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("svc", SVC(probability=True, random_state=42)),
])

param_grid = {
    "svc__C": [0.1, 1, 10, 100],
    "svc__gamma": ["scale", 0.01, 0.1, 1],
    "svc__kernel": ["rbf", "poly"],
}

grid_search = GridSearchCV(pipe, param_grid, cv=cv, scoring="f1", n_jobs=-1)
grid_search.fit(X_train, y_train)

mejor_modelo = grid_search.best_estimator_

# 3. Evaluacion rapida en test
y_pred = mejor_modelo.predict(X_test)
print("Mejores hiperparametros:", grid_search.best_params_)
print(f"F1-Score (test):   {f1_score(y_test, y_pred):.4f}")
print(f"Precision (test):  {precision_score(y_test, y_pred):.4f}")
print(f"Sensibilidad(test):{recall_score(y_test, y_pred):.4f}")
print(f"Accuracy (test):   {accuracy_score(y_test, y_pred):.4f}")

# 4. Serializar el pipeline completo (scaler + modelo) para usarlo directo en Streamlit
joblib.dump(
    {
        "modelo": mejor_modelo,
        "features": FEATURES,
        "rangos": {col: (float(df[col].min()), float(df[col].max())) for col in FEATURES},
    },
    "modelo_fallas_paneles.pkl",
)

print("\nModelo guardado en modelo_fallas_paneles.pkl")
