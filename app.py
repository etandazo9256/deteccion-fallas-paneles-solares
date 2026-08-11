"""
App de Streamlit - Deteccion predictiva de fallas en paneles solares
Tarea Clase 10 - Despliegue de modelos - Aprendizaje Automatico
UTM

Carga el pipeline serializado (scaler + SVM optimizado con Grid Search),
recibe los datos del panel mediante widgets interactivos, valida que
coincidan con el formato del modelo, ejecuta la prediccion y presenta
el resultado de forma clara para un usuario final (tecnico de SolarTech).
"""

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Detector de Fallas en Paneles Solares",
    page_icon="☀️",
    layout="centered",
)

# ---------------------------------------------------------------------------
# Carga del modelo (cacheada para no recargar en cada interaccion)
# ---------------------------------------------------------------------------
@st.cache_resource
def cargar_modelo():
    data = joblib.load("modelo_fallas_paneles.pkl")
    return data["modelo"], data["features"], data["rangos"]

try:
    modelo, FEATURES, RANGOS = cargar_modelo()
except FileNotFoundError:
    st.error(
        "No se encontró el archivo 'modelo_fallas_paneles.pkl'. "
        "Ejecuta primero 'entrenar_modelo.py' para generarlo."
    )
    st.stop()

# Metadatos de cada variable: etiqueta, unidad, valor por defecto y ayuda
METADATOS = {
    "voltaje_salida": {
        "label": "Voltaje de salida", "unidad": "V", "default": 30.0,
        "help": "Voltaje que entrega el panel en el momento de la medición.",
    },
    "corriente_salida": {
        "label": "Corriente de salida", "unidad": "A", "default": 5.5,
        "help": "Corriente eléctrica entregada por el panel.",
    },
    "temperatura_panel": {
        "label": "Temperatura del panel", "unidad": "°C", "default": 50.0,
        "help": "Temperatura superficial medida en el panel.",
    },
    "temperatura_ambiente": {
        "label": "Temperatura ambiente", "unidad": "°C", "default": 23.0,
        "help": "Temperatura del aire alrededor del panel.",
    },
    "humedad_relativa": {
        "label": "Humedad relativa", "unidad": "%", "default": 54.0,
        "help": "Porcentaje de humedad relativa del ambiente.",
    },
    "irradiancia_solar": {
        "label": "Irradiancia solar", "unidad": "W/m²", "default": 650.0,
        "help": "Cantidad de radiación solar que recibe el panel.",
    },
    "horas_operacion": {
        "label": "Horas de operación acumuladas", "unidad": "h", "default": 24000,
        "help": "Total de horas que el panel lleva en funcionamiento.",
    },
    "polvo_acumulado": {
        "label": "Polvo acumulado", "unidad": "mg/cm²", "default": 2.5,
        "help": "Nivel de suciedad/polvo acumulado sobre la superficie.",
    },
    "resistencia_aislamiento": {
        "label": "Resistencia de aislamiento", "unidad": "MΩ", "default": 26.0,
        "help": "Resistencia eléctrica del aislamiento del panel.",
    },
    "eficiencia_actual": {
        "label": "Eficiencia actual", "unidad": "%", "default": 16.0,
        "help": "Eficiencia de conversión energética actual del panel.",
    },
}

# ---------------------------------------------------------------------------
# Encabezado
# ---------------------------------------------------------------------------
st.title("☀️ Detector Predictivo de Fallas en Paneles Solares")
st.caption(
    "Ingresa las lecturas de sensores de un panel para estimar la "
    "probabilidad de que presente una falla. Modelo: SVM (kernel RBF) "
    "optimizado con Grid Search."
)
st.divider()

# ---------------------------------------------------------------------------
# Formulario de entrada
# ---------------------------------------------------------------------------
st.subheader("1. Datos del panel")
st.write("Ajusta los valores según la lectura de sensores del panel a evaluar.")

col1, col2 = st.columns(2)
entradas = {}

for i, feat in enumerate(FEATURES):
    meta = METADATOS[feat]
    min_val, max_val = RANGOS[feat]
    columna = col1 if i % 2 == 0 else col2

    # Margen de seguridad sobre el rango observado en el dataset de entrenamiento
    margen = (max_val - min_val) * 0.15
    limite_inf = max(0.0, min_val - margen)
    limite_sup = max_val + margen

    is_int = feat == "horas_operacion"

    with columna:
        entradas[feat] = st.number_input(
            f"{meta['label']} ({meta['unidad']})",
            min_value=float(limite_inf) if not is_int else int(limite_inf),
            max_value=float(limite_sup) if not is_int else int(limite_sup),
            value=meta["default"],
            step=1 if is_int else 0.1,
            help=meta["help"],
        )

st.divider()

# ---------------------------------------------------------------------------
# Validacion + Prediccion
# ---------------------------------------------------------------------------
st.subheader("2. Resultado de la predicción")

if st.button("🔍 Evaluar panel", type="primary", use_container_width=True):

    # --- Validacion: construir el DataFrame EXACTAMENTE con las columnas
    # y el orden que el modelo espera (evita el error clasico de mismatch)
    fila = pd.DataFrame([[entradas[f] for f in FEATURES]], columns=FEATURES)

    # Verificacion adicional de tipos/NaN antes de predecir
    if fila.isnull().any().any():
        st.error("Hay valores faltantes en el formulario. Completa todos los campos.")
        st.stop()

    # --- Prediccion
    prediccion = modelo.predict(fila)[0]
    probabilidad = modelo.predict_proba(fila)[0][1]  # prob. de clase "falla"

    # --- Presentacion de resultados
    if prediccion == 1:
        st.error(f"⚠️ **Panel con riesgo de FALLA** — probabilidad estimada: {probabilidad*100:.1f}%")
        st.markdown(
            "**Recomendación:** programar una inspección técnica del panel "
            "en los próximos días. Un falso negativo aquí implica que un "
            "panel defectuoso siga operando sin revisión."
        )
    else:
        st.success(f"✅ **Panel sin riesgo aparente de falla** — probabilidad de falla: {probabilidad*100:.1f}%")
        st.markdown(
            "**Recomendación:** continuar con el monitoreo habitual, "
            "no se detectan señales de falla inminente según los valores ingresados."
        )

    st.progress(min(max(probabilidad, 0.0), 1.0))

    # Contexto adicional: comparacion contra rangos normales del dataset de entrenamiento
    with st.expander("Ver detalle técnico de la evaluación"):
        st.write(f"**Probabilidad de falla:** {probabilidad:.4f}")
        st.write(f"**Clasificación del modelo:** {'Falla (1)' if prediccion == 1 else 'Sin falla (0)'}")
        st.write("**Valores comparados contra el rango observado en entrenamiento:**")

        detalle = []
        for feat in FEATURES:
            min_v, max_v = RANGOS[feat]
            val = entradas[feat]
            fuera_de_rango = "⚠️ fuera de rango típico" if (val < min_v or val > max_v) else "dentro de rango"
            detalle.append({
                "Variable": METADATOS[feat]["label"],
                "Valor ingresado": val,
                "Rango típico (train)": f"{min_v:.1f} – {max_v:.1f}",
                "Estado": fuera_de_rango,
            })
        st.dataframe(pd.DataFrame(detalle), hide_index=True, use_container_width=True)

else:
    st.info("Completa los datos del panel y presiona **Evaluar panel** para obtener el resultado.")

st.divider()
st.caption(
    "Modelo entrenado con SVM + Grid Search sobre datos históricos de fallas de "
    "paneles solares. Métricas en test: F1 = 0.78, Sensibilidad = 0.88, Precisión = 0.70."
)
