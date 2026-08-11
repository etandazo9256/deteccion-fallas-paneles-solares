# Detector Predictivo de Fallas en Paneles Solares — App Streamlit

Tarea Clase 10 — Despliegue de modelos — Aprendizaje Automático (UTM)

## Qué contiene esta carpeta

- `fallas_paneles_solares.csv` — dataset original (el mismo de la tarea de clase 8)
- `entrenar_modelo.py` — entrena el SVM con Grid Search (misma metodología de tu notebook anterior) y genera el `.pkl`
- `modelo_fallas_paneles.pkl` — modelo ya entrenado y serializado (pipeline: StandardScaler + SVC)
- `app.py` — la aplicación Streamlit
- `requirements.txt` — dependencias

## Cómo correrla en tu PC (VS Code o terminal)

```bash
# 1. Crear entorno (opcional pero recomendado)
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac/Linux

# 2. Instalar dependencias
pip install -r requirements.txt

# 3. (Opcional) volver a entrenar el modelo — no es necesario, el .pkl ya está incluido
python entrenar_modelo.py

# 4. Correr la app
streamlit run app.py
```

Se abrirá automáticamente en tu navegador en `http://localhost:8501`.

## Cómo entregarla / desplegarla (para que el docente la abra sin instalar nada)

La forma más simple y gratuita es **Streamlit Community Cloud**:

1. Sube esta carpeta completa a un repositorio de GitHub (público o privado).
2. Entra a https://share.streamlit.io con tu cuenta de GitHub.
3. Click en "New app", selecciona el repo, la rama y como archivo principal `app.py`.
4. Deploy. En un par de minutos te da un link público (ej: `https://tu-app.streamlit.app`) que puedes poner en la entrega digital.

## Qué hace la app (mapeado a la rúbrica)

- **Modelización y entrenamiento**: reutiliza el pipeline SVM + Grid Search de tu tarea anterior (F1 test = 0.78), serializado en `.pkl`.
- **Cumplimiento funcional**: los inputs se arman como DataFrame con las columnas exactas y en el mismo orden que el modelo espera, evitando el error típico de mismatch de features.
- **Usabilidad**: formulario con `number_input` por variable, ayuda contextual (`help`) y valores por defecto realistas, sin necesidad de leer documentación.
- **Presentación de resultados**: no solo muestra 0/1, sino la probabilidad de falla, una recomendación en lenguaje natural, barra de progreso visual y una tabla comparando cada valor ingresado contra el rango típico observado en entrenamiento.
