# Modelo de machine learning para optimizar el cambio de calderas en una refinería

Trabajo de grado de la Especialización en Ciencia de Datos y Analítica, Universidad Nacional Abierta y a Distancia (UNAD), 2026.

**Autor:** Manuel David Niño Mojica
**Documento completo:** [Repositorio Institucional UNAD](https://repository.unad.edu.co/handle/10596/84439)

## El problema

En la refinería de Hidrocasanare (Casanare, Colombia), las calderas pirotubulares B801-A y B801-B operan en rotación. La decisión de retirar una para mantenimiento o lavado químico se tomaba con base en la experiencia del personal y en la revisión visual de los reportes de laboratorio, sin un criterio cuantitativo.

Este proyecto convierte esos reportes en una señal diaria, medible y trazable que apoya esa decisión.

## Resultados

| Métrica | Prueba 2025 | Validación con datos no vistos 2026 |
|---|---|---|
| AUC-ROC | 0,81 | 0,86 |
| Recall | 0,89 | 0,96 |
| F1 | 0,77 | 0,77 |

- Alerta de al menos 3 días antes del **83 %** de los cambios de caldera evaluados en 2026, y alguna señal previa en todos.
- El análisis exploratorio reveló una subdosificación crónica de sulfitos y fosfatos, y un pH de alimentación fuera de rango en el 95 % de los días.

## Metodología (CRISP-DM)

1. **Extracción:** procesamiento automatizado de 1.196 reportes PDF de laboratorio (enero 2023 a mayo 2026), con auditoría y corrección de errores de extracción.
2. **Variable objetivo:** Índice de Deterioro Compuesto (IDC) construido con 10 variables fisicoquímicas del agua de alimentación y de purga, según los umbrales del protocolo de laboratorio. Un día es crítico cuando 5 o más variables están fuera de rango.
3. **Características:** 44 variables de tendencia (medias móviles, pendientes y desviaciones en ventanas de 7 y 30 días).
4. **Modelado:** comparación de regresión logística, árbol de decisión, Random Forest y Gradient Boosting, con partición temporal estricta para evitar fuga de información.
5. **Validación retrospectiva:** contra los cambios de caldera que realmente se hicieron en 2026.
6. **Entrega:** aplicación web en Streamlit con semáforo de riesgo por caldera.

## Estructura del repositorio

| Archivo | Descripción |
|---|---|
| `Notebook_1.ipynb` | Extracción de PDFs, limpieza y análisis exploratorio |
| `Notebook_2.ipynb` | Entrenamiento, comparación de modelos y validación 2026 |
| `Notebook_3.ipynb` | Diagnóstico con reportes nuevos sin reentrenar |
| `modelo_random_forest.pkl` | Modelo entrenado |
| `scaler.pkl` | Escalador ajustado con los datos de entrenamiento |
| `medianas_imputacion.json` | Valores de imputación para datos faltantes |
| `feature_cols.json` | Orden de las 44 características del modelo |
| `parametros_modelo.json` | Métricas y constantes del modelo |
| `app_calderas_v2.py` | Aplicación web de diagnóstico en Streamlit |
| `Ejecutar_App_Calderas.bat` | Acceso directo para lanzar la aplicación en Windows |

## Cómo ejecutar la aplicación

```bash
pip install streamlit pandas scikit-learn pdfplumber
streamlit run app_calderas_v2.py


```

La aplicación lee los reportes PDF nuevos, calcula las características y muestra el estado de cada caldera:

- **Controlado:** probabilidad menor de 50 %
- **Alerta:** probabilidad entre 50 % y 75 %
- **Crítico:** probabilidad mayor de 75 %
- **Cambio recomendado:** probabilidad de 65 % o más, 3 días o más en alerta y tendencia ascendente del IDC

## Tecnologías

Python, pandas, scikit-learn, Streamlit, Jupyter Notebook, CRISP-DM.

## Nota sobre los datos

Los reportes de laboratorio y el dataset consolidado no se incluyen por confidencialidad operativa de Hidrocasanare.
