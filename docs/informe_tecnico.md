# Informe Técnico — Modelo de Clasificación de Satisfacción de Pasajeros

> **¿Qué es este documento?** Es el informe técnico completo del rendimiento del modelo de Machine Learning desarrollado para predecir la satisfacción de pasajeros de aerolínea.  
> **¿Qué encontrarás aquí?** Las decisiones tomadas tras el EDA, la comparativa de los 4 modelos probados, los resultados de validación cruzada (`5-Fold`) y ajuste de hiperparámetros, la matriz de confusión, curva ROC, `Feature Importance`, el análisis de errores y la arquitectura de producción.

## 1. Resumen Ejecutivo
Se ha desarrollado una solución completa de **clasificación binaria** para predecir si un pasajero de aerolínea resultará **Satisfecho (`1`)** o **Neutral / Insatisfecho (`0`)** a partir de `103.904` registros históricos y `22` variables predictoras, productivizada en una aplicación web **Streamlit** con **análisis prescriptivo (contrafactual)**, base de datos **SQLite** y reentrenamiento controlado.

- **Modelo ganador:** `HistGradientBoostingClassifier` (ensemble *boosting*) optimizado mediante **Validación Cruzada (`StratifiedKFold`, 5 folds)** y **`RandomizedSearchCV`**.
- **Rendimiento en Test (`20.781` pasajeros nunca vistos):**
  - **Accuracy:** **`96,48 %`** (frente a `87,66 %` del baseline lineal)
  - **F1-Score:** **`95,88 %`** (`5-Fold CV`: `95,85 %`)
  - **ROC-AUC:** **`0,9956`**
  - **Overfitting (`Train - Test`):** **`1,13 pp`** (`97,61 %` vs. `96,48 %`) — ampliamente por debajo del umbral máximo exigido del **`5 %`**.

---

## 2. Preparación de Datos y Decisiones del EDA (`notebooks/01_eda.ipynb`)

| Aspecto | Hallazgo en EDA | Decisión aplicada al pipeline (`src/preprocess.py`) |
|---|---|---|
| **Volumen y balanceo** | `103.904` filas × `25` columnas (`56,67 %` clase `0` vs. `43,33 %` clase `1`). | Clases razonablemente balanceadas; división estratificada (`stratify=y`) sin *undersampling*. |
| **Optimización de RAM (*downcasting*)** | Carga por defecto en `int64`/texto: `25,49 MB`. | Conversión en lectura (`dtype`) a `int8`, `int16` y `category` → **`4,76 MB` (`-81,3 %` de RAM)**. |
| **Valores nulos** | Solo `Arrival Delay in Minutes` presenta nulos (`310` filas, `< 0,3 %`). | Imputación con `Departure Delay in Minutes` validada empíricamente (`r = 0,97`, mediana `|diff| = 1,00 min`, MAE `4,97 min` frente a `15,18 min` con `0`). |
| **Outliers** | `1.093` vuelos > 3 h, `129` > 6 h, máximo `1.584 min` (~26 h). | Verificados como retrasos reales (coherencia salida/llegada); **se conservan**. |
| **Columnas sin valor predictivo** | `Unnamed: 0` e `id` son identificadores arbitrarios. | **Eliminadas** para evitar ruido y *overfitting*. |
| **Preprocesamiento anti-fuga** | `4` variables categóricas + `18` numéricas. | `ColumnTransformer` (`StandardScaler` + `OneHotEncoder(handle_unknown="ignore")`) dentro de un `Pipeline` ajustado **solo sobre `X_train` (80 %)**. |

### Principales hallazgos de negocio del EDA
- **Brecha por cabina:** `Eco` registra ~`81 %` de insatisfacción, `Eco Plus` concentra un **`90,5 %` de clientes fieles (`Loyal`)** con **`73,6 %` de insatisfacción**, y `Business` alcanza ~`70 %` de satisfacción.
- **Palancas diferenciadas:** en `Eco` y `Eco Plus` manda el **ecosistema digital** (`Inflight wifi`: `0,47` / `0,50`, `Online boarding`: `0,32` / `0,35`), más comida (`0,25`) y limpieza (`0,26`) en `Eco Plus`; en `Business` manda el trato del personal y el confort integral (`0,34–0,51`).
- **Bajo impacto de retrasos:** `Arrival Delay` (`-0,06`), `Departure Delay` (`-0,05`) y `delay_diff` (`-0,03`) apenas correlacionan con la satisfacción en ninguna cabina.

---

## 3. Comparativa de Modelos y Optimización (`notebooks/02_modelado.ipynb`)

Todos los modelos se evaluaron sobre la misma partición estratificada (`X_train = 83.123`, `X_test = 20.781`, `random_state=42`):

| Modelo | Familia | Accuracy Train | Accuracy Test | Overfitting (pp) | F1 Test | ROC-AUC Test |
|---|---|---:|---:|---:|---:|---:|
| `LogisticRegression` (Baseline) | Lineal | 87,50 % | 87,66 % | -0,16 | 85,53 % | 0,9281 |
| `RandomForestClassifier` | Ensemble (*Bagging*) | 96,90 % | 96,03 % | 0,88 | 95,37 % | 0,9934 |
| `HistGradientBoostingClassifier` (base) | Ensemble (*Boosting*) | 96,34 % | 96,23 % | 0,11 | 95,58 % | 0,9946 |
| **`HistGradientBoostingClassifier` (optimizado)** | **Ensemble (*Boosting*)** | **97,61 %** | **96,48 %** | **1,13** | **95,88 %** | **0,9956** |

### ¿Por qué el salto de +8,8 puntos frente al Baseline?
`LogisticRegression` aplica relaciones lineales globales; en cambio, los ensembles basados en árboles capturan **interacciones no lineales entre variables** (por ejemplo, que el peso del WiFi o del servicio en cabina cambie según `Class` y `Type of Travel`, tal como reveló el EDA).

### Validación Cruzada (`5-Fold`) y Ajuste de Hiperparámetros (`RandomizedSearchCV`)
- **Validación inicial (5 folds sobre `X_train`):** `F1 = 95,46 % (± 0,23 %)` — confirma gran estabilidad sin depender de un único corte.
- **Búsqueda aleatoria (`12` combinaciones × `5` folds = `60` entrenamientos, optimizando `F1`):** elevó el `5-Fold F1` a **`95,85 %`**.
- **Hiperparámetros óptimos guardados en `src/train.py`:**
  - `max_iter = 150`
  - `learning_rate = 0.05`
  - `max_depth = None`
  - `max_leaf_nodes = 127`
  - `min_samples_leaf = 15`
  - `l2_regularization = 0.0`

---

## 4. Evaluación Detallada del Modelo Ganador (`Test = 20.781` pasajeros)

### 4.1 Métricas por clase y Matriz de Confusión

| Real \ Predicho | Predicho: Neutral / Insatisfecho (`0`) | Predicho: Satisfecho (`1`) | Recall por clase |
|---|---:|---:|---:|
| **Real: Neutral / Insatisfecho (`0`)** | **11.536** (TN) | **240** (FP) | **97,96 %** |
| **Real: Satisfecho (`1`)** | **492** (FN) | **8.513** (TP) | **94,54 %** |
| **Precision por clase** | **95,91 %** | **97,26 %** | **Accuracy: 96,48 %** |

- **Aciertos totales:** `20.049` de `20.781` pasajeros (`96,48 %`).
- **Errores totales:** `732` (`3,52 %`).
- **Lectura de negocio:** el error más costoso para la aerolínea son los **Falsos Positivos (`240` casos = solo el `2,04 %` de los insatisfechos)**, donde el modelo predice erróneamente satisfacción y no se activaría ninguna acción de retención. El modelo detecta al **`97,96 %`** de los pasajeros insatisfechos.
- **Curva ROC (`AUC = 0,9956`):** la curva asciende prácticamente en ángulo recto hacia `(0, 1)`, indicando una separación casi perfecta de probabilidades entre clases.

### 4.2 Explicabilidad: `Feature Importance` (`Permutation Importance` en Test)
Al permutar cada columna en `X_test` y medir la caída media de `F1`:

| Posición | Variable | Caída media de F1 | Categoría |
|---:|---|---:|---|
| 1 | `Type of Travel` | **0,207** | Perfil de viaje |
| 2 | `Inflight wifi service` | **0,159** | Servicio digital (accionable #1) |
| 3 | `Customer Type` | **0,095** | Fidelización (`Loyal` / `disloyal`) |
| 4 | `Online boarding` | **0,042** | Servicio digital (accionable #2) |
| 5 | `Baggage handling` | **0,032** | Operativa |
| 6 | `Checkin service` | **0,030** | Operativa |
| 7 | `Inflight service` | **0,028** | Servicio en cabina |
| 8 | `Seat comfort` | **0,028** | Confort físico |
| 9 | `Class` | **0,019** | Cabina |
| 10 | `Cleanliness` | **0,018** | Confort físico |

> **Coherencia EDA ↔ ML:** ni `Departure Delay` ni `Arrival Delay` aparecen en el Top 12 de importancia del modelo, confirmando que la experiencia digital (`Inflight wifi` y `Online boarding`) y el perfil del pasajero explican la satisfacción mucho mejor que los retrasos.

### 4.3 Análisis de Errores (`732` fallos = `3,52 %`)

| Clase | Falsos Negativos (FN) | Falsos Positivos (FP) | Total errores |
|---|---:|---:|---:|
| `Eco` | **349** | 113 | 462 |
| `Business` | 94 | 115 | 209 |
| `Eco Plus` | 49 | 12 | 61 |

1. **Concentración en `Eco` (`349 FN`):** casi la mitad de todos los errores del modelo ocurren en `Eco` prediciendo `Insatisfecho` en clientes que sí marcaron `Satisfecho`, debido al fuerte sesgo histórico de insatisfacción en esta cabina (~`81 %`).
2. **Ruido humano irreducible en `FP`:** al inspeccionar los Falsos Positivos donde el modelo superaba el `85–96 %` de confianza, aparecen pasajeros `Business` / `Loyal` que calificaron con `4–5` casi todos los servicios y aun así eligieron `0` (`neutral or dissatisfied`, categoría que mezcla respuestas *neutrales* o factores externos no medidos en la encuesta).

---

## 5. Productivización, Persistencia y Monitorización (`src/`)
- **`src/preprocess.py`:** centraliza el *downcasting*, la imputación y el `ColumnTransformer` (principio DRY).
- **`src/train.py`:** reentrena de forma reproducible el modelo ganador (`python -m src.train`) e incluye `reentrenar_con_feedback()` con **control de calidad (*quality gate*)**: solo reemplaza `models/modelo_satisfaccion.joblib` si el nuevo modelo mantiene `Accuracy ≥ 95 %` y `Overfitting < 5 %`.
- **`src/predict.py`:** inferencia individual (`predecir_pasajero`), motor contrafactual de **IA Prescriptiva** (`recomendar_mejoras`) y persistencia en **SQLite** (`data/predicciones.db`).
- **`src/app.py` (Streamlit):** aplicación web de 4 pestañas (*Predictor y Feedback*, *Recomendador*, *Simulador What-if* y *Actualización de datos* con editor inline, exportación CSV y reentrenamiento en 1 clic).

### 5.1 Hallazgo de QA en despliegue y mejora de UX (semántica del valor `0`)
Durante las pruebas funcionales (*QA*) realizadas sobre la aplicación desplegada en Streamlit Cloud (`Simulador What-If`), se detectó un comportamiento contraintuitivo: al desplazar todos los controles de servicio a `0`, la probabilidad predicha de satisfacción pasaba del `1,2 %` al **`64,7 %` (`Satisfecho`)**.

- **Diagnóstico basado en datos:** En la encuesta original, la escala de satisfacción real va de **`1` (muy malo) a `5` (excelente)**, mientras que el **`0` codifica *"No aplicable / servicio no utilizado"* (`N/A`)**, no una puntuación mínima. Al auditar el dataset (`103.904` registros) se confirmó un patrón no monótono muy marcado:
  - `Inflight wifi service = 0` (`3.103` pasajeros): **`99,74 %` satisfechos** (frente a `32,54 %` en nota `1`, `24,87 %` en nota `2` y `99,08 %` en nota `5`).
  - `Online boarding = 0` (`2.428` pasajeros): **`55,64 %` satisfechos** (frente a `13,78 %` en nota `1`).
  - Al ser un modelo basado en árboles (`HistGradientBoostingClassifier`), reprodujo fielmente ese patrón histórico al recibir `0` en la segunda variable más determinante (`WiFi`).
- **Solución aplicada en producto ([`src/app.py`](../src/app.py)):** Se restringió el rango de todos los *sliders* de valoración de las 3 pestañas interactivas (*Predictor*, *Recomendador* y *Simulador*) a **`1–5`**, alineando la interfaz con la semántica real que espera un usuario de negocio y evitando falsos positivos por interpretar `0` como "pésimo". Validado con `AppTest` y la batería de tests unitarios (`pytest -v`: `5 passed`).
