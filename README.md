<a id="top"></a>

🌐 **Idioma / Language / Langue:** [🇪🇸 Español](#es) · [🇬🇧 English](#en) · [🇫🇷 Français](#fr)

---

<a id="es"></a>

# 🇪🇸 ✈️ Predicción de Satisfacción de Pasajeros de Aerolínea (ML + Streamlit)

Proyecto de **clasificación binaria** de extremo a extremo (*end-to-end*) sobre `103.904` encuestas de pasajeros de aerolínea: desde el Análisis Exploratorio de Datos (**EDA**) con optimización de memoria, hasta el modelado supervisado con **overfitting < 5 %**, aplicación web en **Streamlit** con **IA prescriptiva (recomendador contrafactual)**, base de datos **SQLite**, **tests unitarios** y contenedor **Docker**.

- 🔗 **Repositorio GitHub:** https://github.com/ramongomz-wq/satisfaccion-aerolinea
- 🌐 **App desplegada (Streamlit Cloud):** https://satisfaccion-aerolinea-ray.streamlit.app/
- 📋 **Enunciado y rúbrica del proyecto:** [docs/enunciado_proyecto.md](docs/enunciado_proyecto.md) *(propuesta original del ejercicio y niveles evaluados)*
- 📄 **Informe técnico del modelo:** [docs/informe_tecnico.md](docs/informe_tecnico.md) *(métricas completas, ROC, matriz de confusión, Feature Importance y análisis de errores)*
- 📊 **Presentación para negocio (PPTX):** [docs/presentacion_negocio.pptx](docs/presentacion_negocio.pptx) *(8 diapositivas ejecutivas con gráficos reales y notas del orador)*
- 📓 **Diario de aprendizaje técnico:** [docs/log_aprendizaje.md](docs/log_aprendizaje.md) *(bitácora en español con los conceptos, comandos y aprendizajes consolidados durante el desarrollo; versión en inglés en [docs/learning_log.md](docs/learning_log.md))*

---

## 🏆 Resultados clave del modelo ganador

| Métrica | Valor (`Test = 20.781` pasajeros) |
|---|---:|
| **Modelo ganador** | `HistGradientBoostingClassifier` (`5-Fold CV` + `RandomizedSearchCV`) |
| **Accuracy Test** | **`96,48 %`** *(Baseline `LogisticRegression`: `87,66 %`)* |
| **F1-Score Test** | **`95,88 %`** *(`5-Fold CV`: `95,85 %`)* |
| **ROC-AUC Test** | **`0,9956`** |
| **Overfitting (`Train - Test`)** | **`1,13 pp`** *(requisito del proyecto: `< 5 %`)* ✅ |
| **Detección de insatisfechos (Recall clase `0`)** | **`97,96 %`** |

> 📄 El análisis técnico detallado (comparativa de modelos, matriz de confusión, curva ROC, `Feature Importance` y análisis de errores) está en [docs/informe_tecnico.md](docs/informe_tecnico.md).

---

## 💼 Hallazgos del EDA y recomendaciones estratégicas para la aerolínea

> **Conclusión ejecutiva:** el cuello de botella de satisfacción no está en la puntualidad ni en el trato del personal —que en `Business` ya rinde muy bien—, sino en palancas más rápidas y rentables: **ecosistema digital, personalización del entretenimiento y gastronomía en `Eco Plus`**.

### Datos clave que respaldan el diagnóstico (`103.904` pasajeros)

| Clase | Nº Clientes | % del Total | % Insatisfechos | % Fieles (`Loyal`) | % Insatisfechos (entre `Loyal`) | Retraso medio llegada |
|---|---:|---:|---:|---:|---:|---:|
| **`Eco`** | 46.745 | 45,0 % | **81,4 %** | 76,7 % | **80,0 %** | 15,74 min |
| **`Eco Plus`** | 7.494 | 7,2 % | **75,4 %** | **90,5 %** | **73,6 %** | 16,19 min |
| **`Business`** | 49.665 | 47,8 % | **30,6 %** *(69,4 % sat.)* | 85,2 % | **25,4 %** | 14,64 min |

- **Mismo retraso, distinta satisfacción:** el retraso medio en llegada apenas varía entre cabinas (`14,64`–`16,19 min`), pero la insatisfacción pasa del **`30,6 %`** en `Business` al **`81,4 %`** en `Eco`. Incluso en el Top 10 de mayores retrasos (**`12` a `26` horas**, entre `1.093` vuelos > 3 h y `129` > 6 h), **5 de 10 pasajeros salieron satisfechos** (4 en `Business`).
- **Optimización técnica del EDA:** imputación validada de los `310` nulos (`< 0,3 %`) de `Arrival Delay` con `Departure Delay` (`r = 0,97`, mediana de diferencia `1,00 min`, 75 % ≤ `7 min`) y *downcasting* de tipos (`25,49 MB → 4,76 MB`, **`-81,3 %` de RAM**).

### 5 recomendaciones concretas para la aerolínea

1. **Prioridad digital (mayor ROI en todo el avión):** mejorar **`Online boarding`** (factor #1 global, `r = 0,50`, nota actual `3,25 / 5`) y **`Inflight wifi service`** (peor valoración actual `2,73 / 5`, factor #1 en `Eco` `0,47` y `Eco Plus` `0,50`, y #2 en `Feature Importance` del modelo con `0,159`). Además, un mejor WiFi potencia **indirectamente** el entretenimiento al permitir a cada pasajero usar sus propios dispositivos personales sin instalar pantallas en vuelos cortos.
2. **Hiper-personalización del entretenimiento (`Inflight entertainment`):** hoy cumple de forma correcta (`3,36 / 5`), pero su alto impacto (`0,40` global; `0,51` en `Business`; `0,33` en `Eco Plus`) permite diferenciarse con un **algoritmo recomendador de contenidos** (apoyado en encuestas y segmentación por edad, clase y tipo de viaje) integrado en el *check-in* online: al conocerse el asiento asignado, la pantalla recibe al cliente con *"Hemos pensado en ti, aquí tienes tus contenidos elegidos"*.
3. **Monetización y fidelización en `Eco Plus` (*upselling* + puntos):** `Eco Plus` reúne el mayor porcentaje de clientes fieles (**`90,5 %` `Loyal`**, `6.779` pasajeros) con un **`73,6 %` de insatisfacción**, y valora la comida (`Food and drink = 0,25`) incluso más que `Business` (`0,23`). Propuesta: ofrecer durante el **check-in online** un **suplemento opcional** —o **cortesía mediante programa de puntos** para clientes fieles— para acceder al menú de `Business` (con previsión de catering), junto con mejoras en **limpieza** (`0,26`, mucho más rentable aquí que ampliar el espacio para piernas, `0,07`).
4. **Mantener el trato VIP exclusivo en `Business`:** el **`69,4 %`** de satisfacción (`74,6 %` entre clientes `Loyal`) indica que el trato de empleados y servicios prioritarios (`On-board service` `0,44`, `Inflight service` y `Baggage handling` `0,38`, `Checkin` `0,34`) funcionan correctamente; mantener esa exclusividad en `Business` protege su valor diferencial **sin penalizar a `Eco` ni `Eco Plus`** (donde estas variables apenas correlacionan, `~0,00–0,07`).
5. **Eficiencia operativa en vuelos retrasados (ahorro de combustible):** horarios (`-0,07` a `+0,02`), puerta de embarque (`~0,00`) y retrasos (`Arrival Delay = -0,06`, `delay_diff = -0,03`) tienen un impacto mínimo en las 3 clases (y ni aparecen en el Top 12 del modelo), y el tiempo en vuelo ya es muy estable (`mediana |Arrival - Departure| = 1 min`, 75 % ≤ `7 min`). Por tanto, **no compensa forzar a los pilotos a recortar tiempo en el aire** quemando combustible extra; la inversión rinde mucho más en servicio digital y cabina.

---

## 🗂️ Estructura del repositorio

```text
satisfaccion-aerolinea/
├── .streamlit/
│   └── config.toml                # Tema corporativo (modo claro y modo oscuro)
├── data/
│   └── airline_passenger_satisfaction.csv
├── docs/
│   ├── enunciado_proyecto.md      # Enunciado original y rúbrica del ejercicio
│   ├── informe_tecnico.md         # Informe técnico completo de rendimiento
│   ├── presentacion_negocio.pptx  # Presentación ejecutiva (8 diapositivas + gráficos)
│   ├── log_aprendizaje.md         # Diario de aprendizaje técnico (español)
│   ├── learning_log.md            # Diario de aprendizaje técnico (inglés)
│   └── imagenes/                  # Gráficos exportados de EDA y modelado
├── models/
│   └── modelo_satisfaccion.joblib # Pipeline ganador listo para inferencia
├── notebooks/
│   ├── 01_eda.ipynb               # EDA: downcasting (-81,3 % RAM), correlaciones por clase y matriz de prioridad
│   └── 02_modelado.ipynb          # Pipeline, Baseline vs. Ensembles, 5-Fold, tuning, ROC, errores
├── src/
│   ├── preprocess.py              # Limpieza, downcasting y ColumnTransformer (DRY)
│   ├── train.py                   # Entrenamiento reproducible + reentrenamiento con feedback
│   ├── predict.py                 # Inferencia, recomendador contrafactual y persistencia SQLite
│   └── app.py                     # App web Streamlit (4 pestañas)
├── tests/
│   └── test_modelo.py             # Tests unitarios (preprocesamiento, predicción y métricas mínimas)
├── Dockerfile                     # Contenedor reproducible de la aplicación
└── requirements.txt               # Dependencias del proyecto
```

---

## 🖥️ Funcionalidades de la aplicación (`src/app.py`)
1. **✈️ Predictor y Feedback:** formulario en español con los 22 atributos del pasajero, predicción binaria con probabilidad, botón de reinicio y registro de feedback en **SQLite** (`data/predicciones.db`).
2. **💡 Recomendador (IA Prescriptiva):** calcula automáticamente el **plan mínimo de mejoras** (análisis contrafactual) necesario para convertir a un cliente *Insatisfecho* en *Satisfecho* y grafica el impacto individual de cada servicio.
3. **🎛️ Simulador *"Qué pasaría si..."*:** permite mover los 10 servicios ordenados por importancia real (*Muy determinante*, *Determinante*, *No determinante*) y comparar en vivo la probabilidad *Antes vs. Después*.
4. **🔄 Actualización de datos (SQLite):** KPIs en tiempo real, tabla editable con desplegable directo de feedback (`Pendiente` / `Satisfecho` / `Insatisfecho`), exportación a CSV y botón de **reentrenamiento seguro** (*quality gate*: `Accuracy ≥ 95 %` y `Overfitting < 5 %`).

---

## 🚀 Cómo ejecutar en local, Docker y tests

```bash
# En local (Linux / WSL2)
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.train        # (Opcional) Reentrena el modelo desde cero (~2 s)
streamlit run src/app.py   # Lanza la app en http://localhost:8501

# Con Docker
docker build -t satisfaccion-aerolinea .
docker run -p 8501:8501 satisfaccion-aerolinea

# Tests unitarios
pytest -v
```

---

## 👥 Metodología y organización del trabajo (GitFlow)
El desarrollo se ha organizado simulando un **equipo de dos ingenieros** trabajando en paralelo sobre GitHub con ramas de funcionalidad (*feature branches*), revisión y fusión mediante **Pull Requests** hacia `main`:
- **`Ray (Xiquilin)`** — *Lead Engineer:* estructura base del repositorio, configuración del entorno y revisión/aprobación de PRs hacia `main`.
- **`Ramon_G@Katana`** — *ML & App Engineer (remoto):* EDA completo (`katana/eda-correlacion`), modelado y optimización (`katana/modelado-inicial`), arquitectura `src/` + Streamlit + SQLite (`katana/app-streamlit`) y documentación/Docker/tests (`katana/docs-docker-tests`).

## ✅ Niveles de entrega cubiertos
- **🟢 Nivel Esencial:** EDA completo con matriz de correlación/histogramas, modelo funcional, **overfitting < 5 % (`1,13 pp`)**, app Streamlit e informe técnico completo (`Accuracy`, `Precision`, `Recall`, `F1`, `ROC`, matriz de confusión, `Feature Importance`, análisis de errores).
- **🟡 Nivel Medio:** Ensembles (`RandomForest`, `HistGradientBoosting`), Validación Cruzada (`StratifiedKFold`, 5 folds), ajuste de hiperparámetros (`RandomizedSearchCV`), recogida de feedback con métricas en tiempo real e ingestión/reentrenamiento con datos nuevos.
- **🟠 Nivel Avanzado:** Base de datos SQL (`SQLite`), versión dockerizada (`Dockerfile`), tests unitarios (`pytest`) y despliegue en nube.

[⬆️ Volver arriba](#top)

---
---

<a id="en"></a>

# 🇬🇧 ✈️ Airline Passenger Satisfaction Prediction (ML + Streamlit)

End-to-end **binary classification** project built on `103,904` airline passenger surveys: from Exploratory Data Analysis (**EDA**) with memory optimization (`-81.3%` RAM), to supervised ML modeling with **overfitting < 5%**, deployed in a corporate **Streamlit** web app featuring **Prescriptive AI (counterfactual recommender)**, **SQLite** persistence, **unit tests**, and **Docker**.

- 🔗 **GitHub Repository:** https://github.com/ramongomz-wq/satisfaccion-aerolinea
- 🌐 **Live App (Streamlit Cloud):** https://satisfaccion-aerolinea-ray.streamlit.app/
- 📋 **Project Brief & Rubric:** [docs/enunciado_proyecto.md](docs/enunciado_proyecto.md)
- 📄 **Full Technical Report:** [docs/informe_tecnico.md](docs/informe_tecnico.md)
- 📊 **Business Presentation (PPTX):** [docs/presentacion_negocio.pptx](docs/presentacion_negocio.pptx) *(8 executive slides with real notebook charts & speaker notes)*
- 📓 **Technical Learning Log:** [docs/learning_log.md](docs/learning_log.md) *(Spanish version: [docs/log_aprendizaje.md](docs/log_aprendizaje.md))*

## 🏆 Winning Model Results (`Test = 20,781` unseen passengers)

| Metric | Score |
|---|---:|
| **Winning Model** | `HistGradientBoostingClassifier` (`5-Fold CV` + `RandomizedSearchCV`) |
| **Test Accuracy** | **`96.48%`** *(Baseline `LogisticRegression`: `87.66%`)* |
| **Test F1-Score** | **`95.88%`** *(`5-Fold CV`: `95.85%`)* |
| **Test ROC-AUC** | **`0.9956`** |
| **Overfitting (`Train - Test`)** | **`1.13 pp`** *(project requirement: `< 5%`)* ✅ |
| **Dissatisfied Detection (Class `0` Recall)** | **`97.96%`** *(only `240` False Positives)* |

## 💼 Key EDA Findings & Strategic Recommendations

> **Executive takeaway:** The main bottleneck in passenger satisfaction is neither flight delays nor cabin crew service (which already performs strongly in `Business`), but faster, higher-ROI levers: **digital experience, personalized inflight entertainment, and `Eco Plus` catering**.

| Cabin Class | Passengers | % of Total | % Dissatisfied | % Loyal | % Dissatisfied (Loyal) | Mean Arrival Delay |
|---|---:|---:|---:|---:|---:|---:|
| **`Eco`** | 46,745 | 45.0% | **81.4%** | 76.7% | **80.0%** | 15.74 min |
| **`Eco Plus`** | 7,494 | 7.2% | **75.4%** | **90.5%** | **73.6%** | 16.19 min |
| **`Business`** | 49,665 | 47.8% | **30.6%** *(69.4% sat.)* | 85.2% | **25.4%** | 14.64 min |

- **Data engineering & EDA highlights:** `310` missing values (`<0.3%`) in `Arrival Delay` imputed with `Departure Delay` (`r = 0.97`, median `|diff| = 1.00 min`, 75% ≤ `7 min`); dtype downcasting reduced RAM by **`81.3%`** (`25.49 MB → 4.76 MB`). Even among the Top 10 most delayed flights (`12–26 hours`, out of `1,093` flights > 3h and `129` > 6h), **5 out of 10 passengers reported being satisfied** (4 in `Business`).
- **5 Actionable Business Proposals:**
  1. **Digital First (highest ROI across all cabins):** Upgrade **`Online boarding`** (#1 global driver, `r = 0.50`, current rating `3.25/5`) and **`Inflight wifi service`** (lowest rating `2.73/5`, #1 driver in `Eco` `0.47` and `Eco Plus` `0.50`, #2 in model `Feature Importance` at `0.159`). Stronger WiFi also *indirectly* boosts entertainment via passengers' personal devices without installing seatback screens on short-haul aircraft.
  2. **Personalized Inflight Entertainment:** Currently rated decently (`3.36/5`) with high impact (`0.40` overall; `0.51` in `Business`; `0.33` in `Eco Plus`). Deploy a **content recommendation algorithm** (powered by surveys and age/class/travel segmentation) integrated into online check-in so seat screens greet passengers with personalized picks.
  3. **`Eco Plus` Upselling & Loyalty Points:** `Eco Plus` holds the highest loyalty share (**`90.5%` Loyal**) yet suffers **`73.6%` dissatisfaction**, rating `Food and drink` (`0.25`) even higher than `Business` (`0.23`). Offer an **online check-in add-on** (or loyalty points perk) granting access to the `Business` menu, alongside improved **cleanliness** (`0.26` vs. `Leg room` `0.07`).
  4. **Protect Exclusive VIP Service in `Business`:** `69.4%` satisfaction (`74.6%` among Loyal) confirms crew service and priority handling (`On-board service` `0.44`, `Inflight service` & `Baggage handling` `0.38`) work well; keeping VIP exclusivity in `Business` does not hurt `Eco`/`Eco Plus` (where those correlations are `~0.00–0.07`).
  5. **Operational & Fuel Efficiency on Delayed Flights:** Delays (`-0.06`), schedule convenience, and gate location (`~0.00`) have minimal impact and flight times are already stable (`median |Arrival - Departure| = 1 min`, `delay_diff = -0.03`). Burning extra fuel to shave minutes mid-flight does not improve satisfaction.

## 🖥️ Streamlit App, Quickstart & Team Workflow
- **4 interactive tabs (`src/app.py`):** *Predictor & Feedback* (SQLite) · *Prescriptive Recommender* (counterfactual minimum action plan) · *What-If Simulator* (10 features ranked by real model importance) · *Data Update* (inline editable SQLite table, CSV export & quality-gated model retraining requiring `Accuracy ≥ 95%` and `Overfitting < 5%`).
- **Quickstart:** `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt && streamlit run src/app.py` (or `docker build -t satisfaccion-aerolinea . && docker run -p 8501:8501 satisfaccion-aerolinea`; tests: `pytest -v`).
- **Simulated 2-Engineer GitFlow:** `Ray (Xiquilin)` (Lead Engineer, repo setup & PR reviews) + `Ramon_G@Katana` (Remote ML & App Engineer, feature branches & PRs).
- **Delivered Tiers:** 🟢 Essential · 🟡 Intermediate · 🟠 Advanced (SQLite, Docker, `pytest` unit tests & cloud deployment).

[⬆️ Back to top](#top)

---
---

<a id="fr"></a>

# 🇫🇷 ✈️ Prédiction de la Satisfaction des Passagers Aériens (ML + Streamlit)

Projet complet (*end-to-end*) de **classification binaire** sur `103 904` enquêtes de passagers aériens : de l'Analyse Exploratoire des Données (**EDA**) avec optimisation mémoire (`-81,3 %` de RAM), jusqu'à la modélisation supervisée avec **surapprentissage (overfitting) < 5 %**, déployée dans une application web **Streamlit** incluant **IA prescriptive (recommandeur contrefactuel)**, base de données **SQLite**, **tests unitaires** et **Docker**.

- 🔗 **Dépôt GitHub :** https://github.com/ramongomz-wq/satisfaccion-aerolinea
- 🌐 **Application déployée (Streamlit Cloud) :** https://satisfaccion-aerolinea-ray.streamlit.app/
- 📋 **Énoncé et grille d'évaluation :** [docs/enunciado_proyecto.md](docs/enunciado_proyecto.md)
- 📄 **Rapport technique complet :** [docs/informe_tecnico.md](docs/informe_tecnico.md)
- 📊 **Présentation métier (PPTX) :** [docs/presentacion_negocio.pptx](docs/presentacion_negocio.pptx) *(8 diapositives avec graphiques réels et notes d'orateur)*
- 📓 **Journal d'apprentissage technique :** [docs/log_aprendizaje.md](docs/log_aprendizaje.md) *(version anglaise : [docs/learning_log.md](docs/learning_log.md))*

## 🏆 Résultats clés du modèle gagnant (`Test = 20 781` passagers inédits)

| Métrique | Valeur |
|---|---:|
| **Modèle gagnant** | `HistGradientBoostingClassifier` (`5-Fold CV` + `RandomizedSearchCV`) |
| **Accuracy (Test)** | **`96,48 %`** *(Baseline `LogisticRegression` : `87,66 %`)* |
| **F1-Score (Test)** | **`95,88 %`** *(`5-Fold CV` : `95,85 %`)* |
| **ROC-AUC (Test)** | **`0,9956`** |
| **Overfitting (`Train - Test`)** | **`1,13 pp`** *(exigence du projet : `< 5 %`)* ✅ |
| **Détection des insatisfaits (Rappel classe `0`)** | **`97,96 %`** *(seulement `240` Faux Positifs)* |

## 💼 Enseignements clés de l'EDA et recommandations stratégiques

> **Conclusion exécutive :** le principal frein à la satisfaction ne vient ni des retards ni de l'accueil du personnel (déjà très performant en `Business`), mais de leviers plus rapides et rentables : **expérience numérique, personnalisation du divertissement et restauration en `Eco Plus`**.

| Classe | Passagers | % du total | % Insatisfaits | % Fidèles (`Loyal`) | % Insatisfaits (`Loyal`) | Retard moyen à l'arrivée |
|---|---:|---:|---:|---:|---:|---:|
| **`Eco`** | 46 745 | 45,0 % | **81,4 %** | 76,7 % | **80,0 %** | 15,74 min |
| **`Eco Plus`** | 7 494 | 7,2 % | **75,4 %** | **90,5 %** | **73,6 %** | 16,19 min |
| **`Business`** | 49 665 | 47,8 % | **30,6 %** *(69,4 % sat.)* | 85,2 % | **25,4 %** | 14,64 min |

- **Qualité des données et ingénierie :** `310` valeurs manquantes (`< 0,3 %`) sur `Arrival Delay` imputées par `Departure Delay` (`r = 0,97`, médiane `|diff| = 1,00 min`, 75 % ≤ `7 min`) ; réduction de la RAM de **`81,3 %`** par *downcasting* (`25,49 Mo → 4,76 Mo`). Même dans le Top 10 des plus grands retards (`12` à `26` heures, sur `1 093` vols > 3 h et `129` > 6 h), **5 passagers sur 10 se déclarent satisfaits** (4 en `Business`).
- **5 recommandations concrètes pour la compagnie :**
  1. **Priorité numérique (meilleur ROI sur tout l'avion) :** améliorer **`Online boarding`** (levier n°1 global, `r = 0,50`, note `3,25/5`) et **`Inflight wifi service`** (pire note actuelle `2,73/5`, levier n°1 en `Eco` `0,47` et `Eco Plus` `0,50`, n°2 en `Feature Importance` à `0,159`). Un meilleur WiFi améliore aussi *indirectement* le divertissement via les appareils personnels sans installer d'écrans sur les court-courriers.
  2. **Hyper-personnalisation du divertissement (`Inflight entertainment`) :** déjà correct (`3,36/5`) mais à très fort impact (`0,40` global ; `0,51` en `Business` ; `0,33` en `Eco Plus`). Déployer un **algorithme de recommandation de contenus** (via enquêtes et segmentation âge/classe/voyage) dès l'enregistrement en ligne afin d'accueillir chaque passager sur son écran de siège avec ses choix personnalisés.
  3. **Monétisation et fidélisation en `Eco Plus` (*upselling* + points) :** `Eco Plus` concentre le plus fort taux de clients fidèles (**`90,5 %` `Loyal`**) mais **`73,6 %` d'insatisfaits**, et valorise la restauration (`Food and drink = 0,25`) encore plus que `Business` (`0,23`). Proposer lors du **check-in en ligne** un **supplément optionnel** (ou avantage fidélité en points) donnant accès au menu `Business`, ainsi qu'une amélioration de la **propreté** (`0,26`, plus rentable ici que l'espace jambes `0,07`).
  4. **Préserver l'exclusivité VIP en `Business` :** `69,4 %` de satisfaction (`74,6 %` chez les fidèles) confirment l'excellence du service équipage et bagages (`0,34–0,44`) ; maintenir cette exclusivité en `Business` renforce sa valeur sans pénaliser `Eco` ni `Eco Plus` (corrélations `~0,00–0,07`).
  5. **Efficacité opérationnelle et économie de carburant :** horaires, porte d'embarquement (`~0,00`) et retards (`-0,06`, `delay_diff = -0,03`) ont un impact marginal et le temps de vol est déjà stable (`médiane |Arrival - Departure| = 1 min`). Inutile de surconsommer du carburant en vol pour tenter de rattraper quelques minutes de retard.

## 🖥️ Application Streamlit, lancement et méthodologie
- **4 onglets interactifs (`src/app.py`) :** *Prédicteur & Feedback* (SQLite) · *Recommandeur prescriptif* (plan contrefactuel minimal) · *Simulateur What-If* (10 facteurs classés par importance réelle) · *Mise à jour des données* (tableau SQLite éditable, export CSV et réentraînement sécurisé soumis au seuil `Accuracy ≥ 95 %` et `Overfitting < 5 %`).
- **Lancement :** `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt && streamlit run src/app.py` (ou `docker build -t satisfaccion-aerolinea . && docker run -p 8501:8501 satisfaccion-aerolinea` ; tests : `pytest -v`).
- **Organisation GitFlow simulée à 2 ingénieurs :** `Ray (Xiquilin)` (*Lead Engineer*, structure & revue de PRs) + `Ramon_G@Katana` (*ML & App Engineer* à distance, branches dédiées & PRs).
- **Niveaux couverts :** 🟢 Essentiel · 🟡 Intermédiaire · 🟠 Avancé (SQLite, Docker, tests unitaires `pytest` et déploiement cloud).

[⬆️ Haut de page](#top)
