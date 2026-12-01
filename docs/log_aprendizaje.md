# Diario de Aprendizaje y Chuleta Técnica (`log_aprendizaje.md`)

> **¿Qué es este documento?** Es la bitácora viva de todo lo que he ido aprendiendo, resolviendo y consolidando mientras construía este proyecto paso a paso (versión en español de [`learning_log.md`](learning_log.md)).  
> **¿Qué encontrarás aquí?** Comandos reales de Git, WSL2, entornos virtuales, optimización de memoria en `pandas`, conceptos clave de Machine Learning (`scikit-learn`), análisis contrafactual, `SQLite` y `Docker`, explicados de forma práctica y directa al grano.

---

## Editor y WSL (Windows Subsystem for Linux)

### Cómo reabrir un proyecto rápidamente
- **Atajo dentro de VS Code:** pulsa `Ctrl+R` (**Abrir reciente**) y elige `satisfaccion-aerolinea [WSL: ...]`.
- **Desde el menú:** `File` → `Open Recent`.
- **Desde una terminal Ubuntu (WSL):**
  ```bash
  cd ~/satisfaccion-aerolinea
  code .
  ```
- **Consejo:** elige siempre la entrada con **`[WSL: ...]`** para abrir dentro de Linux y evitar la lentitud del sistema de archivos de Windows.

### Extensiones en Windows vs. WSL
- Abrir una carpeta en **WSL** no borra tus extensiones de Windows: se mantienen en `LOCAL - INSTALLED`.
- Las **extensiones de interfaz** (temas, iconos) funcionan automáticamente.
- Las **extensiones de espacio de trabajo** (Python, Jupyter, GitLens, linters) deben instalarse una vez dentro de **WSL**:
  1. Abre Extensiones (`Ctrl+Shift+X`).
  2. Pulsa **"Install in WSL"** en las que necesites bajo `LOCAL - INSTALLED`, o usa `Ctrl+Shift+P` → **`Install Local Extensions`**.
- **Comprobar qué extensiones tienes instaladas en WSL (desde terminal):** ejecuta `code --list-extensions` (`--list-extensions` imprime todos los IDs instalados en tu entorno WSL sin abrir ventana).

### Terminal Ubuntu dentro de WSL
- Con el proyecto abierto en WSL, **`bash` YA es tu terminal Ubuntu Linux**.
- Pulsa **`+`** / **`bash`** o `Ctrl+Shift+ñ` (teclado español) para abrir una terminal directamente en la carpeta del proyecto.

### Ganar espacio en pantalla y recuperar paneles en VS Code
- **Mostrar/ocultar barra lateral izquierda (Explorador):** `Ctrl+B`.
- **Mostrar/ocultar panel inferior (Terminal):** `Ctrl+J` *(o `Ctrl+ñ`)* — **oculta** la terminal manteniéndola viva en segundo plano (el icono de papelera 🗑️ sí la mata).
- **Recuperar tu terminal oculta desde el menú:** `View → Terminal` (no `Terminal → New Terminal`, que abre una sesión nueva).
- **Mostrar/ocultar barra lateral derecha:** `Ctrl+Alt+B`.
- **Ir al Explorador o restaurar paneles descolocados:** `Ctrl+Shift+E` abre el Explorador; `Ctrl+Shift+P` → **`View: Reset View Locations`** devuelve todos los paneles a su posición de fábrica.
- **Modo Zen (sin distracciones):** `Ctrl+K`, sueltas, y `Z` *(pulsa `Esc` dos veces para salir)*.

### Detalle en `bash`: error `event not found` con `!`
- Dentro de **comillas dobles (`"..."`)**, `bash` interactivo interpreta `!` como atajo de historial (`bash: !: event not found`).
- Dentro de **comillas simples (`'...'`)**, todo es literal. Si tu comando lleva `!`, usa comillas simples fuera (`'...'`) y dobles dentro (`"..."`).

---

## Trabajo en 2 Portátiles y Flujo en Equipo (Git y GitHub)

### Rutina diaria al cambiar de ordenador
1. **Antes de empezar:** baja los últimos cambios de GitHub:
   ```bash
   git pull
   ```
2. **Al terminar:** añade, haz commit y sube tus cambios:
   ```bash
   git status
   git add .
   git commit -m "Descripción clara del cambio"
   git push
   ```

### `origin` vs. `main` (¡no confundir!)
- **`origin`** = el **repositorio remoto en GitHub** (el *dónde*, la "central").
- **`main`** (y `katana/...`, `xiquilin/...`) = **ramas** (líneas de trabajo paralelas).
- Tu local es el **almacén** (`add` mete en la caja, `commit` precinta con etiqueta); `push` envía las cajas a la central y `pull` baja lo nuevo de la central.

### Simulación de 2 ingenieros (Autor + Ramas + Pull Requests)
- **Configurar autor distinto en el segundo portátil** (una sola vez dentro del repo):
  ```bash
  git config user.name "Ramon_G@Katana"
  ```
  *(Comprueba el autor activo con `git config user.name`.)*
- **Ciclo limpio de rama de funcionalidad (*feature branch*) + Pull Request:**
  1. Partir de `main` actualizado: `git switch main && git pull`
  2. Crear rama nueva: `git switch -c katana/nombre-tarea` (`-c` = `--create`)
  3. Guardar y subir rama: `git add ...`, `git commit -m "..."` (`-m` = `--message`), `git push -u origin katana/nombre-tarea` (`-u` = `--set-upstream`)
  4. En **GitHub**, abrir **Pull Request**, revisar el *diff*, hacer **Merge** y borrar la rama.
  5. En local, actualizar y limpiar: `git switch main && git pull && git branch -d katana/nombre-tarea` (`-d` = `--delete`).

---

## Python y Ciencia de Datos

### Entorno virtual aislado (`.venv`) y `requirements.txt`
Cada proyecto tiene su propio `.venv` (ignorado en `.gitignore`) para evitar conflictos de versiones entre proyectos:
- **Prerrequisito en Ubuntu/WSL (si falla `ensurepip`):**
  ```bash
  sudo apt update && sudo apt install -y python3.12-venv
  ```
- **Crear, activar e instalar paquetes:**
  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  pip install -r requirements.txt
  ```
  *(Flags: `-y` = `--yes`, `-m` = `--module`, `-r` = `--requirement`.)*
- **Seleccionar intérprete en VS Code:** `Ctrl+Shift+P` → **`Python: Select Interpreter`** → `./.venv/bin/python`.

### Atajos en Jupyter Notebooks dentro de VS Code
Pulsa **`Esc`** para entrar en *Modo Comando*, y después:
- **`M`** → celda Markdown · **`Y`** → celda de Código
- **`A`** / **`B`** → insertar celda arriba (*Above*) / abajo (*Below*)
- **`DD`** → borrar celda seleccionada · **`Shift+Enter`** → ejecutar y bajar
- **`L`** → mostrar/ocultar números de línea dentro de las celdas

### Trucos prácticos de Pandas para EDA
- Ver todos los nombres de columnas completos: `df.columns.tolist()`
- Mostrar todas las columnas sin puntos suspensivos: `pd.set_option("display.max_columns", None)`
- Limitar decimales al imprimir: `pd.set_option("display.float_format", "{:.2f}".format)`
- Ver solo columnas con valores nulos: `df.isna().sum()[df.isna().sum() > 0]`

### Cómo leer un Boxplot (*diagrama de caja y bigotes*)
Divide los valores ordenados en **4 cuartos (25 % cada uno)**:
- **Caja (IQR):** el **50 % central** (borde inferior = Q1 25 %, superior = Q3 75 %).
- **Línea interior:** la **Mediana (50 %)** (inmune a extremos).
- **Bigotes:** rango típico normal; lo que cae fuera son **outliers** (ocultos con `showfliers=False`).

### Optimización de memoria (*downcasting*)
- **Medir RAM en MB:** `df.memory_usage(deep=True).sum() / 1024**2`
- **Enteros (`int64` → `int8` / `int16`):** `df[cols] = df[cols].astype("int8")` (`-128..127`, ideal para notas `0–5` y edad) o `.astype("int16")` (`-32.768..32.767`, distancias y retrasos) — ahorra hasta un 87,5 %.
- **Decimales (`float64` → `float32`):** mitad de RAM sin pérdida útil para ML.
- **Texto repetitivo (`str` → `category`):** `df[cols] = df[cols].astype("category")` — guarda cada etiqueta única una vez + códigos de 1 byte (en este proyecto redujo la RAM un **81,3 %**, de `25,49 MB` a `4,76 MB`).
- **Para datasets masivos:** descartar columnas inútiles al leer (`usecols`), operaciones vectorizadas en vez de bucles `for`, y formato **Parquet** en vez de CSV.

### Multicolinealidad
- **Qué es:** dos columnas de entrada que cuentan casi lo mismo (ej. `Departure Delay` vs. `Arrival Delay`, `r = 0,97` — como pasar al modelo talla de pie izquierdo y derecho).
- **Por qué vigilarla:** en modelos lineales (`LogisticRegression`) vuelve inestables los coeficientes; en árboles (`RandomForest`, `HistGradientBoosting`) afecta menos a la predicción aunque reparte la importancia.

---

## Machine Learning (`scikit-learn`) y Producción

### División `Train / Test` sin fuga de datos (*data leakage*)
- Ejecutar siempre `train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)` **antes** de escalar o codificar, manteniendo `X_test` guardado bajo llave como examen final.
- `stratify=y` mantiene la misma proporción de clases en `Train` y `Test` (`43,33 %` satisfechos en ambos).

### `ColumnTransformer` + `Pipeline`
- **`OneHotEncoder(handle_unknown="ignore")`:** convierte texto en columnas `0`/`1` para no inventar orden numérico artificial (`2 > 1`).
- **`StandardScaler()`:** iguala escalas numéricas (clave para modelos lineales).
- **`Pipeline([("prep", preprocesador), ("model", modelo)])`:** aprende el preprocesado solo con `X_train` y lo aplica igual automáticamente en `X_test` y en **Streamlit**.

### Familias de modelos de clasificación probadas
- **`LogisticRegression` (Baseline lineal):** rápido y simple, pero limitado a fronteras rectas (`87,66 %` Test).
- **`RandomForestClassifier` (*Bagging*):** muchos árboles independientes votando juntos (`96,03 %` Test).
- **`HistGradientBoostingClassifier` (*Boosting*):** árboles secuenciales donde cada árbol corrige errores del anterior — campeón en tablas (`96,48 %` Test, `ROC-AUC = 0,9956`, `Overfitting = 1,13 pp`).

### Validación Cruzada (`5-Fold`), Hiperparámetros y Evaluación
- **`StratifiedKFold(n_splits=5)`:** divide `X_train` en 5 bloques y hace 5 exámenes rotatorios 80/20 promediando las 5 notas para validar estabilidad sin tocar `X_test`.
- **`RandomizedSearchCV`:** busca los mejores hiperparámetros (`model__param` dentro de un `Pipeline`).
- **Matriz de Confusión (Filas = realidad, Columnas = predicción):** `TN` y `TP` son aciertos; `FP` = "falsa confianza" (el cliente estaba insatisfecho y el modelo no avisó — el error más caro); `FN` = "falsa alarma".
- **Curva ROC y AUC:** `0,50` = azar; cerca de `1,00` (`0,9956`) = separación casi perfecta.
- **Umbral de decisión (*threshold*):** corte en `50 %` por defecto (`predict_proba >= 0.50` → `1`), ajustable según la estrategia de negocio.
- **Análisis contrafactual / IA Prescriptiva:** va más allá de predecir *qué* pasará — calcula los cambios mínimos accionables para transformar un cliente *Insatisfecho* en *Satisfecho*.
- **`Permutation Importance`:** baraja una columna de `X_test` cada vez y mide cuánto cae el `F1` — funciona directo sobre el `Pipeline` con nombres originales.

### Modularización (`src/`), `joblib` y `SQLite`
- **Principio DRY (`src/preprocess.py`):** centralizar limpieza y preprocesado para reutilizarlo en `train.py`, `predict.py`, `app.py` y `tests/`.
- **Ejecutar módulos con `-m` (`--module`):** `python -m src.train` o `python -m src.predict` desde la raíz para que funcionen los imports `from src...`.
- **Guardar/cargar modelos (`joblib`):** `joblib.dump(...)` / `joblib.load(...)` exporta y carga el `Pipeline` en < 1 segundo.
- **Persistencia SQL (`sqlite3`):** integrado en Python sin servidor extra para guardar predicciones, JSON de datos nuevos y feedback real.

---

## Docker (`Dockerfile`)
- **Esquema mental:** `Dockerfile` (receta) → `docker build` cocina la **imagen** (molde) → `docker run` arranca el **contenedor** (app aislada idéntica en cualquier PC o nube).
- **Las 6 instrucciones clave:**
  - `FROM python:3.12-slim` → imagen base Linux ligera con Python 3.12.
  - `WORKDIR /app` → carpeta de trabajo dentro del contenedor.
  - `COPY requirements.txt .` + `RUN pip install --no-cache-dir -r requirements.txt` → instalar dependencias **antes** del código para aprovechar la caché de capas (`--no-cache-dir` reduce tamaño).
  - `COPY . .` → copia el proyecto (acompañado de `.dockerignore` para excluir `.venv/`, `.git/`, `*.db`).
  - `EXPOSE 8501` → puerto de Streamlit.
  - `CMD ["streamlit", "run", "src/app.py", "--server.port=8501", "--server.address=0.0.0.0"]` → comando de arranque (`0.0.0.0` permite acceso desde el navegador fuera del contenedor).
- **Comandos clave:**
  - `docker build -t satisfaccion-aerolinea .` (`-t` = `--tag`, nombra la imagen).
  - `docker run -p 8501:8501 satisfaccion-aerolinea` (`-p` = `--publish`, mapea puerto local `8501` → contenedor `8501`).
