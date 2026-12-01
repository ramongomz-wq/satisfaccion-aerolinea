# Learning Log & Personal Cheat Sheet

> **What is this document?** A living technical journal capturing every command, workflow, and Data Science concept learned hands-on while building this project *(Spanish version available in [`log_aprendizaje.md`](log_aprendizaje.md))*.  
> **What you'll find inside:** Practical shortcuts and explanations for VS Code + WSL2, Git/GitHub team workflows, Pandas memory optimization, `scikit-learn` modeling & evaluation, Prescriptive AI, `SQLite`, and `Docker`.

---

## Editor & WSL

### How to reopen a project quickly
- **Shortcut inside the editor:** Press `Ctrl+R` (**Open Recent**) and pick `satisfaccion-aerolinea [WSL: ...]` from the list.
- **From the menu:** `File` → `Open Recent`.
- **From a WSL terminal:**
  ```bash
  cd ~/proyectos/satisfaccion-aerolinea
  code .
  ```
- **Tip:** When reopening a WSL project, pick the entry that shows **`[WSL: ...]`** so it opens inside Linux instead of through the slow Windows path.

### Windows vs. WSL extensions
- Opening a folder in **WSL** does **not** delete your Windows extensions — they stay installed on Windows (`LOCAL - INSTALLED`).
- **UI extensions** (themes, icons) keep working automatically.
- **Workspace extensions** (Python, Jupyter, Git tools, linters) need to be installed inside **WSL** once per WSL distro:
  1. Open Extensions (`Ctrl+Shift+X`).
  2. Click **"Install in WSL"** on the ones you want under `LOCAL - INSTALLED`, or press `Ctrl+Shift+P` → **`Install Local Extensions`** to install several at once.
- **Check which extensions are installed in WSL (from terminal):** Run `code --list-extensions` (`--list-extensions` prints every extension ID currently installed in your WSL environment without opening a new window).

### Opening your Ubuntu terminal inside WSL
- Once your project is open in WSL, **`bash` IS your Ubuntu Linux terminal** (you won't see a separate "Ubuntu (WSL)" entry because you are already *inside* Ubuntu).
- Click **`+`** / **`bash`**, or press `Ctrl+Shift+ñ` (Spanish keyboard) to open a new Ubuntu terminal directly in your project folder.

### Making more screen space in VS Code (hide/show panels)
- **Toggle Left Sidebar (Explorer):** `Ctrl+B` *(think **B** = Side**b**ar)*.
- **Toggle Bottom Panel (Terminal):** `Ctrl+J` *(or `Ctrl+ñ` on a Spanish keyboard)* — **hides** the panel while keeping your terminal alive in the background (clicking the trash can 🗑️ kills it).
- **Bring back your existing hidden terminal from the menu:** Use **`View → Terminal`** (NOT `Terminal → New Terminal`, which opens a brand-new session!).
- **Toggle Right Sidebar (Secondary Side Bar):** `Ctrl+Alt+B`.
- **Open Explorer / Reset messed-up panels:** Press `Ctrl+Shift+E` to jump to the Explorer, or `Ctrl+Shift+P` → **`View: Reset View Locations`** to restore all VS Code panels to their default sides.
- **Zen Mode (distraction-free view):** Press `Ctrl+K`, release, then `Z` *(press `Esc` twice to exit)*.

### Bash gotcha: `event not found` with `!`
- Inside **double quotes (`"..."`)**, interactive `bash` treats `!` as a special history shortcut (causing `bash: !: event not found`).
- Inside **single quotes (`'...'`)**, `bash` treats everything literally — no special characters expanded. Swap quotes (`'...'` outside, `"..."` inside) whenever your command contains `!`.

---

## Working Across 2 Laptops (Git & Sync)

### Basic routine when switching laptops
1. **Before you start working:** Pull the latest changes from GitHub:
   ```bash
   git pull
   ```
2. **When you finish working:** Stage, commit, and push your changes:
   ```bash
   git status
   git add .
   git commit -m "Describe what you changed"
   git push
   ```

### `origin` vs `main` (don't mix them up!)
- **`origin`** = the **remote repository on GitHub** (the *where* — your repo URL).
- **`main`** (and `xiquilin/setup-env`) = **branches** (different versions/timelines of your code).
- So `git push -u origin xiquilin/setup-env` means: *"upload my `xiquilin/setup-env` branch to GitHub (`origin`)"* — it does **not** touch `main`.

### Keeping environments consistent
- **Virtual environments (`.venv/`):** Never committed to Git (listed in `.gitignore`). Each laptop builds its own from `requirements.txt`.
- **Extensions:** Add project extensions to `.vscode/extensions.json` so the second laptop offers a one-click install, and/or turn on **Settings Sync** (gear icon in bottom-left).

### Simulating 2 teammates (Author names + Branches + Pull Requests)
- **Set a different commit author name on the second computer** (run once inside the repo):
  ```bash
  git config user.name "Ramon_G@Katana"
  ```
  *(Check the active author anytime with `git config user.name`.)*
- **Feature branch + Pull Request (PR) cycle:**
  1. Start from an up-to-date `main`:
     ```bash
     git switch main
     git pull
     ```
  2. Create a new branch for your task (e.g., prefixed with your persona + task):
     ```bash
     git switch -c ray/task-name
     ```
  3. Work, commit, and push the branch to GitHub:
     ```bash
     git add .
     git commit -m "Describe the change"
     git push -u origin ray/task-name
     ```
  4. On **GitHub**, open a **Pull Request** (`ray/task-name` → `main`), review your own diff, and **Merge** it (then delete the merged branch).
  5. Next time you switch computers, run `git switch main && git pull` to grab the merged changes before starting a new branch.
- **Who does what in a Pull Request:**
  - **Coder (Author):** Runs `git push` (uploads branch to GitHub) and **creates the PR** (*"please pull my branch into the base branch"*).
  - **Lead Engineer (Reviewer):** Reviews the diff on GitHub and **merges** it into the target/base branch (`main`, or e.g. `develop`).
  - **Remember:** `push` = upload to GitHub; `pull` = download from GitHub.

---

## Python & Data Science

### Creating and using a virtual environment (`.venv`)
A virtual environment gives this project its own isolated Python + libraries so packages don't clash with other projects.

- **One-time Ubuntu/WSL prerequisite** (if `venv` complains about `ensurepip`):
  ```bash
  sudo apt update && sudo apt install -y python3.12-venv
  ```
- **Create `.venv`** (inside the project folder):
  ```bash
  python3 -m venv .venv
  ```
- **Activate `.venv` in Linux / WSL (`bash`):**
  ```bash
  source .venv/bin/activate
  ```
  *(You'll see `(.venv)` at the start of your prompt. To exit it, run `deactivate`.)*
- **Select it in VS Code:** Press `Ctrl+Shift+P` → **`Python: Select Interpreter`** → pick `./.venv/bin/python` *(so autocomplete, Run, and Jupyter notebooks use `.venv` instead of Ubuntu's global Python)*.
- **One `.venv` per project:** Don't reuse the same `.venv` across different projects — separate environments prevent package version conflicts ("dependency hell"). You can safely delete an old project's `.venv` anytime to save space and rebuild it later from `requirements.txt` (`pip` caches downloads locally so reinstalling is fast).

### Installing project packages (`requirements.txt`)
- **Install everything listed in `requirements.txt`** (with `(.venv)` active):
  ```bash
  pip install -r requirements.txt
  ```
  - `-r` comes from **`--requirement`** — it tells `pip` to read and install all packages listed in the file that follows (`requirements.txt`).
- **Python packages vs. system tools:** Libraries like `pandas` and `streamlit` go in `requirements.txt` (installed with `pip`). System tools like **Docker** are installed at the OS level, not via `pip`.

### Jupyter Notebooks in VS Code (shortcuts)
Press **`Esc`** first to enter *Command Mode* (cursor stops blinking inside the cell), then:
- **`M`** → Change cell to **Markdown** (text/headings)
- **`Y`** → Change cell to **Code** (Python)
- **`A`** / **`B`** → Insert a new cell **A**bove / **B**elow
- **`DD`** (press `D` twice) → Delete the selected cell
- **`Shift+Enter`** → Run the cell and move to the next one
- **`L`** (in Command Mode) → Toggle **L**ine numbers inside notebook cells (or set `notebook.lineNumbers` to `on` in Settings `Ctrl+,` to always show them)
- *(Mouse option: click the **`...`** menu on the top-right of the cell → **Change Cell to Markdown / Code**.)*

### Handy Pandas EDA tricks
- **List all column names (full names, not cut off):** `df.columns.tolist()`
- **Stop pandas from hiding middle columns with `...`:** `pd.set_option("display.max_columns", None)`
- **Limit decimal places globally in pandas outputs (display only):** `pd.set_option("display.float_format", "{:.2f}".format)` *(or `.round(2)` for a single table)*
- **Show only columns that have missing values:** `df.isna().sum()[df.isna().sum() > 0]`

### How to read a Boxplot (*diagrama de caja y bigotes*)
A boxplot slices all values from smallest to largest into **4 quarters (25% each)**:
- **Blue box (IQR):** The **middle 50%** of the data — bottom edge = **Q1 (25%)**, top edge = **Q3 (75%)**.
- **Line inside the box:** The **Median (50%)** — exact middle value.
- **Whiskers (top/bottom T-lines):** The typical min/max range (values outside are **outliers**, hidden when `showfliers=False`).
- **Quick read:** Taller box = more spread/variation; higher box = larger values.

### Optimizing DataFrame memory & processing (*downcasting*)
- **Measure RAM usage (in MB):** `df.memory_usage(deep=True).sum() / 1024**2`
- **Downcast integers (`int64` → `int8` / `int16`):** `df[cols] = df[cols].astype("int8")` (-128..127 for ratings/ages) or `.astype("int16")` (-32,768..32,767 for distances/delays) — cuts memory up to 87.5%.
- **Downcast decimals (`float64` → `float32`):** `df[col] = df[col].astype("float32")` — half the RAM and faster for ML/Keras without losing useful precision.
- **Repeated text (`object`/`str` → `category`):** `df[cols] = df[cols].astype("category")` — stores each unique label once + 1-byte codes underneath (huge savings on columns like `Class`, `Gender`, `satisfaction`).
- **Other big wins on large datasets:** Drop unused columns early (`usecols`), use vectorized ops instead of Python `for` loops, and save/load in **Parquet** instead of CSV (smaller, faster, preserves dtypes).

### Multicollinearity (*multicolinealidad*)
- **What it is:** Two input columns that say almost the same thing (correlation near `1.0`, like `Departure Delay` vs `Arrival Delay` = `0.97` — like giving a model both left-shoe size and right-shoe size).
- **Why care:** Linear models (e.g. Logistic Regression) get confused splitting weight between the "twins", making coefficients unstable; usually keep only one of the pair (trees like Random Forest handle it better, though feature importance still splits between them).

---

## Machine Learning (`scikit-learn`)

### Train / Test split (avoiding *data leakage*)
- Always run `train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)` **before** scaling or encoding so `X_test` stays locked away like a real final exam.
- `stratify=y` keeps the exact same class balance (e.g. `43.33%` satisfied) in both `Train` and `Test`; `random_state=42` makes the split reproducible.

### `ColumnTransformer` + `Pipeline`
- **`OneHotEncoder(handle_unknown="ignore")`:** turns text categories (`Class`, `Gender`, etc.) into `0`/`1` columns so models don't assume fake order (`2 > 1`).
- **`StandardScaler()`:** puts numeric columns on the same scale (important for linear models like `LogisticRegression`).
- **`Pipeline([("prep", preprocesador), ("model", modelo)])`:** bundles preprocessing + model so scaling is learned *only* on `X_train` and re-applied automatically at prediction time (e.g. in Streamlit).

### Main classification model families
- **`LogisticRegression` (linear baseline):** fast, simple, draws a straight decision boundary (good baseline, misses complex interactions).
- **`RandomForestClassifier` (ensemble — *Bagging*):** many independent decision trees voting together; limit `max_depth` and `min_samples_leaf` to curb overfitting.
- **`HistGradientBoostingClassifier` (ensemble — *Boosting*):** sequential trees where each new tree focuses on fixing the previous trees' errors (fast, LightGBM/XGBoost-style, top performer on tabular data).

### Cross-Validation (`5-Fold`) & Hyperparameters (`RandomizedSearchCV`)
- **`StratifiedKFold(n_splits=5)`:** splits `X_train` into 5 equal blocks and runs 5 rotating 80/20 exams, averaging the 5 scores to verify stability (while `X_test` remains untouched).
- **Hyperparameters (`RandomizedSearchCV`):** settings tuned *before* training (`max_iter`, `learning_rate`, `max_depth`, `max_leaf_nodes`, `min_samples_leaf`, `l2_regularization`) — use double underscore `model__param` to target the `"model"` step inside a `Pipeline`.
- **Key metrics:** `Overfitting = Train - Test` (target `< 5%`), `F1` (balance of Precision & Recall), `ROC-AUC` (how well probabilities rank positive vs. negative cases; `0.5` = random, `1.0` = perfect).

### Reading a Confusion Matrix & ROC Curve
- **Confusion Matrix (Rows = `True` reality, Columns = `Predicted` by model):**
  - **TN (top-left) & TP (bottom-right):** correct predictions (the diagonal — the darker/bigger, the better).
  - **FP (top-right, False Positive):** model said *Satisfied*, reality was *Dissatisfied* ("false confidence" — the riskiest business error because you miss an unhappy customer).
  - **FN (bottom-left, False Negative):** model said *Dissatisfied*, reality was *Satisfied* ("false alarm" — cheaper business error).
- **Precision vs. Recall:**
  - **Precision** = of those predicted as positive, how many truly were (`TP / (TP + FP)`).
  - **Recall** = of all real positives, how many did the model catch (`TP / (TP + FN)`).
- **ROC Curve & AUC:** plots *True Positive Rate* (y) vs. *False Positive Rate* (x) across all probability thresholds. Dashed diagonal (`AUC = 0.50`) = coin flip; hugging the top-left corner (`AUC ≈ 1.00`) = near-perfect separation.
- **Decision Threshold (*umbral de corte*):** By default `scikit-learn` predicts class `1` when `predict_proba >= 50%` (`0.50`), and `0` below `50%`. You can raise it (e.g. `65%`) if a business wants to be extra strict before calling a customer "satisfied".
- **Counterfactual Explanations / Prescriptive AI (*análisis contrafactual*):** Goes beyond predicting *what* will happen — tests minimal actionable changes (e.g. raising WiFi or Online boarding from 2 → 5) to tell the business *exactly what to change* to flip an unhappy customer into `Satisfied`.
- **Feature Importance (`permutation_importance`):** shuffles one column of `X_test` at a time and measures how much the model's score drops — big drop = critical feature; works directly on a full `Pipeline` with original column names.

### Modularizing ML code (`src/preprocess.py` & DRY)
- **Why move cleaning from notebooks to `src/preprocess.py`:** Notebooks are for exploration; reusable `.py` modules let `train.py`, `predict.py`, Streamlit, and unit tests all import the **exact same** cleaning rules (`limpiar_dataframe`, `construir_preprocesador`) without copy-pasting (**DRY** = *Don't Repeat Yourself*).
- **Defensive `drop(..., errors="ignore")`:** Safely drops `Unnamed: 0` / `id` if present without crashing when new data from an app/form doesn't include those columns.
- **Run package scripts with `-m` (`--module`):** Use `python -m src.train` or `python -m src.predict` from the project root so Python recognizes `src` as a package and `from src.preprocess import ...` works cleanly.
- **Save & load models (`joblib`):** `joblib.dump(pipeline, "models/modelo_satisfaccion.joblib")` exports the trained `Pipeline` to disk; `joblib.load(...)` reloads it in <1s for predictions in Streamlit.
- **Built-in SQL persistence (`sqlite3`):** Python includes `sqlite3` out of the box (no extra server needed) to store app predictions, raw inputs (JSON) for future retraining, and real user feedback (`CREATE TABLE IF NOT EXISTS`, `INSERT`, `UPDATE`, `pd.read_sql_query`).

---

## Docker (`Dockerfile`)
- **Mental model:** `Dockerfile` = recipe → `docker build` cooks the **image** (mold) → `docker run` starts a **container** (running isolated app, identical on any PC or cloud server).
- **The 6 core instructions:**
  - `FROM python:3.12-slim` → base lightweight Linux + Python 3.12 image.
  - `WORKDIR /app` → sets the working folder inside the container (`mkdir && cd`).
  - `COPY requirements.txt .` + `RUN pip install --no-cache-dir -r requirements.txt` → copy & install dependencies **before** app code so Docker caches this layer when you only edit `.py` files (`--no-cache-dir` keeps image small).
  - `COPY . .` → copies your project into `/app` (pair with `.dockerignore` to exclude `.venv/`, `.git/`, `*.db`).
  - `EXPOSE 8501` → documents the port Streamlit listens on.
  - `CMD ["streamlit", "run", "src/app.py", "--server.port=8501", "--server.address=0.0.0.0"]` → startup command (`0.0.0.0` lets your browser outside the container connect).
- **Build & run commands:**
  - `docker build -t satisfaccion-aerolinea .` (`-t` = `--tag`, names the image; `.` = build context here).
  - `docker run -p 8501:8501 satisfaccion-aerolinea` (`-p` = `--publish`, maps host port `8501` → container port `8501`).
