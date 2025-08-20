# ===============================================================
# GA -> Selección de variables -> Regresión múltiple lineal (+ GRÁFICAS)
# ===============================================================

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import MinMaxScaler
import random
import matplotlib.pyplot as plt

# ------------------ Parámetros ------------------
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
random.seed(RANDOM_STATE)

POP_SIZE   = 100
N_GEN      = 10
MUT_RATE   = 0.06
N_SELECTED = 5  # número de predictores seleccionados por GA

# ------------------ Cargar dataset ------------------
df = pd.read_csv("Salary_Dataset_Synthetic.csv")
print("Primeras filas del dataset:")
print(df.head())

# ------------------ Preparar variables ------------------
TARGET = "Salary"
cat_cols = ["Job Title", "Job Role", "EducationLevel"]
num_cols = ["Rating", "YearsExperience"]

# Escalado numéricas
scaler = MinMaxScaler()
df[num_cols] = scaler.fit_transform(df[num_cols])

# One-hot
df_encoded = pd.get_dummies(df, columns=cat_cols, drop_first=True)

# Matrices
X = df_encoded.drop(TARGET, axis=1).values
y = df_encoded[TARGET].values
feature_names = df_encoded.drop(TARGET, axis=1).columns.tolist()
n_features = X.shape[1]

# ------------------ Algoritmo Genético ------------------
r2_history = []

def fitness(individual):
    sel = [i for i in range(n_features) if individual[i]==1]
    if len(sel)==0:
        return -np.inf
    X_sel = X[:, sel]
    try:
        r2 = cross_val_score(LinearRegression(), X_sel, y, cv=3, scoring="r2").mean()
    except:
        r2 = -np.inf
    return r2

def generate_chromosome():
    ch = np.zeros(n_features, dtype=int)
    idx = random.sample(range(n_features), N_SELECTED)
    ch[idx] = 1
    return ch.tolist()

def crossover(p1, p2):
    point = random.randint(1, n_features-2)
    child = p1[:point]+p2[point:]
    return child

def mutate(ch):
    out = ch[:]
    for i in range(n_features):
        if random.random()<MUT_RATE:
            out[i] = 1 - out[i]
    return out

def tournament_selection(pop, fits, k=3):
    idxs = random.sample(range(len(pop)), k)
    best = max(idxs, key=lambda i: fits[i])
    return pop[best]

def run_ga():
    pop = [generate_chromosome() for _ in range(POP_SIZE)]
    best_ch, best_fit = None, -np.inf
    for gen in range(N_GEN):
        fits = [fitness(ind) for ind in pop]
        elite = pop[int(np.argmax(fits))]
        new_pop = [elite]
        while len(new_pop)<POP_SIZE:
            p1 = tournament_selection(pop, fits)
            p2 = tournament_selection(pop, fits)
            child = mutate(crossover(p1, p2))
            new_pop.append(child)
        pop = new_pop
        for ind in pop:
            f = fitness(ind)
            if f>best_fit:
                best_fit, best_ch = f, ind
        r2_history.append(best_fit)
        print(f"Generación {gen+1} | Mejor R² CV=3: {best_fit:.4f}")
    return best_ch, best_fit

# ------------------ Ejecutar GA ------------------
best_chrom, best_fit = run_ga()
selected_idx = [i for i,b in enumerate(best_chrom) if b==1]
selected_features = [feature_names[i] for i in selected_idx]

print("\nVariables seleccionadas por GA:")
print(selected_features)

# ------------------ Regresión múltiple final ------------------
X_sel = X[:, selected_idx]
X_train, X_test, y_train, y_test = train_test_split(
    X_sel, y, test_size=0.2, random_state=RANDOM_STATE
)
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

from sklearn.metrics import mean_squared_error, r2_score
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"R² final (TEST): {r2:.4f}")

# Coeficientes (importancias lineales)
coefs = pd.Series(model.coef_, index=selected_features).sort_values(key=abs, ascending=False)
top10 = coefs.head(10)

# Ecuación (solo top-10 para legibilidad)
equation = f"Salary = {model.intercept_:.2f}"
for feat, coef in top10.items():
    equation += f" + ({coef:.2f}*{feat})"
print("\nEcuación de regresión múltiple (top 10):")
print(equation)

# ------------------ GRÁFICAS ------------------

# 1) Evolución del mejor R² del GA por generación
plt.figure(figsize=(8,5))
plt.plot(range(1,len(r2_history)+1), r2_history, marker='o')
plt.xlabel("Generación")
plt.ylabel("Mejor R² (CV=3)")
plt.title("Evolución del GA")
plt.grid(True)
plt.tight_layout()
plt.show()

# 2) Actual vs Predicho (TEST)
# === Overlay: valores reales vs predichos por observación (dos colores) ===
idx = np.arange(len(y_test))

# (opcional) mismo gráfico pero ordenado por salario real para “suavizar” la vista
order = np.argsort(y_test)
plt.figure(figsize=(10,5))
plt.scatter(idx, y_test[order], alpha=0.6, label="Real", s=28)
plt.scatter(idx, y_pred[order], alpha=0.6, label="Predicho", s=28)
plt.xlabel("Observaciones ordenadas por Salary real (TEST)")
plt.ylabel("Salary")
plt.title("Reales vs Predichos (ordenado por y_real)")
plt.legend()
plt.tight_layout()
plt.show()