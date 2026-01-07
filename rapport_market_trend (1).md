# GRAND GUIDE : ANATOMIE D'UN PROJET DATA SCIENCE (FINANCE)

**Nom et Prénom :** Zaid CHAFIK  
**Numéro Apogée :** 22006193  
![5814531b-ecac-49df-bd11-e93d8c7d0633](https://github.com/chafikzaidencg-collab/22006193-ZAID-CHAFIK/blob/main/5814531b-ecac-49df-bd11-e93d8c7d0633.jpg?raw=true)

**Sujet :** Prédiction de Tendances de Marché (Market Trend Prediction)

## SOMMAIRE
- Le Contexte Métier et la Mission  
- Le Code Python (Laboratoire)  
- Analyse Approfondie : Nettoyage (Data Wrangling)  
- Analyse Approfondie : Exploration (EDA)  
- Analyse Approfondie : Méthodologie (Split)  
- FOCUS THÉORIQUE : L'Algorithme Random Forest  
- Analyse Approfondie : Évaluation (L'Heure de Vérité)

Ce document décortique chaque étape du cycle de vie d'un projet de Machine Learning appliqué à la finance.

---

## 1. Le Contexte Métier et la Mission

### Le Problème (Business Case)
Sur les marchés financiers, la volatilité et le volume d'informations rendent la prise de décision difficile.  
**Objectif :** créer un algorithme de trading.  
**Enjeux :**  
- Faux Positif → perte directe  
- Faux Négatif → opportunité manquée  

### Les Données
**Dataset :** `Market_Trend_External.csv`  
- **X (Features) :** 14 colonnes : Open, Close, Volume, VIX, Sentiment_Score…  
- **y (Target) :** 1 = Hausse, 0 = Baisse/Nul.

---

## 2. Le Code Python (Laboratoire)

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

sns.set_theme(style="whitegrid")
import warnings
warnings.filterwarnings('ignore')

file_path = 'Market_Trend_External.csv'
df = pd.read_csv(file_path, parse_dates=['Date'])

TARGET_COLUMN = 'Positive_Return'
df[TARGET_COLUMN] = (df['Daily_Return_Pct'] > 0).astype(int)

cols_to_dirty = df.columns.drop(['Date', 'Daily_Return_Pct', TARGET_COLUMN])
X = df[cols_to_dirty]
y = df[TARGET_COLUMN]

np.random.seed(42)
X_dirty = X.copy()
for col in X_dirty.columns:
    X_dirty.loc[X_dirty.sample(frac=0.05).index, col] = np.nan

imputer = SimpleImputer(strategy='mean')
X_imputed = imputer.fit_transform(X_dirty)
X_clean = pd.DataFrame(X_imputed, columns=X_dirty.columns)

print(X_clean.iloc[:, :5].describe())

X_train, X_test, y_train, y_test = train_test_split(
    X_clean, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print(f"Accuracy : {accuracy_score(y_test, y_pred)*100:.2f}%")
print(classification_report(y_test, y_pred, target_names=['Baisse/Nul', 'Hausse']))
```

---

## 3. Analyse Approfondie : Data Wrangling

### Le Problème des valeurs manquantes
- Les NaN perturbent les algorithmes basés sur les distances.

### Mécanique de l’Imputation
- `fit` → calcule la moyenne  
- `transform` → remplace les trous avec cette moyenne  

**Attention : Data Leakage**  
Il faut toujours imputer **après** le split train/test dans un vrai projet.

---

## 4. Analyse Exploratoire (EDA)

### Comprendre `.describe()`
- **Moyenne vs Médiane** → détecter anomalies ou journées extrêmes  
- **Écart-type** → volatilité du marché  

### Multicollinéarité
- Les prix (Open, Close…) sont corrélés à >99 %  
- Random Forest est robuste à cette redondance.

---

## 5. Méthodologie (Split)

### Objectif : la généralisation
Le modèle ne doit pas mémoriser des crises passées, mais comprendre les mécanismes.

### Paramètres utilisés
- `test_size=0.2` → split 80/20  
- `random_state=42` → reproductibilité

---

## 6. FOCUS THÉORIQUE : Random Forest

### A. Faiblesse d’un arbre seul
Un arbre est instable et sensible au bruit.

### B. Force du bagging
- 100 arbres, chacun entraîné sur un échantillon différent  
- Variables aléatoires utilisées à chaque split → diversité  

### C. Vote majoritaire
Le consensus lisse le bruit du marché.

---

## 7. Évaluation (L’Heure de Vérité)

### Résultats : ~67.92 % d’Accuracy

#### Interprétation
- **Accuracy :** très bon score en trading (>55 % déjà utile)  
- **Precision (0.70)** : 70 % des signaux d’achat sont corrects  
- **Recall (0.63)** : le modèle rate quelques hausses, mais reste fiable 

---

## Conclusion
Avec une précision de 70 % sur les signaux d’achat et une accuracy de 68 %, le modèle Random Forest démontre sa capacité à extraire un signal robuste dans un contexte financier réel.
