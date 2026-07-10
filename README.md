# TP2 — Grand Projet Intégrateur Doctoral

## Réseaux de neurones informés par la physique (PINN) pour la résolution d'EDP avec optimisation HPC

[Python](https://www.python.org/downloads/)
[PyTorch](https://pytorch.org/)
[Licence](LICENSE)

---

## Vue d'ensemble

Ce projet doctoral propose une solution complète pour la résolution d'équations aux dérivées partielles (EDP) à l'aide de réseaux de neurones informés par la physique (*Physics-Informed Neural Networks* — PINN). Le pipeline couvre le calcul symbolique, la visualisation interactive et l'optimisation haute performance (HPC).

### Équation étudiée

Le projet porte sur l'équation de Burgers–Fisher :

```
∂u/∂t + c·∂u/∂x - ν·∂²u/∂x² = f(x,t)
```

avec la solution analytique : `u(x,t) = tanh(x - c·t)`

où :

- `c` : vitesse de convection
- `ν` : coefficient de diffusion
- `f(x,t)` : terme source

---

## Objectifs du projet

1. **Calcul symbolique** : dérivation automatique avec SymPy
2. **Intégration numérique** : vectorisation et parallélisation avec NumPy/Numba
3. **Analyse de stabilité** : étude des conditions CFL et des schémas numériques
4. **Optimisation HPC** : accélération CPU/GPU avec Numba et multiprocessing
5. **Apprentissage profond** : entraînement d'un PINN avec PyTorch (CPU/CUDA/MPS)
6. **Visualisation** : graphiques interactifs et rapports scientifiques

---

## Architecture du projet

### Modules principaux

#### Module 3 : Calcul symbolique (`src/symbolic_derivation.py`)

- Définition de la solution analytique avec SymPy
- Calcul des dérivées partielles (∂u/∂t, ∂u/∂x, ∂²u/∂x²)
- Vérification du résidu de l'EDP
- Export des expressions vers NumPy
- Génération de code LaTeX

#### Module 4 : Noyau numérique (`src/numerical_core.py`)

- Ingestion des données de capteurs (CSV → Polars)
- Discrétisation spatio-temporelle
- Intégration vectorielle avec diffusion NumPy (*broadcasting*)
- Génération de grilles 2D pour la visualisation

#### Module 5 : Analyse de stabilité (`src/stability.py`)

- Calcul du nombre de Courant (CFL)
- Validation des conditions de stabilité numérique
- Analyse spectrale des schémas de différences finies
- Rapport JSON détaillé

#### Module 6 : Accélération HPC (`src/hpc_acceleration.py`)

- Optimisation avec Numba (compilation JIT, parallélisation)
- Profilage des performances (cProfile)
- Comparaison Python natif / Numba / multiprocessing
- Mesure du gain de vitesse (*speedup*)

#### Module 7 : PINN profond (`src/deep_pinn.py`)

- Architecture MLP à 3 couches cachées (2→50→50→50→1)
- Fonction d'activation Tanh
- Perte physique (résidu de l'EDP via autograd)
- Perte de données (comparaison avec la solution exacte)
- Détection automatique du périphérique (CPU/CUDA/MPS)
- Sauvegarde et chargement des modèles

#### Module 8 : Visualisation (`src/visualization.py`)

- Carte de chaleur de la solution PINN
- Courbes d'erreur de prédiction
- Surface 3D interactive (Plotly)
- Export PDF et HTML

---

## Installation

### Prérequis

- Python 3.13+
- [uv](https://github.com/astral-sh/uv) (gestionnaire de paquets)

### Installation des dépendances

```bash
# Cloner le dépôt
git clone <url-du-depot>
cd TP2

# Installer les dépendances avec uv
uv sync

# Ou avec pip
pip install -e .
```

### Dépendances principales


| Bibliothèque | Version | Utilisation                   |
| ------------ | ------- | ----------------------------- |
| PyTorch      | 2.12.1+ | Apprentissage profond et PINN |
| NumPy        | 2.4.6+  | Calcul numérique              |
| SymPy        | 1.14.0+ | Calcul symbolique             |
| Numba        | 0.66.0+ | Compilation JIT               |
| Polars       | 1.42.1+ | Traitement de données         |
| Matplotlib   | 3.11.0+ | Visualisation                 |
| Plotly       | 6.8.0+  | Graphiques interactifs        |
| Seaborn      | 0.13.2+ | Visualisation statistique     |
| Snakemake    | 9.23.1+ | Orchestration du pipeline     |


---

## Utilisation

### Exécution complète du pipeline

```bash
# Lancer l'intégralité du pipeline avec Snakemake
uv run snakemake -j1 all

# Avec parallélisation (4 cœurs)
uv run snakemake -j4 all
```

### Exécution module par module

```bash
# Module 3 : Calcul symbolique
uv run python src/symbolic_derivation.py

# Module 4 : Intégration numérique
uv run python src/numerical_core.py

# Module 5 : Analyse de stabilité
uv run python src/stability.py

# Module 6 : Mesures de performance HPC
uv run python src/hpc_acceleration.py

# Module 7 : Entraînement du PINN
uv run python src/deep_pinn.py

# Module 8 : Visualisation
uv run python src/visualization.py
```

### Commandes utiles

```bash
# Nettoyage des sorties
uv run snakemake clean

# Analyse statique du code
uv run snakemake lint

# Tests unitaires avec couverture
uv run snakemake test

# Vérification des types (mypy)
uv run mypy --strict src
```

---

## Structure du projet

```
TP2/
├── src/
│   ├── symbolic_derivation.py    # Module 3
│   ├── numerical_core.py          # Module 4
│   ├── stability.py               # Module 5
│   ├── hpc_acceleration.py        # Module 6
│   ├── deep_pinn.py               # Module 7
│   └── visualization.py           # Module 8
├── data/
│   └── raw_sensors/
│       └── sample.csv             # Données d'entrée
├── outputs/
│   ├── models/
│   │   └── pinn_model.pth         # Modèle PyTorch entraîné
│   ├── figures/
│   │   ├── heatmap_solution.pdf
│   │   └── prediction_error.pdf
│   ├── reports/
│   │   └── pinn_surface.html      # Surface 3D interactive
│   ├── symbolic_results.json
│   ├── grid_data.npz
│   ├── stability_report.json
│   └── hpc_benchmark.json
├── tests/                         # Tests unitaires
├── Snakefile                      # Workflow Snakemake
├── pyproject.toml                 # Configuration du projet
├── uv.lock                        # Fichier de verrouillage des dépendances
└── README.md
```

---

## Méthodologie scientifique

### 1. Démarche symbolique-numérique

Le projet adopte une approche hybride :

- **Symbolique** : SymPy garantit l'exactitude mathématique des dérivées
- **Numérique** : NumPy/Numba pour le calcul haute performance
- **Apprentissage** : PyTorch pour l'approximation neuronale

### 2. Chaîne de traitement

```mermaid
graph LR
    A[Calcul symbolique] --> B[Discrétisation]
    B --> C[Analyse de stabilité]
    C --> D[Optimisation HPC]
    D --> E[Entraînement PINN]
    E --> F[Visualisation]
```



### 3. Garanties de stabilité

Le module 5 vérifie la condition CFL :

```
CFL = c·Δt/Δx + 2ν·Δt/Δx²
```

Pour un schéma explicite stable : `CFL ≤ 1`

### 4. Architecture du PINN

Le réseau de neurones minimise une perte composite :

```
L_total = L_physique + L_données
```

où :

- `L_physique` : résidu de l'EDP calculé par autograd
- `L_données` : écart à la solution exacte

---

## Résultats attendus

### Fichiers de sortie

1. `**outputs/models/pinn_model.pth**` : modèle PyTorch entraîné
2. `**outputs/figures/heatmap_solution.pdf**` : carte de chaleur de la solution
3. `**outputs/figures/prediction_error.pdf**` : évolution de l'erreur
4. `**outputs/reports/pinn_surface.html**` : surface 3D interactive

### Indicateurs de performance

- **Gain Numba** : facteur d'accélération attendu (10–100×)
- **Erreur PINN** : erreur quadratique moyenne < 10⁻³
- **Résidu EDP** : résidu physique < 10⁻⁴

---

## Tests et validation

```bash
# Tests unitaires
uv run pytest tests/ -v

# Avec couverture de code
uv run pytest tests/ --cov=src --cov-report=html

# Analyse statique
uv run ruff check src tests

# Vérification des types
uv run mypy --strict src
```

---

## Technologies utilisées

### Calcul scientifique

- **NumPy** : calcul vectoriel
- **SciPy** : méthodes numériques avancées
- **SymPy** : mathématiques symboliques

### Apprentissage profond

- **PyTorch** : cadre d'apprentissage profond
- **Autograd** : différentiation automatique

### Optimisation

- **Numba** : compilation JIT pour Python
- **Multiprocessing** : parallélisation CPU

### Données

- **Polars** : tableaux de données haute performance

### Visualisation

- **Matplotlib** : graphiques statiques
- **Seaborn** : visualisation statistique
- **Plotly** : graphiques interactifs 3D

### Orchestration

- **Snakemake** : orchestration du pipeline
- **uv** : gestionnaire de paquets

---

## Références académiques

### Réseaux de neurones informés par la physique (PINN)

- Raissi, M., Perdikaris, P., & Karniadakis, G. E. (2019). *Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations*. Journal of Computational Physics, 378, 686-707.

### Équation de Burgers–Fisher

- Canosa, J., & Gazdag, J. (1974). *The Korteweg-de Vries-Burgers equation*. Journal of Computational Physics, 23(4), 393-403.

### Méthodes numériques

- LeVeque, R. J. (2007). *Finite Difference Methods for Ordinary and Partial Differential Equations*. SIAM.

---

## Contribution

Ce projet est développé dans le cadre d'un travail doctoral. Pour toute question ou suggestion :

1. Ouvrir une *issue* sur le dépôt
2. Proposer une *pull request* avec une description détaillée
3. Respecter les conventions de code (Ruff, Mypy)

---

## Licence

Ce projet est distribué sous licence MIT. Voir le fichier `LICENSE` pour plus de détails.

---

## Auteur

**Doctorat en informatique scientifique**  
Spécialisation : calcul haute performance et apprentissage profond pour la résolution d'EDP

---

## Remerciements

- Équipe pédagogique du cours de programmation et calcul scientifique
- Communauté PyTorch et Scientific Python
- Développeurs de Snakemake et uv

---

## Contact

Pour toute question concernant ce projet doctoral, ouvrez une *issue* sur le dépôt GitHub.

---

**Dernière mise à jour** : juillet 2026