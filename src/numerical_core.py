"""
============================================================
MODULE 4
Manipulation NumPy et Ingestion de données
TP2 - Grand Projet Intégrateur Doctoral
============================================================
"""

import numpy as np
import polars as pl
from pathlib import Path
from pathlib import Path

# ============================================================
# QUESTION 1
# ============================================================

def create_grid(n=5, m=6):
    """
    Création d'une grille spatio-temporelle.
    """

    x = np.linspace(0, 1, n)
    t = np.linspace(0, 2, m)

    X, T = np.meshgrid(x, t)

    return X, T


# ============================================================
# QUESTION 2
# ============================================================

def array_information(array):
    """
    Retourne les informations sur un ndarray.
    """

    return {
        "Shape": array.shape,
        "Type": array.dtype,
        "Strides": array.strides,
    }


# ============================================================
# QUESTION 3
# ============================================================

def compare_memory_layout():

    A = np.arange(12).reshape(3, 4)

    C = np.ascontiguousarray(A)

    F = np.asfortranarray(A)

    return A, C, F


# ============================================================
# QUESTION 4
# ============================================================

def views_vs_copy():

    A = np.arange(20)

    vue = A[2:10]

    copie = A[2:10].copy()

    return A, vue, copie


# ============================================================
# QUESTION 5
# ============================================================

def residual(x, t):

    return np.tanh(x - t)


# ============================================================
# QUESTION 6
# ============================================================

def vectorized_computation():

    x = np.linspace(0, 5, 200)

    t = np.linspace(0, 5, 200)

    X, T = np.meshgrid(x, t)

    return residual(X, T)


# ============================================================
# QUESTION 7
# ============================================================

def polars_demo():

    csv_file = Path("data/raw_sensors/sample.csv")

    if not csv_file.exists():

        return None

    lazy = (
        pl.scan_csv(csv_file)
        .filter(pl.col("latitude").is_not_null())
        .filter(pl.col("longitude").is_not_null())
    )

    df = lazy.collect()

    latitude = df["latitude"].to_numpy()

    longitude = df["longitude"].to_numpy()

    return latitude, longitude


# ============================================================
# EXECUTION
# ============================================================

if __name__ == "__main__":

    print("=" * 70)
    print("MODULE 4 : NUMPY ET POLARS")
    print("=" * 70)

    # --------------------------------------------------------

    print("\nQUESTION 1")
    print("Créer une grille bidimensionnelle spatio-temporelle.")

    X, T = create_grid()

    print("\nRéponse :")

    print("\nGrille X")

    print(X)

    print("\nGrille T")

    print(T)

    # --------------------------------------------------------

    print("\n" + "=" * 70)

    print("\nQUESTION 2")
    print("Afficher shape, dtype et strides.")

    info = array_information(X)

    print("\nRéponse :")

    for k, v in info.items():

        print(f"{k:<10}: {v}")

    # --------------------------------------------------------

    print("\n" + "=" * 70)

    print("\nQUESTION 3")
    print("Comparer les layouts mémoire C et Fortran.")

    A, C, F = compare_memory_layout()

    print("\nRéponse :")

    print("\nTableau original")

    print(A)

    print("\nC_CONTIGUOUS :", C.flags["C_CONTIGUOUS"])

    print("F_CONTIGUOUS :", C.flags["F_CONTIGUOUS"])

    print()

    print("C_CONTIGUOUS :", F.flags["C_CONTIGUOUS"])

    print("F_CONTIGUOUS :", F.flags["F_CONTIGUOUS"])

    # --------------------------------------------------------

    print("\n" + "=" * 70)

    print("\nQUESTION 4")
    print("Montrer la différence entre une vue et une copie.")

    A, vue, copie = views_vs_copy()

    print("\nRéponse :")

    print("vue.base == A :", vue.base is A)

    print("copie.base :", copie.base)

    # --------------------------------------------------------

    print("\n" + "=" * 70)

    print("\nQUESTION 5")
    print("Calcul vectorisé sans boucle.")

    R = vectorized_computation()

    print("\nRéponse :")

    print("Dimension :", R.shape)

    print()

    print("Premières valeurs")

    print(R[:5, :5])

    # --------------------------------------------------------

    print("\n" + "=" * 70)

    print("\nQUESTION 6")
    print("Lecture d'un fichier CSV avec Polars.")

    result = polars_demo()

    if result is None:

        print("\nAucun fichier trouvé dans :")

        print("data/raw_sensors/sample.csv")

    else:

        latitude, longitude = result

        print("\nLatitude")

        print(latitude)

        print()

        print("Longitude")

        print(longitude)

    print("\n" + "=" * 70)

    print("FIN DU MODULE 4")

    print("=" * 70)
    # ============================================================
# Sauvegarde des données
# ============================================================

output_dir = Path("outputs")
output_dir.mkdir(exist_ok=True)

np.savez(
    output_dir / "grid_data.npz",
    X=X,
    T=T,
    solution=R
)

print("\nGrille sauvegardée dans outputs/grid_data.npz")