"""
============================================================
MODULE 5
Stabilité Numérique et Analyse des Erreurs
TP2 - Grand Projet Intégrateur Doctoral
============================================================
"""

import numpy as np
from pathlib import Path
import json


# ============================================================
# QUESTION 1
# ============================================================

def hilbert_matrix(n: int) -> np.ndarray:
    """Construit une matrice de Hilbert."""
    H = np.zeros((n, n), dtype=np.float64)

    for i in range(n):
        for j in range(n):
            H[i, j] = 1.0 / (i + j + 1)

    return H


def condition_number(n: int) -> float:
    """Calcule le nombre de conditionnement."""
    H = hilbert_matrix(n)
    return np.linalg.cond(H)


# ============================================================
# QUESTION 2
# ============================================================

def reconstruction_error(n: int, dtype):

    A = hilbert_matrix(n).astype(dtype)

    x_exact = np.ones(n, dtype=dtype)

    b = A @ x_exact

    x = np.linalg.solve(A, b)

    error = np.linalg.norm(x - x_exact)

    return error


# ============================================================
# QUESTION 3
# ============================================================

def perturbation_analysis(n=10):

    A = hilbert_matrix(n)

    x_exact = np.ones(n)

    b = A @ x_exact

    epsilon = 1e-7

    perturbation = np.random.randn(n) * epsilon

    b_perturbed = b + perturbation

    x = np.linalg.solve(A, b)

    x2 = np.linalg.solve(A, b_perturbed)

    amplification = np.linalg.norm(x2 - x)

    return amplification


# ============================================================
# QUESTION 4
# ============================================================

def residual_validation(n=10):

    A = hilbert_matrix(n)

    x = np.ones(n)

    b = A @ x

    residual = np.linalg.norm(A @ x - b)

    return residual, np.isclose(
        residual,
        0,
        atol=1e-10,
        rtol=1e-8
    )


# ============================================================
# EXECUTION
# ============================================================

if __name__ == "__main__":

    print("=" * 70)
    print("MODULE 5 : STABILITÉ NUMÉRIQUE")
    print("=" * 70)

    # -------------------------------------------------------

    print("\nQUESTION 1")
    print("Construire une matrice de Hilbert et calculer son nombre de conditionnement.")

    print("\nRéponse :\n")

    for n in [5, 10, 15]:

        cond = condition_number(n)

        print(f"n = {n:<2}   Conditionnement = {cond:.3e}")

    # -------------------------------------------------------

    print("\n" + "=" * 70)

    print("\nQUESTION 2")
    print("Comparer l'erreur de reconstruction selon la précision numérique.")

    print("\nRéponse :\n")

    dimensions = 10

    dtypes = [
        np.float16,
        np.float32,
        np.float64
    ]

    for dtype in dtypes:

        try:

            err = reconstruction_error(dimensions, dtype)

            print(f"{dtype.__name__:>8} : {err:.5e}")

        except Exception as e:

            print(dtype.__name__, "->", e)

    # -------------------------------------------------------

    print("\n" + "=" * 70)

    print("\nQUESTION 3")
    print("Étudier l'impact d'une perturbation de 10^-7.")

    amp = perturbation_analysis()

    print("\nRéponse :")

    print(f"Amplification de l'erreur : {amp:.5e}")

    # -------------------------------------------------------

    print("\n" + "=" * 70)

    print("\nQUESTION 4")
    print("Valider numériquement avec np.isclose().")

    residual, ok = residual_validation()

    print("\nRéponse :")

    print(f"Résidu = {residual:.5e}")

    print("Validation :", ok)

    # -------------------------------------------------------

    print("\n" + "=" * 70)

    print("INTERPRÉTATION")

    print("""
• Plus la taille de la matrice augmente,
  plus son conditionnement devient élevé.

• Un grand conditionnement signifie
  qu'une petite erreur d'entrée peut produire
  une grande erreur sur la solution.

• float64 est la précision la plus fiable
  pour le calcul scientifique.

• float16 est très rapide mais peut entraîner
  des erreurs numériques importantes.

• np.isclose() est préférable à == pour
  comparer des nombres flottants.
""")

    print("=" * 70)
    # ============================================================
# Rapport de stabilité
# ============================================================

output_dir = Path("outputs")
output_dir.mkdir(exist_ok=True)

report = {
    "condition_number_5": condition_number(5),
    "condition_number_10": condition_number(10),
    "condition_number_15": condition_number(15),
    "perturbation": amp,
    "residual": residual,
    "validation": bool(ok),
}

with open(output_dir / "stability_report.json", "w") as f:
    json.dump(report, f, indent=4)

print("\nRapport sauvegardé dans outputs/stability_report.json")