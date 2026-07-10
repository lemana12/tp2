import sympy as sp
import json
from pathlib import Path

# ============================================================
# MODULE 3 : CALCUL SYMBOLIQUE AVEC SYMPY
# TP 2 - Grand Projet Intégrateur Doctoral
# ============================================================

# ------------------------------------------------------------
# Variables symboliques
# ------------------------------------------------------------
x, t = sp.symbols("x t", real=True)
c = sp.Symbol("c", real=True)
nu = sp.Symbol("nu", positive=True)


def symbolic_solution():
    """Question 2 : Déclarer la solution analytique."""
    return sp.tanh(x - c * t)


def compute_derivatives():
    """Question 3 : Calcul des dérivées partielles."""

    u = symbolic_solution()

    du_dt = sp.diff(u, t)
    du_dx = sp.diff(u, x)
    d2u_dx2 = sp.diff(u, x, 2)

    return du_dt, du_dx, d2u_dx2


def compute_residual():
    """Question 4 : Calcul du terme résiduel."""

    du_dt, du_dx, d2u_dx2 = compute_derivatives()

    residual = du_dt + c * du_dx - nu * d2u_dx2

    return sp.simplify(residual)


def export_numpy():
    """Question 5 : Export NumPy."""

    residual = compute_residual()

    return sp.lambdify((x, t, c, nu), residual, modules="numpy")


# ============================================================
# EXECUTION
# ============================================================

if __name__ == "__main__":

    print("=" * 70)
    print("MODULE 3 : CALCUL SYMBOLIQUE AVEC SYMPY")
    print("=" * 70)

    # --------------------------------------------------------

    print("\nQUESTION 1")
    print("Définir les variables symboliques x, t, c et ν.")

    print("\nRéponse :")
    print(f"x  = {x}")
    print(f"t  = {t}")
    print(f"c  = {c}")
    print(f"ν  = {nu}")

    # --------------------------------------------------------

    print("\n" + "=" * 70)

    print("\nQUESTION 2")
    print("Déclarer la solution analytique :")
    print("u(x,t) = tanh(x - c*t)")

    u = symbolic_solution()

    print("\nRéponse :")
    print(u)

    # --------------------------------------------------------

    print("\n" + "=" * 70)

    print("\nQUESTION 3")
    print("Calculer les dérivées partielles :")
    print("∂u/∂t")
    print("∂u/∂x")
    print("∂²u/∂x²")

    du_dt, du_dx, d2u_dx2 = compute_derivatives()

    print("\nRéponse :")

    print("\n∂u/∂t =")
    print(du_dt)

    print("\n∂u/∂x =")
    print(du_dx)

    print("\n∂²u/∂x² =")
    print(d2u_dx2)

    # --------------------------------------------------------

    print("\n" + "=" * 70)

    print("\nQUESTION 4")
    print("Calculer le terme résiduel :")
    print("f(x,t)=∂u/∂t + c∂u/∂x − ν∂²u/∂x²")

    residual = compute_residual()

    print("\nRéponse :")
    print(residual)

    # --------------------------------------------------------

    print("\n" + "=" * 70)

    print("\nQUESTION 5")
    print("Exporter le résiduel sous forme d'une fonction NumPy (lambdify).")

    residual_numpy = export_numpy()

    valeur = residual_numpy(
        0.5,   # x
        0.2,   # t
        1.0,   # c
        0.01   # nu
    )

    print("\nRéponse :")

    print("Évaluation numérique pour :")
    print("x = 0.5")
    print("t = 0.2")
    print("c = 1.0")
    print("ν = 0.01")

    print("\nRésultat =")
    print(valeur)

    print("\n" + "=" * 70)
    print("FIN DU MODULE 3")
    print("=" * 70)
    # ============================================================
# Sauvegarde des résultats pour Snakemake
# ============================================================

output_dir = Path("outputs")
output_dir.mkdir(exist_ok=True)

results = {
    "solution": str(u),
    "du_dt": str(du_dt),
    "du_dx": str(du_dx),
    "d2u_dx2": str(d2u_dx2),
    "residual": str(residual),
}

with open(output_dir / "symbolic_results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=4)

print("\nRésultats sauvegardés dans outputs/symbolic_results.json")