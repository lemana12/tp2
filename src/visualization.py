
"""
visualization.py
============================================================
MODULE 8 - Visualisation Scientifique
TP2 - Grand Projet Intégrateur Doctoral

- Heatmap Matplotlib
- Courbe d'erreur
- Export PDF
- Surface 3D Plotly
============================================================
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib



try:
    import seaborn as sns
except ImportError:
    sns = None

import plotly.graph_objects as go


OUTPUT_FIG = Path("outputs/figures")
OUTPUT_REP = Path("outputs/reports")
OUTPUT_FIG.mkdir(parents=True, exist_ok=True)
OUTPUT_REP.mkdir(parents=True, exist_ok=True)


def generate_data():
    x = np.linspace(0, 1, 100)
    t = np.linspace(0, 1, 100)
    X, T = np.meshgrid(x, t)
    U = np.tanh(X - T)
    U_pred = U + 0.02 * np.sin(8 * X) * np.cos(8 * T)
    error = np.abs(U - U_pred)
    return X, T, U, U_pred, error


def configure_matplotlib():
    try:
        plt.rcParams["text.usetex"] = True
    except Exception:
        plt.rcParams["text.usetex"] = False


def heatmap_solution(U):
    plt.figure(figsize=(8, 6))
    if sns:
        sns.heatmap(U, cmap="viridis")
    else:
        plt.imshow(U, cmap="viridis", origin="lower", aspect="auto")
        plt.colorbar(label="u(x,t)")
    plt.title("PINN Solution")
    plt.xlabel("Space")
    plt.ylabel("Time")
    path = OUTPUT_FIG / "heatmap_solution.pdf"
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
    return path


def error_curve(error):
    plt.figure(figsize=(8, 4))
    plt.plot(error.mean(axis=0))
    plt.title("Mean Absolute Error")
    plt.xlabel("Space index")
    plt.ylabel("Absolute error")
    path = OUTPUT_FIG / "prediction_error.pdf"
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
    return path


def plot_surface(X, T, U):
    fig = go.Figure(
        data=[go.Surface(x=X, y=T, z=U, colorscale="Viridis")]
    )
    fig.update_layout(
        title="PINN Surface",
        scene=dict(
            xaxis_title="x",
            yaxis_title="t",
            zaxis_title="u(x,t)",
        ),
    )
    path = OUTPUT_REP / "pinn_surface.html"
    fig.write_html(path, include_plotlyjs=True)
    return path


def main():
    print("=" * 70)
    print("MODULE 8 - VISUALISATION SCIENTIFIQUE")
    print("=" * 70)

    configure_matplotlib()

    X, T, U, U_pred, error = generate_data()

    print("\nQUESTION 1")
    print("Créer une heatmap de la solution PINN.")
    p1 = heatmap_solution(U_pred)
    print("Réponse :", p1)

    print("\nQUESTION 2")
    print("Tracer l'erreur absolue.")
    p2 = error_curve(error)
    print("Réponse :", p2)

    print("\nQUESTION 3")
    print("Créer une surface 3D interactive Plotly.")
    p3 = plot_surface(X, T, U_pred)
    print("Réponse :", p3)

    print("\nStatistiques sur l'erreur")
    print(f"Min   : {error.min():.6f}")
    print(f"Max   : {error.max():.6f}")
    print(f"Moyenne : {error.mean():.6f}")

    print("\nFin du Module 8.")


if __name__ == "__main__":
    main()
