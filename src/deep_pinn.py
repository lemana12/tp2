
"""
deep_pinn.py
============================================================
MODULE 7 - Physics Informed Neural Network (PINN)
TP2 - Grand Projet Intégrateur Doctoral

Ce fichier couvre :
- Architecture MLP
- Autograd
- Perte physique
- Perte totale
- Entraînement
- Détection CPU/CUDA/MPS
- Sauvegarde / Chargement
- Évaluation
============================================================
"""

from pathlib import Path
import torch
import torch.nn as nn

C = 1.0
NU = 0.01


class PINN(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(2, 50),
            nn.Tanh(),
            nn.Linear(50, 50),
            nn.Tanh(),
            nn.Linear(50, 50),
            nn.Tanh(),
            nn.Linear(50, 1),
        )

    def forward(self, x, t):
        return self.network(torch.cat((x, t), dim=1))


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def exact_solution(x, t):
    return torch.tanh(x - C * t)


def source_term(x, t):
    u = exact_solution(x, t)
    u_t = -C * (1 - u**2)
    u_x = 1 - u**2
    u_xx = -2 * u * (1 - u**2)
    return u_t + C * u_x - NU * u_xx


def physics_loss(model, x, t):
    x.requires_grad_(True)
    t.requires_grad_(True)

    u = model(x, t)

    u_t = torch.autograd.grad(u, t, torch.ones_like(u), create_graph=True)[0]
    u_x = torch.autograd.grad(u, x, torch.ones_like(u), create_graph=True)[0]
    u_xx = torch.autograd.grad(u_x, x, torch.ones_like(u_x), create_graph=True)[0]

    residual = u_t + C * u_x - NU * u_xx - source_term(x, t)
    return torch.mean(residual**2)


def data_loss(model, x, t):
    return torch.mean((model(x, t) - exact_solution(x, t)) ** 2)


def total_loss(model, x, t):
    lp = physics_loss(model, x, t)
    ld = data_loss(model, x, t)
    return lp + ld, lp, ld


def train(model, optimizer, epochs=500):
    device = next(model.parameters()).device
    x = torch.rand(500, 1, device=device)
    t = torch.rand(500, 1, device=device)

    for epoch in range(epochs):
        optimizer.zero_grad()
        loss, lp, ld = total_loss(model, x, t)
        loss.backward()
        optimizer.step()

        if epoch % 100 == 0:
            print(f"Epoch {epoch:4d} | Total={loss.item():.6f} | Physics={lp.item():.6f} | Data={ld.item():.6f}")


def save_model(model):
    out = Path("outputs/models")
    out.mkdir(parents=True, exist_ok=True)
    path = out / "pinn_model.pth"
    torch.save(model.state_dict(), path)
    return path


def load_model(model, path):
    model.load_state_dict(torch.load(path, map_location=next(model.parameters()).device))
    model.eval()
    return model


def evaluate(model):
    device = next(model.parameters()).device
    x = torch.linspace(0, 1, 100, device=device).view(-1, 1)
    t = torch.linspace(0, 1, 100, device=device).view(-1, 1)

    X, T = torch.meshgrid(x.squeeze(), t.squeeze(), indexing="ij")

    with torch.no_grad():
        U = model(X.reshape(-1, 1), T.reshape(-1, 1)).reshape(100, 100)

    return X.cpu(), T.cpu(), U.cpu()


if __name__ == "__main__":

    print("=" * 70)
    print("MODULE 7 - PHYSICS INFORMED NEURAL NETWORK")
    print("=" * 70)

    print("\nQUESTION 1 : Détection du périphérique")
    device = get_device()
    print("Réponse :", device)

    print("\nQUESTION 2 : Construction du réseau")
    model = PINN().to(device)
    print(model)

    x = torch.rand(10, 1, device=device)
    t = torch.rand(10, 1, device=device)

    print("\nQUESTION 3 : Calcul de la perte physique")
    print("Réponse :", physics_loss(model, x, t).item())

    print("\nQUESTION 4 : Calcul de la perte totale")
    total, phys, data = total_loss(model, x, t)
    print(f"Total={total.item():.6f}")
    print(f"Physics={phys.item():.6f}")
    print(f"Data={data.item():.6f}")

    print("\nQUESTION 5 : Entraînement du PINN")
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    train(model, optimizer)

    print("\nQUESTION 6 : Sauvegarde du modèle")
    model_path = save_model(model)
    print(model_path)

    print("\nQUESTION 7 : Rechargement du modèle")
    load_model(model, model_path)
    print("Modèle rechargé avec succès.")

    print("\nQUESTION 8 : Évaluation sur une grille")
    X, T, U = evaluate(model)
    print("Dimensions :", X.shape, T.shape, U.shape)

    print("\nFin du Module 7.")
