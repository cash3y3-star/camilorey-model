"""
train_dl_model.py
Modelo 2 (Deep Learning): red neuronal feedforward en PyTorch, con
embeddings de equipo, para capturar interacciones no lineales que
el modelo tabular (XGBoost) no ve fácilmente.

Usa las mismas features numéricas que el modelo 1, más un embedding
aprendido por equipo (home_team_id, away_team_id) que le permite al
modelo aprender "estilo de juego" o matchups específicos.
"""

import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

NUMERIC_FEATURES = [
    "home_pitcher_era", "away_pitcher_era",
    "home_pitcher_whip", "away_pitcher_whip",
    "home_team_win_pct_last10", "away_team_win_pct_last10",
]
TARGET = "home_win"
MODEL_PATH = "models/artifacts/dl_moneyline.pt"


class PicksNet(nn.Module):
    def __init__(self, n_teams: int, n_numeric: int, embed_dim: int = 8):
        super().__init__()
        self.home_embed = nn.Embedding(n_teams, embed_dim)
        self.away_embed = nn.Embedding(n_teams, embed_dim)

        input_dim = n_numeric + embed_dim * 2
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(32, 1),
        )

    def forward(self, numeric_x, home_team_idx, away_team_idx):
        h = self.home_embed(home_team_idx)
        a = self.away_embed(away_team_idx)
        x = torch.cat([numeric_x, h, a], dim=1)
        return torch.sigmoid(self.net(x)).squeeze(1)


def train(csv_path: str, epochs: int = 50, lr: float = 1e-3):
    df = pd.read_csv(csv_path).dropna(subset=NUMERIC_FEATURES + [TARGET, "home_team_id", "away_team_id"])

    # Los IDs reales de MLB (108-158) no son consecutivos, así que los
    # remapeamos a un rango 0..N-1 que es lo que espera nn.Embedding.
    all_team_ids = sorted(set(df["home_team_id"]).union(set(df["away_team_id"])))
    team_id_to_idx = {team_id: idx for idx, team_id in enumerate(all_team_ids)}
    n_teams = len(all_team_ids)

    scaler = StandardScaler()
    X_numeric = scaler.fit_transform(df[NUMERIC_FEATURES])
    home_idx = df["home_team_id"].map(team_id_to_idx).astype(int).values
    away_idx = df["away_team_id"].map(team_id_to_idx).astype(int).values
    y = df[TARGET].astype(np.float32).values

    X_train, X_test, h_train, h_test, a_train, a_test, y_train, y_test = train_test_split(
        X_numeric, home_idx, away_idx, y, test_size=0.2, random_state=42
    )

    model = PicksNet(n_teams=n_teams, n_numeric=len(NUMERIC_FEATURES))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.BCELoss()

    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    h_train_t = torch.tensor(h_train, dtype=torch.long)
    a_train_t = torch.tensor(a_train, dtype=torch.long)
    y_train_t = torch.tensor(y_train, dtype=torch.float32)

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        preds = model(X_train_t, h_train_t, a_train_t)
        loss = loss_fn(preds, y_train_t)
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs} - loss: {loss.item():.4f}")

    torch.save({
        "model_state": model.state_dict(),
        "scaler_mean": scaler.mean_,
        "scaler_scale": scaler.scale_,
        "n_teams": n_teams,
        "team_id_to_idx": team_id_to_idx,
    }, MODEL_PATH)
    print(f"\nModelo guardado en {MODEL_PATH}")

    return model, scaler


if __name__ == "__main__":
    import os
    os.makedirs("models/artifacts", exist_ok=True)
    train("data/historical_games.csv")
