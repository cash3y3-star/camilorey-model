"""
train_ml_model.py
Modelo 1 (ML clásico): XGBoost que predice la probabilidad de que
gane el equipo local, a partir de features tabulares.

Espera un CSV histórico con columnas:
  home_pitcher_era, away_pitcher_era, home_pitcher_whip, away_pitcher_whip,
  home_team_win_pct_last10, away_team_win_pct_last10, is_home_favorite_by_form,
  home_win (0/1)  <- target real del juego ya jugado

Este CSV histórico lo construyes iterando build_features_for_date()
sobre fechas pasadas y agregando el resultado real de cada juego
(lo puedes sacar de get_schedule + status Final + isWinner).
"""

import joblib
import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss

FEATURES = [
    "home_pitcher_era", "away_pitcher_era",
    "home_pitcher_whip", "away_pitcher_whip",
    "home_team_win_pct_last10", "away_team_win_pct_last10",
    "is_home_favorite_by_form",
]
TARGET = "home_win"
MODEL_PATH = "models/artifacts/xgb_moneyline.joblib"


def train(csv_path: str):
    df = pd.read_csv(csv_path).dropna(subset=FEATURES + [TARGET])

    X = df[FEATURES]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=42,
    )
    model.fit(X_train, y_train)

    probs = model.predict_proba(X_test)[:, 1]
    print(f"AUC:         {roc_auc_score(y_test, probs):.4f}")
    print(f"Log Loss:    {log_loss(y_test, probs):.4f}")
    print(f"Brier Score: {brier_score_loss(y_test, probs):.4f}")
    # Brier score es la métrica clave: qué tan bien calibradas están
    # tus probabilidades. Más bajo = mejor. Un modelo random da ~0.25.

    import os
    os.makedirs("models/artifacts", exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"\nModelo guardado en {MODEL_PATH}")

    return model


def predict_proba(model, features_df: pd.DataFrame) -> pd.Series:
    """Devuelve la probabilidad estimada de que gane el equipo local."""
    return pd.Series(model.predict_proba(features_df[FEATURES])[:, 1],
                      index=features_df.index)


if __name__ == "__main__":
    train("data/historical_games.csv")
