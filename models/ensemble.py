"""
ensemble.py
Combina la probabilidad del modelo ML (XGBoost) y del modelo DL (PyTorch),
y la compara contra la probabilidad implícita "fair" de las casas de
apuestas para calcular el edge (la inconsistencia que buscas).
"""

import pandas as pd

# Peso de cada modelo en el ensemble. Ajusta esto según qué tan bien
# calibrado esté cada uno en tu backtesting (ver train_ml_model.py: Brier score).
ML_WEIGHT = 0.5
DL_WEIGHT = 0.5

MIN_EDGE_THRESHOLD = 0.05  # 5% de edge mínimo para considerarlo "pick"
MIN_MODEL_AGREEMENT = 0.10  # los dos modelos no pueden diferir más de esto


def combine_predictions(ml_prob: float, dl_prob: float) -> tuple[float, float]:
    """Devuelve (probabilidad combinada, desacuerdo entre modelos)."""
    combined = ML_WEIGHT * ml_prob + DL_WEIGHT * dl_prob
    disagreement = abs(ml_prob - dl_prob)
    return combined, disagreement


def compute_edge(model_prob: float, market_fair_prob: float) -> float:
    """Edge = qué tanto tu modelo difiere de lo que dice el mercado."""
    return model_prob - market_fair_prob


def confidence_score(edge: float, disagreement: float) -> float:
    """
    Score de confianza 0-100 para mostrar en el sitio (como el % de iabet).
    Sube con el edge, baja si los modelos no están de acuerdo entre sí.
    """
    raw = (abs(edge) * 4) - (disagreement * 2)  # heurística inicial, ajusta con backtesting
    return max(0, min(100, round(raw * 100)))


def build_picks(games_df: pd.DataFrame) -> pd.DataFrame:
    """
    games_df debe tener por fila:
      home_team, away_team, ml_prob_home, dl_prob_home,
      home_implied_prob_fair, bookmaker, home_odds_american

    Devuelve solo los juegos donde hay un edge publicable.
    """
    picks = []
    for _, row in games_df.iterrows():
        combined, disagreement = combine_predictions(row["ml_prob_home"], row["dl_prob_home"])
        edge = compute_edge(combined, row["home_implied_prob_fair"])

        if abs(edge) < MIN_EDGE_THRESHOLD or disagreement > MIN_MODEL_AGREEMENT:
            continue  # no es suficientemente fuerte o los modelos no coinciden

        pick_side = row["home_team"] if edge > 0 else row["away_team"]
        picks.append({
            "home_team": row["home_team"],
            "away_team": row["away_team"],
            "pick": pick_side,
            "model_probability": round(combined if edge > 0 else 1 - combined, 3),
            "market_probability": round(row["home_implied_prob_fair"] if edge > 0 else 1 - row["home_implied_prob_fair"], 3),
            "edge": round(abs(edge), 3),
            "confidence": confidence_score(edge, disagreement),
            "bookmaker": row["bookmaker"],
            "odds": row["home_odds_american"],
        })

    picks_df = pd.DataFrame(picks)
    if picks_df.empty:
        return picks_df

    picks_df = picks_df.sort_values("confidence", ascending=False)

    # Un mismo partido puede aparecer una vez por cada casa de apuestas
    # (distintas cuotas). Nos quedamos solo con la fila de mayor confianza
    # por partido, para no repetir el mismo pick varias veces en el tablero.
    picks_df = picks_df.drop_duplicates(subset=["home_team", "away_team"], keep="first")

    return picks_df.reset_index(drop=True)
