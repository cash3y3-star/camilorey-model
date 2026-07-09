"""
generate_todays_picks.py
Pipeline completo: trae cuotas de hoy, arma features, corre AMBOS
modelos, calcula el edge contra el mercado, y devuelve los picks.

Se puede correr directo desde terminal (python generate_todays_picks.py)
O importar generate_picks() desde otro archivo (lo usa api/main.py).
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import joblib
import numpy as np
import pandas as pd
import torch

from data.fetch_odds import fetch_current_odds
from data.fetch_stats import get_schedule, get_pitcher_recent_stats, get_team_last_n_games_record
from models.train_dl_model import PicksNet
from models.ensemble import build_picks

SEASON = 2026
ML_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models/artifacts/xgb_moneyline.joblib")
DL_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models/artifacts/dl_moneyline.pt")

ML_FEATURES = [
    "home_pitcher_era", "away_pitcher_era",
    "home_pitcher_whip", "away_pitcher_whip",
    "home_team_win_pct_last10", "away_team_win_pct_last10",
    "is_home_favorite_by_form",
]
DL_NUMERIC_FEATURES = [
    "home_pitcher_era", "away_pitcher_era",
    "home_pitcher_whip", "away_pitcher_whip",
    "home_team_win_pct_last10", "away_team_win_pct_last10",
]

TEAM_IDS = {
    "Arizona Diamondbacks": 109, "Atlanta Braves": 144, "Baltimore Orioles": 110,
    "Boston Red Sox": 111, "Chicago Cubs": 112, "Chicago White Sox": 145,
    "Cincinnati Reds": 113, "Cleveland Guardians": 114, "Colorado Rockies": 115,
    "Detroit Tigers": 116, "Houston Astros": 117, "Kansas City Royals": 118,
    "Los Angeles Angels": 108, "Los Angeles Dodgers": 119, "Miami Marlins": 146,
    "Milwaukee Brewers": 158, "Minnesota Twins": 142, "New York Mets": 121,
    "New York Yankees": 147, "Oakland Athletics": 133, "Athletics": 133,
    "Philadelphia Phillies": 143, "Pittsburgh Pirates": 134, "San Diego Padres": 135,
    "San Francisco Giants": 137, "Seattle Mariners": 136, "St. Louis Cardinals": 138,
    "Tampa Bay Rays": 139, "Texas Rangers": 140, "Toronto Blue Jays": 141,
    "Washington Nationals": 120,
}


def build_todays_features() -> pd.DataFrame:
    schedule = get_schedule()
    if schedule.empty:
        return pd.DataFrame()

    rows = []
    for _, game in schedule.iterrows():
        home_id = TEAM_IDS.get(game["home_team"])
        away_id = TEAM_IDS.get(game["away_team"])
        if not home_id or not away_id:
            continue

        home_pitcher = (
            get_pitcher_recent_stats(int(game["home_pitcher_id"]), SEASON)
            if pd.notna(game["home_pitcher_id"]) else {"era": None, "whip": None}
        )
        away_pitcher = (
            get_pitcher_recent_stats(int(game["away_pitcher_id"]), SEASON)
            if pd.notna(game["away_pitcher_id"]) else {"era": None, "whip": None}
        )
        home_form = get_team_last_n_games_record(home_id, n=10)
        away_form = get_team_last_n_games_record(away_id, n=10)

        home_era = home_pitcher.get("era") if home_pitcher.get("era") is not None else 99
        away_era = away_pitcher.get("era") if away_pitcher.get("era") is not None else 99

        rows.append({
            "home_team": game["home_team"],
            "away_team": game["away_team"],
            "home_team_id": home_id,
            "away_team_id": away_id,
            "home_pitcher_era": home_pitcher.get("era"),
            "away_pitcher_era": away_pitcher.get("era"),
            "home_pitcher_whip": home_pitcher.get("whip"),
            "away_pitcher_whip": away_pitcher.get("whip"),
            "home_team_win_pct_last10": home_form.get("win_pct"),
            "away_team_win_pct_last10": away_form.get("win_pct"),
            "is_home_favorite_by_form": int(home_era < away_era),
        })

    return pd.DataFrame(rows)


def load_dl_model(path: str):
    checkpoint = torch.load(path, weights_only=False, map_location="cpu")
    model = PicksNet(n_teams=checkpoint["n_teams"], n_numeric=len(DL_NUMERIC_FEATURES))
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint


def predict_dl(model, checkpoint, features_df: pd.DataFrame) -> pd.Series:
    mean = checkpoint["scaler_mean"]
    scale = checkpoint["scaler_scale"]
    team_id_to_idx = checkpoint["team_id_to_idx"]

    X_numeric = (features_df[DL_NUMERIC_FEATURES].values - mean) / scale
    home_idx = features_df["home_team_id"].map(team_id_to_idx)
    away_idx = features_df["away_team_id"].map(team_id_to_idx)

    valid_mask = home_idx.notna() & away_idx.notna()
    preds = pd.Series(np.nan, index=features_df.index)
    if valid_mask.sum() == 0:
        return preds

    X_valid = torch.tensor(X_numeric[valid_mask.values], dtype=torch.float32)
    h_valid = torch.tensor(home_idx[valid_mask].astype(int).values, dtype=torch.long)
    a_valid = torch.tensor(away_idx[valid_mask].astype(int).values, dtype=torch.long)

    with torch.no_grad():
        out = model(X_valid, h_valid, a_valid).numpy()

    preds[valid_mask] = out
    return preds


def generate_picks() -> pd.DataFrame:
    """
    Función principal reutilizable. Devuelve un DataFrame con los picks
    del día (puede estar vacío si no hay juegos o no hay edge suficiente).
    Lanza una excepción si falla algo crítico (ej. modelos no encontrados).
    """
    odds_df = fetch_current_odds()
    if odds_df.empty:
        return pd.DataFrame()

    features_df = build_todays_features()
    if features_df.empty:
        return pd.DataFrame()

    ml_model = joblib.load(ML_MODEL_PATH)
    dl_model, dl_checkpoint = load_dl_model(DL_MODEL_PATH)

    features_df["ml_prob_home"] = ml_model.predict_proba(features_df[ML_FEATURES])[:, 1]
    features_df["dl_prob_home"] = predict_dl(dl_model, dl_checkpoint, features_df)
    features_df = features_df.dropna(subset=["ml_prob_home", "dl_prob_home"])

    merged = odds_df.merge(
        features_df[["home_team", "away_team", "ml_prob_home", "dl_prob_home"]],
        on=["home_team", "away_team"],
        how="inner",
    )
    if merged.empty:
        return pd.DataFrame()

    return build_picks(merged)


def main():
    print("1/4 - Trayendo cuotas de hoy...")
    print("2/4 - Armando features de los juegos de hoy...")
    print("3/4 - Cargando modelos y generando predicciones...")
    print("4/4 - Calculando edge y armando picks...")
    picks = generate_picks()

    if picks.empty:
        print("\nHoy no hay ningún pick con edge suficiente (esto es normal y sano, no siempre hay valor).")
    else:
        print(f"\n{len(picks)} pick(s) encontrados:\n")
        print(picks.to_string(index=False))
        picks.to_csv("todays_picks.csv", index=False)
        print("\nGuardado en todays_picks.csv")


if __name__ == "__main__":
    main()
