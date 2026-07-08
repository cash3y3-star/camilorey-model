"""
build_features.py
Combina el calendario, stats de pitchers y forma reciente de equipos
en una tabla de features lista para los modelos.

Nota: para entrenar necesitas correr esto históricamente juego por juego
(con el resultado real como target). Este script muestra la construcción
de features para UN día; para el dataset de entrenamiento histórico,
itera sobre fechas pasadas guardando también el resultado final.
"""

import pandas as pd
from data.fetch_stats import get_schedule, get_pitcher_recent_stats, get_team_last_n_games_record

FEATURE_COLUMNS = [
    "home_pitcher_era", "away_pitcher_era",
    "home_pitcher_whip", "away_pitcher_whip",
    "home_team_win_pct_last10", "away_team_win_pct_last10",
    "is_home_favorite_by_form",  # feature derivada simple
]


def build_features_for_date(date: str, season: int) -> pd.DataFrame:
    schedule = get_schedule(date)
    if schedule.empty:
        return pd.DataFrame(columns=["game_pk"] + FEATURE_COLUMNS)

    rows = []
    for _, game in schedule.iterrows():
        home_pitcher_stats = (
            get_pitcher_recent_stats(int(game["home_pitcher_id"]), season)
            if pd.notna(game["home_pitcher_id"]) else {}
        )
        away_pitcher_stats = (
            get_pitcher_recent_stats(int(game["away_pitcher_id"]), season)
            if pd.notna(game["away_pitcher_id"]) else {}
        )

        rows.append({
            "game_pk": game["game_pk"],
            "date": game["date"],
            "home_team": game["home_team"],
            "away_team": game["away_team"],
            "home_pitcher_era": home_pitcher_stats.get("era"),
            "away_pitcher_era": away_pitcher_stats.get("era"),
            "home_pitcher_whip": home_pitcher_stats.get("whip"),
            "away_pitcher_whip": away_pitcher_stats.get("whip"),
        })

    df = pd.DataFrame(rows)
    df["is_home_favorite_by_form"] = (
        df["home_pitcher_era"].fillna(99) < df["away_pitcher_era"].fillna(99)
    ).astype(int)
    return df


if __name__ == "__main__":
    features = build_features_for_date("2026-07-08", season=2026)
    print(features)
    features.to_csv("features_snapshot.csv", index=False)
