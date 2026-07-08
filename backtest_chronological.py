"""
backtest_chronological.py
Backtesting correcto: en vez de mezclar juegos al azar entre train/test
(lo que hace train_ml_model.py por defecto), aquí entrenamos SOLO con
los juegos más viejos y probamos con los más nuevos -- exactamente
como sería en la vida real, donde nunca ves el futuro al entrenar.

Esto es lo que de verdad te dice si el modelo generaliza, o si el
0.6959 de AUC que viste antes era optimista por "espiar" el futuro
sin querer durante el split aleatorio.

USO:
    python backtest_chronological.py --test-frac 0.2
"""

import argparse
import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss, accuracy_score

FEATURES = [
    "home_pitcher_era", "away_pitcher_era",
    "home_pitcher_whip", "away_pitcher_whip",
    "home_team_win_pct_last10", "away_team_win_pct_last10",
    "is_home_favorite_by_form",
]
TARGET = "home_win"


def run_backtest(csv_path: str, test_frac: float):
    df = pd.read_csv(csv_path).dropna(subset=FEATURES + [TARGET])
    df = df.sort_values("date").reset_index(drop=True)

    split_idx = int(len(df) * (1 - test_frac))
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]

    print(f"Entrenando con {len(train_df)} juegos ({train_df['date'].min()} a {train_df['date'].max()})")
    print(f"Probando con  {len(test_df)} juegos ({test_df['date'].min()} a {test_df['date'].max()})")
    print("(el modelo NUNCA ve los juegos de prueba durante el entrenamiento)\n")

    model = XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.03,
        subsample=0.8, colsample_bytree=0.8,
        eval_metric="logloss", random_state=42,
    )
    model.fit(train_df[FEATURES], train_df[TARGET])

    probs = model.predict_proba(test_df[FEATURES])[:, 1]
    preds = (probs > 0.5).astype(int)

    auc = roc_auc_score(test_df[TARGET], probs)
    brier = brier_score_loss(test_df[TARGET], probs)
    ll = log_loss(test_df[TARGET], probs)
    acc = accuracy_score(test_df[TARGET], preds)

    # Referencia: si el modelo simplemente dijera "siempre gana el local"
    baseline_acc = test_df[TARGET].mean()

    print("=== RESULTADOS (fuera de muestra, cronológico) ===")
    print(f"AUC:                {auc:.4f}")
    print(f"Log Loss:           {ll:.4f}")
    print(f"Brier Score:        {brier:.4f}  (0.25 = tirar moneda)")
    print(f"Accuracy:           {acc:.4f}")
    print(f"Baseline (local siempre gana): {baseline_acc:.4f}")
    print()
    if acc > baseline_acc:
        print(f"El modelo le gana a 'siempre apostar al local' por {(acc-baseline_acc)*100:.1f} puntos.")
    else:
        print("El modelo NO le gana todavía a 'siempre apostar al local'. Necesita más datos o features.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data/historical_games.csv")
    parser.add_argument("--test-frac", type=float, default=0.2,
                         help="Fracción final (más reciente) de los datos usada para probar")
    args = parser.parse_args()
    run_backtest(args.csv, args.test_frac)
