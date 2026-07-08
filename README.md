# MLB Picks Engine

Motor de picks para MLB usando dos modelos (ML clásico + Deep Learning)
que detectan cuándo las líneas de las casas de apuestas están
desalineadas respecto a lo que predicen los modelos.

## Estructura

```
mlb-picks-engine/
├── data/
│   ├── fetch_odds.py        # cuotas desde The Odds API
│   ├── fetch_stats.py       # stats desde MLB Stats API (oficial, gratis)
│   └── build_features.py    # arma la tabla de features para los modelos
├── models/
│   ├── train_ml_model.py    # Modelo 1: XGBoost
│   ├── train_dl_model.py    # Modelo 2: red neuronal en PyTorch
│   └── ensemble.py          # combina ambos + calcula el edge
├── api/
│   ├── main.py               # FastAPI que expone /picks/today
│   └── scheduler.py          # corre el pipeline completo cada N horas
├── requirements.txt
└── .env.example
```

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env            # y llena tu ODDS_API_KEY
```

Consigue tu API key gratis de odds en https://the-odds-api.com
(la de stats de MLB no necesita key).

## Orden para dejarlo funcionando

1. **Construye el dataset histórico.** Necesitas juegos pasados con su
   resultado real (`home_win`: 0/1) para entrenar. Combina
   `build_features_for_date()` con los resultados finales de
   `get_schedule()` para varias temporadas atrás (mínimo 2-3 temporadas,
   idealmente 5+, para tener suficientes datos).

2. **Entrena ambos modelos:**
   ```bash
   python -m models.train_ml_model
   python -m models.train_dl_model
   ```
   Revisa el Brier score de cada uno — si está por encima de ~0.23-0.24
   (peor que el mercado), el modelo todavía no está listo para publicar picks.

3. **Haz backtesting real:** simula apostar con tus picks históricos
   (sin ver el futuro) y mide el ROI. Esto es lo único que te dice si
   el sistema realmente encuentra valor o si solo parece que sí.

4. **Conecta el scheduler:** una vez los modelos estén guardados en
   `models/artifacts/`, completa los TODOs en `api/scheduler.py` para
   que corra automáticamente y guarde los picks en tu base de datos.

5. **Deploy:**
   - Backend (FastAPI + scheduler) → Railway o Render
   - Base de datos → Railway Postgres o Supabase (tier gratis)
   - Frontend → ya lo tienes en Netlify, solo apunta el `fetch()` a
     la URL de tu backend desplegado

## Nota importante

No publiques picks sin haber hecho el backtesting del punto 3. Un
sistema que no le gana al cierre de línea (closing line value) en
datos históricos tampoco le va a ganar en vivo, y mostrar picks malos
en el sitio quema la confianza de tus usuarios rápido.
