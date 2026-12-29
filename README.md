# Loan delinquency risk · MLOps lab

**FastAPI · scikit-learn · XGBoost · MLflow · GitHub Actions**

Follow a synthetic loan record through an inference API, then explore how three candidate models are trained and compared. This educational project uses simulated labels. It is unsuitable for lending decisions. Use fictional inputs only.

[API](app.py) · [Browser form](static/index.html) · [Retraining](scripts/retrain.py) · [Workflow](.github/workflows/retrain.yml)

## Try the predictor

From the repository root, activate a Python 3.12 virtual environment. Install the dependencies and start the local API. Only load trusted Joblib files.

```sh
python -m pip install -r requirements.txt
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Open the [form](http://127.0.0.1:8000/) or [interactive API docs](http://127.0.0.1:8000/docs). Check [health](http://127.0.0.1:8000/health) first. Startup requires `models/model.pkl`, `scaler.pkl` and the five `le_*.pkl` encoders in the same directory.

<img src="docs/images/demo.png" width="680" alt="Loan risk form with example income and loan amounts in Ethiopian birr">

*Browser interface with its default example values, before inference.*

## Two paths through the system

```mermaid
flowchart TD
    subgraph Serving
        A["Web form or JSON"] --> B["FastAPI validation"]
        B --> C["Encode categories and derive features"]
        C --> D["Active model.pkl"]
        D --> E["Score, band and request ID"]
    end
    subgraph Retraining
        F["Scheduled or manual workflow"] --> G["Synthetic records"]
        G --> H["Fit three classifiers"]
        H --> I["Compare ROC AUC in MLflow"]
        H --> J["Named candidate files"]
    end
    J -. "Separate promotion required" .-> D
```

**Serving.** `POST /predict` encodes five categories, derives an income-to-loan ratio and a default-history feature, then orders 14 inputs for prediction. The response includes `delinquency_risk`, `risk_level`, `request_id`, `timestamp` and `model_version`. The demo labels scores below 0.40 as Low, from 0.40 to below 0.70 as Medium, and 0.70 or above as High. These are illustrative thresholds.

**Retraining.** [The script](scripts/retrain.py) combines 5,000 freshly generated records with 500 simulated arrivals. A stratified 80/20 split supports a ROC AUC comparison of random forest, XGBoost and logistic regression. MLflow records each candidate locally.

## Inspect a training run

Use a disposable working copy. Retraining writes a CSV to `data/raw/` and replaces candidate files and encoders in `models/`. Keep the original serving bundle together.

```sh
python scripts/retrain.py
mlflow ui --backend-store-uri ./mlruns --port 5000
```

Open [MLflow](http://127.0.0.1:5000/) and select `delinquency-prediction-retrain`. Because the records are synthetic, the scores describe how well the models reproduce the generator’s rules.

## What the workflow automates

- [GitHub Actions](.github/workflows/retrain.yml) defines a Sunday 00:00 UTC schedule and a manual trigger. The drift detection step is commented out.
- The script reports the best AUC and writes model-specific files. It does not promote the winner to `model.pkl`. Validate feature order, encoders and a sample request together before changing the active bundle.
- `GET /model-info` reads `models/model_metadata.json`. The file is absent in this checkout, so metadata can be unavailable and the version can appear as `unknown`.
