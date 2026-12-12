# Ledgerwatch: analysing and detecting money-laundering transactions

A Flask web app that classifies transactions as `is_laundering` or `not_laundering`
using five models (SVM, AdaBoost, Naive Bayes, Logistic Regression, Random Forest).
It is trained on a **synthetic** dataset and is a research demo, not a production AML tool.

## Run it

```bash
python -m venv venv
venv\Scripts\activate          # Windows   (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt

python generate_dataset.py     # creates data/synthetic_aml_transactions.csv and data/sample_upload.csv
python train_models.py         # trains 5 models, saves them to models/, prints the comparison
python app.py                  # open http://127.0.0.1:5000
```

Pre-generated data and trained models are already included, so you can skip straight to `python app.py`.
Set `SECRET_KEY` in your environment before deploying anywhere real.

## Using the app

1. Register, then log in.
2. **Upload CSV**: pick a model and upload a file with the required columns (the sample file works).
   You get a labelled table sorted by risk score, a flagged-only view, and a CSV download.
   If your file includes `is_laundering`, the page also reports accuracy, precision and recall against it.
3. **Check one transaction**: type in the features of a single transaction and classify it.
4. **Model results**: precision, recall, F1 and confusion counts for every model.

## Files

| File | Purpose |
|---|---|
| `generate_dataset.py` | Builds the synthetic dataset (structuring, layering, new-account bursts, round international transfers) |
| `train_models.py` | Preprocessing pipeline, trains and evaluates the 5 models, saves them |
| `app.py` | Flask routes: auth, upload, prediction, history, download |
| `templates/`, `static/` | HTML and CSS |
| `models/` | Saved pipelines and `metrics.json` |
| `instance/` | SQLite database and saved prediction files (created at runtime) |

## Design notes

- Each model is a scikit-learn `Pipeline` (impute, scale, one-hot encode, classify), so uploaded data
  gets the same preprocessing as training data.
- Laundering is about 7% of the data. SVM, Logistic Regression and Random Forest use class weighting;
  compare recall and F1 rather than accuracy.
- Passwords are hashed, forms carry CSRF tokens, uploads are capped at 5 MB / 20,000 rows, and users can only open their own results.
- The report mentions MySQL and XAMPP. This version uses SQLite so it runs with no setup. To switch,
  replace the `sqlite3` calls in `app.py` with `mysql.connector` and keep the same two tables (`users`, `analyses`).
- The dataset has no network graph, so this does not analyse social-network structure; `social_connections`
  is a single numeric feature. A graph-based extension (for example, money flowing between linked accounts) would be a natural next step.
