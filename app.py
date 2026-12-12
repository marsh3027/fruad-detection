"""Money-laundering transaction analyser: Flask web app."""
import json
import os
import secrets
import sqlite3
import uuid
from datetime import datetime
from functools import wraps

import joblib
import pandas as pd
from flask import (Flask, abort, flash, g, redirect, render_template, request,
                   send_file, session, url_for)
from werkzeug.security import check_password_hash, generate_password_hash

from generate_dataset import CHANNELS, ACCOUNT_TYPES, FEATURES_CAT, FEATURES_NUM, TARGET

BASE = os.path.dirname(os.path.abspath(__file__))
INSTANCE = os.path.join(BASE, "instance")
RESULTS_DIR = os.path.join(INSTANCE, "results")
MODELS_DIR = os.path.join(BASE, "models")
DB_PATH = os.path.join(INSTANCE, "app.db")
os.makedirs(RESULTS_DIR, exist_ok=True)

app = Flask(__name__)
# Set SECRET_KEY in the environment for any real deployment.
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "dev-only-change-me")
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # 5 MB uploads
MAX_ROWS = 20000
REQUIRED = FEATURES_NUM + FEATURES_CAT

FIELD_HELP = {
    "amount": "Transaction amount",
    "account_age_days": "Days since the sender's account was opened",
    "txn_count_24h": "Sender's transactions in the last 24 hours",
    "avg_amount_30d": "Sender's average transaction amount over 30 days",
    "unique_receivers_7d": "Distinct receivers in the last 7 days",
    "social_connections": "Friends or contacts linked to the sender's profile",
    "hour_of_day": "Hour of the transaction (0 to 23)",
    "is_international": "1 if cross-border, otherwise 0",
    "is_new_receiver": "1 if the sender never paid this receiver before",
    "is_round_amount": "1 if the amount is a round figure like 5000",
}


# ---------------------------------------------------------------- database
def get_db():
    if "db" not in g:
        g.db = sqlite3.connect(DB_PATH)
        g.db.row_factory = sqlite3.Row
    return g.db


@app.teardown_appcontext
def close_db(_exc):
    db = g.pop("db", None)
    if db:
        db.close()


def init_db():
    db = sqlite3.connect(DB_PATH)
    db.executescript("""
        CREATE TABLE IF NOT EXISTS users(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL,
            created_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS analyses(
            id TEXT PRIMARY KEY,
            user_id INTEGER NOT NULL,
            filename TEXT NOT NULL,
            model TEXT NOT NULL,
            total INTEGER NOT NULL,
            flagged INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY(user_id) REFERENCES users(id));
    """)
    db.commit()
    db.close()


init_db()


# ---------------------------------------------------------------- models
def slug(name):
    return name.replace(" ", "_").lower()


def load_metrics():
    path = os.path.join(MODELS_DIR, "metrics.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


_model_cache = {}


def get_model(name):
    if name not in _model_cache:
        path = os.path.join(MODELS_DIR, f"{slug(name)}.joblib")
        if not os.path.exists(path):
            return None
        _model_cache[name] = joblib.load(path)
    return _model_cache[name]


def run_prediction(df, model_name):
    model = get_model(model_name)
    X = df[REQUIRED].copy()
    for col in FEATURES_NUM:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    pred = model.predict(X)
    out = df.copy()
    out["prediction"] = ["is_laundering" if p == 1 else "not_laundering" for p in pred]
    if hasattr(model, "predict_proba"):
        out["risk_score"] = (model.predict_proba(X)[:, 1] * 100).round(1)
    return out


# ---------------------------------------------------------------- auth
@app.before_request
def load_user_and_csrf():
    g.user = None
    uid = session.get("user_id")
    if uid:
        g.user = get_db().execute("SELECT id, name, email FROM users WHERE id=?", (uid,)).fetchone()
    if "csrf" not in session:
        session["csrf"] = secrets.token_hex(16)
    if request.method == "POST":
        if not secrets.compare_digest(request.form.get("csrf", ""), session["csrf"]):
            abort(400, "Invalid form token. Reload the page and try again.")


@app.context_processor
def inject():
    return {"csrf_token": session.get("csrf", ""), "user": g.get("user")}


def login_required(view):
    @wraps(view)
    def wrapped(*a, **kw):
        if g.user is None:
            flash("Log in to continue.", "error")
            return redirect(url_for("login", next=request.path))
        return view(*a, **kw)
    return wrapped


@app.route("/")
def index():
    return render_template("index.html", metrics=load_metrics())


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        pw = request.form.get("password", "")
        if not name or "@" not in email:
            flash("Enter your name and a valid email address.", "error")
        elif len(pw) < 8:
            flash("Use a password with at least 8 characters.", "error")
        else:
            try:
                get_db().execute(
                    "INSERT INTO users(name,email,password_hash,created_at) VALUES(?,?,?,?)",
                    (name, email, generate_password_hash(pw), datetime.utcnow().isoformat()))
                get_db().commit()
                flash("Account created. Log in to start.", "ok")
                return redirect(url_for("login"))
            except sqlite3.IntegrityError:
                flash("An account with that email already exists.", "error")
    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        row = get_db().execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()
        if row and check_password_hash(row["password_hash"], request.form.get("password", "")):
            session.clear()
            session["user_id"] = row["id"]
            session["csrf"] = secrets.token_hex(16)
            nxt = request.args.get("next", "")
            return redirect(nxt if nxt.startswith("/") and not nxt.startswith("//") else url_for("upload"))
        flash("Email or password is incorrect.", "error")
    return render_template("login.html")


@app.route("/logout", methods=["POST"])
def logout():
    session.clear()
    return redirect(url_for("index"))


# ---------------------------------------------------------------- features
def model_choices():
    m = load_metrics()
    return (list(m["results"].keys()), m["best_model"]) if m else ([], None)


@app.route("/upload", methods=["GET", "POST"])
@login_required
def upload():
    names, best = model_choices()
    if not names:
        flash("No trained models found. Run python train_models.py first.", "error")
    if request.method == "POST" and names:
        f = request.files.get("file")
        model_name = request.form.get("model", best)
        if model_name not in names:
            model_name = best
        if not f or not f.filename.lower().endswith(".csv"):
            flash("Choose a .csv file.", "error")
            return render_template("upload.html", models=names, best=best, required=REQUIRED)
        try:
            df = pd.read_csv(f)
        except Exception:
            flash("That file could not be read as CSV.", "error")
            return render_template("upload.html", models=names, best=best, required=REQUIRED)
        missing = [c for c in REQUIRED if c not in df.columns]
        if missing:
            flash("Missing columns: " + ", ".join(missing), "error")
        elif df.empty:
            flash("The file has no rows.", "error")
        elif len(df) > MAX_ROWS:
            flash(f"Files are limited to {MAX_ROWS:,} rows.", "error")
        else:
            if "transaction_id" not in df.columns:
                df.insert(0, "transaction_id", [f"ROW{i+1}" for i in range(len(df))])
            out = run_prediction(df, model_name)
            aid = uuid.uuid4().hex
            out.to_csv(os.path.join(RESULTS_DIR, f"{aid}.csv"), index=False)
            flagged = int((out["prediction"] == "is_laundering").sum())
            get_db().execute(
                "INSERT INTO analyses(id,user_id,filename,model,total,flagged,created_at) VALUES(?,?,?,?,?,?,?)",
                (aid, g.user["id"], os.path.basename(f.filename), model_name, len(out), flagged,
                 datetime.utcnow().strftime("%Y-%m-%d %H:%M")))
            get_db().commit()
            return redirect(url_for("result", aid=aid))
    return render_template("upload.html", models=names, best=best, required=REQUIRED)


def own_analysis(aid):
    row = get_db().execute("SELECT * FROM analyses WHERE id=? AND user_id=?", (aid, g.user["id"])).fetchone()
    if not row:
        abort(404)
    return row


@app.route("/results/<aid>")
@login_required
def result(aid):
    row = own_analysis(aid)
    df = pd.read_csv(os.path.join(RESULTS_DIR, f"{aid}.csv"))
    only_flagged = request.args.get("view") == "flagged"
    shown = df[df["prediction"] == "is_laundering"] if only_flagged else df
    if "risk_score" in shown:
        shown = shown.sort_values("risk_score", ascending=False)
    check = None
    if TARGET in df.columns:
        actual = df[TARGET].astype(int)
        pred = (df["prediction"] == "is_laundering").astype(int)
        tp = int(((actual == 1) & (pred == 1)).sum())
        fp = int(((actual == 0) & (pred == 1)).sum())
        fn = int(((actual == 1) & (pred == 0)).sum())
        check = {"accuracy": round(float((actual == pred).mean()) * 100, 1),
                 "precision": round(tp / (tp + fp) * 100, 1) if tp + fp else 0.0,
                 "recall": round(tp / (tp + fn) * 100, 1) if tp + fn else 0.0,
                 "tp": tp, "fp": fp, "fn": fn}
    cols = ["transaction_id", "amount", "channel", "txn_count_24h", "unique_receivers_7d",
            "risk_score", "prediction"]
    cols = [c for c in cols if c in shown.columns]
    return render_template("results.html", a=row, rows=shown[cols].head(300).to_dict("records"),
                           cols=cols, shown_n=len(shown), only_flagged=only_flagged, check=check)


@app.route("/results/<aid>/download")
@login_required
def download(aid):
    row = own_analysis(aid)
    return send_file(os.path.join(RESULTS_DIR, f"{aid}.csv"), as_attachment=True,
                     download_name=f"predictions_{row['filename']}")


@app.route("/history")
@login_required
def history():
    rows = get_db().execute("SELECT * FROM analyses WHERE user_id=? ORDER BY created_at DESC",
                            (g.user["id"],)).fetchall()
    return render_template("history.html", rows=rows)


@app.route("/single", methods=["GET", "POST"])
@login_required
def single():
    names, best = model_choices()
    verdict, values = None, {}
    if request.method == "POST" and names:
        values = {k: request.form.get(k, "").strip() for k in REQUIRED}
        model_name = request.form.get("model", best)
        if model_name not in names:
            model_name = best
        try:
            row = {k: float(values[k]) for k in FEATURES_NUM}
            row.update({k: values[k] for k in FEATURES_CAT})
            res = run_prediction(pd.DataFrame([row]), model_name).iloc[0]
            verdict = {"label": res["prediction"], "score": res.get("risk_score"), "model": model_name}
        except ValueError:
            flash("Every numeric field needs a number.", "error")
    return render_template("single.html", models=names, best=best, verdict=verdict, values=values,
                           nums=FEATURES_NUM, help=FIELD_HELP, channels=CHANNELS, types=ACCOUNT_TYPES)


@app.route("/models")
def models_page():
    return render_template("models.html", metrics=load_metrics())


@app.route("/sample")
def sample():
    return send_file(os.path.join(BASE, "data", "sample_upload.csv"), as_attachment=True)


if __name__ == "__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1")
