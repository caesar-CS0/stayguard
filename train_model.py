"""StayGuard - entraînement et évaluation des modèles de prédiction d'annulation.

Usage :
    python train_model.py                       # avec réglage des hyperparamètres
    python train_model.py --fast                # sans réglage (plus rapide)
    python train_model.py --data chemin/vers/fichier.csv   # autre fichier CSV

Sorties (dossier model/) :
    stayguard_model.joblib   pipeline complet (prétraitement + meilleur modèle)
    metadata.json            métriques, seuils, statistiques pour l'application
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from common import (
    CATEGORICAL,
    FEATURES,
    MONTHS,
    NUMERIC,
    NUMERIC_BASE,
    TARGET,
    add_features,
)

warnings.filterwarnings("ignore")
SEED = 42
N_COUNTRIES = 25  # pays les plus fréquents conservés, les autres -> "Autre"

# Colonnes écartées (voir cahier des charges)
LEAKAGE = ["reservation_status", "reservation_status_date"]  # révèlent la cible
OTHER_DROPPED = [
    "company",             # ~94 % de valeurs manquantes
    "agent",               # forte cardinalité
    "assigned_room_type",  # connue seulement à l'arrivée
    "arrival_date_year",
    "arrival_date_week_number",
    "arrival_date_day_of_month",
]


# ----------------------------------------------------------------- données
def load_and_clean(path: Path):
    raw = pd.read_csv(path)
    info = {"lignes_brutes": int(len(raw)), "colonnes_brutes": int(raw.shape[1])}
    info["taux_annulation_brut"] = float(raw[TARGET].mean())

    df = raw.drop(columns=LEAKAGE + OTHER_DROPPED)
    df = df.drop_duplicates()
    info["apres_doublons"] = int(len(df))

    df["children"] = df["children"].fillna(0)
    df["country"] = df["country"].fillna("Inconnu")

    n_before = len(df)
    df = df[(df["adults"] + df["children"] + df["babies"]) > 0]
    info["sans_voyageur_supprimees"] = int(n_before - len(df))

    n_before = len(df)
    df = df[(df["adr"] >= 0) & (df["adr"] <= 1000)]
    info["tarifs_aberrants_supprimes"] = int(n_before - len(df))

    top = df["country"].value_counts().head(N_COUNTRIES).index.tolist()
    df["country"] = df["country"].where(df["country"].isin(top), "Autre")

    df = add_features(df).reset_index(drop=True)
    info["lignes_finales"] = int(len(df))
    info["taux_annulation"] = float(df[TARGET].mean())
    return df, info, top


# ------------------------------------------------------------------ modèles
def make_preprocessor():
    return ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ]
    )


def make_models():
    return {
        "Régression logistique": LogisticRegression(max_iter=1000),
        "Arbre de décision": DecisionTreeClassifier(random_state=SEED),
        "Forêt aléatoire": RandomForestClassifier(
            n_estimators=150, min_samples_leaf=3, n_jobs=-1, random_state=SEED
        ),
        "Gradient Boosting": HistGradientBoostingClassifier(random_state=SEED),
    }


# grille de recherche, nombre d'essais
SEARCH = {
    "Régression logistique": ({"clf__C": [0.1, 1, 10]}, 3),
    "Arbre de décision": (
        {"clf__max_depth": [6, 8, 10, 14], "clf__min_samples_leaf": [5, 10, 25, 50]}, 5),
    "Forêt aléatoire": (
        {"clf__n_estimators": [100, 150], "clf__max_depth": [14, 20],
         "clf__min_samples_leaf": [3, 5, 10]}, 3),
    "Gradient Boosting": (
        {"clf__learning_rate": [0.05, 0.1, 0.2], "clf__max_iter": [150, 300],
         "clf__max_leaf_nodes": [31, 63]}, 4),
}


# ---------------------------------------------------------------- évaluation
def evaluate(y_true, proba, threshold=0.5):
    pred = (proba >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
    }


def best_threshold(y_true, proba):
    p, r, t = precision_recall_curve(y_true, proba)
    f1 = 2 * p * r / (p + r + 1e-12)
    return float(t[int(np.nanargmax(f1[:-1]))])


def roc_points(y_true, proba, n=150):
    fpr, tpr, _ = roc_curve(y_true, proba)
    idx = np.unique(np.linspace(0, len(fpr) - 1, n).astype(int))
    return {"fpr": fpr[idx].round(4).tolist(), "tpr": tpr[idx].round(4).tolist()}


# --------------------------------------------------------- stats dashboard
def dashboard_stats(df: pd.DataFrame) -> dict:
    def rate(by, order=None, min_n=0, top=None):
        g = df.groupby(by, observed=True)[TARGET].agg(["mean", "size"])
        g = g[g["size"] >= min_n]
        if order is not None:
            g = g.reindex([o for o in order if o in g.index])
        elif top:
            g = g.sort_values("size", ascending=False).head(top)
        return {
            "labels": [str(i) for i in g.index],
            "rate": (g["mean"] * 100).round(1).tolist(),
            "count": g["size"].astype(int).tolist(),
        }

    lead_bins = pd.cut(
        df["lead_time"], [-1, 7, 30, 90, 180, 365, 10000],
        labels=["0-7 j", "8-30 j", "31-90 j", "91-180 j", "181-365 j", "> 365 j"],
    )
    requests = df["total_of_special_requests"].clip(upper=3).map(
        {0: "0", 1: "1", 2: "2", 3: "3 ou plus"})
    d2 = df.assign(lead_bin=lead_bins, requests=requests)

    def rate2(col, order):
        g = d2.groupby(col, observed=True)[TARGET].agg(["mean", "size"]).reindex(order)
        return {"labels": order, "rate": (g["mean"] * 100).round(1).tolist(),
                "count": g["size"].astype(int).tolist()}

    return {
        "month": rate("arrival_date_month", order=MONTHS),
        "hotel": rate("hotel"),
        "deposit_type": rate("deposit_type"),
        "market_segment": rate("market_segment", min_n=300),
        "country": rate("country", min_n=500, top=10),
        "lead_time": rate2("lead_bin", ["0-7 j", "8-30 j", "31-90 j", "91-180 j", "181-365 j", "> 365 j"]),
        "special_requests": rate2("requests", ["0", "1", "2", "3 ou plus"]),
    }


class Encoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return super().default(o)


# --------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/hotel_bookings-2.csv")
    ap.add_argument("--out", default="model")
    ap.add_argument("--fast", action="store_true", help="pas de réglage d'hyperparamètres")
    ap.add_argument("--tune-rows", type=int, default=15000,
                    help="lignes utilisées pour la recherche d'hyperparamètres")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print("1) Chargement et nettoyage")
    df, info, countries = load_and_clean(Path(args.data))
    for k, v in info.items():
        print(f"   {k}: {v}")

    print("2) Découpage 60 % apprentissage / 30 % validation / 10 % test (stratifié)")
    X, y = df[FEATURES], df[TARGET]
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=0.10, stratify=y, random_state=SEED)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=1 / 3, stratify=y_tmp, random_state=SEED)
    split = {"train": len(X_train), "val": len(X_val), "test": len(X_test)}
    print("  ", split)

    print("3) Entraînement et comparaison des modèles")
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    results, fitted, rocs = [], {}, {}
    for name, clf in make_models().items():
        ts = time.time()
        pipe = Pipeline([("prep", make_preprocessor()), ("clf", clf)])
        best_params = {}
        if not args.fast:
            grid, n_iter = SEARCH[name]
            n_iter = min(n_iter, int(np.prod([len(v) for v in grid.values()])))
            sub = X_train.sample(min(args.tune_rows, len(X_train)), random_state=SEED)
            search = RandomizedSearchCV(
                pipe, grid, n_iter=n_iter, cv=cv, scoring="roc_auc",
                n_jobs=1, random_state=SEED, refit=False)
            search.fit(sub, y_train.loc[sub.index])
            best_params = search.best_params_
            pipe.set_params(**best_params)
        pipe.fit(X_train, y_train)

        proba_val = pipe.predict_proba(X_val)[:, 1]
        thr = best_threshold(y_val, proba_val)
        m05 = evaluate(y_val, proba_val, 0.5)
        mopt = evaluate(y_val, proba_val, thr)
        results.append({
            "name": name,
            "params": {k.replace("clf__", ""): v for k, v in best_params.items()},
            "threshold": thr,
            "roc_auc": m05["roc_auc"], "pr_auc": m05["pr_auc"],
            "f1_at_0.5": m05["f1"],
            "accuracy": mopt["accuracy"], "precision": mopt["precision"],
            "recall": mopt["recall"], "f1": mopt["f1"],
        })
        fitted[name] = pipe
        rocs[name] = roc_points(y_val, proba_val)
        print(f"   {name:<22} AUC={m05['roc_auc']:.4f}  F1(seuil {thr:.2f})={mopt['f1']:.4f}"
              f"  ({time.time() - ts:.0f}s)")

    best = max(results, key=lambda r: r["roc_auc"])
    best_name, thr = best["name"], best["threshold"]
    best_pipe = fitted[best_name]
    print(f"4) Meilleur modèle (AUC-ROC validation) : {best_name}, seuil F1 = {thr:.3f}")

    # évaluation finale, une seule fois, sur le jeu de test
    proba_test = best_pipe.predict_proba(X_test)[:, 1]
    test_metrics = evaluate(y_test, proba_test, thr)
    tn, fp, fn, tp = confusion_matrix(y_test, (proba_test >= thr).astype(int)).ravel()
    print("   Test :", {k: round(v, 4) for k, v in test_metrics.items()})

    print("5) Importance des variables (permutation, jeu de validation)")
    s = X_val.sample(min(5000, len(X_val)), random_state=SEED)
    imp = permutation_importance(
        best_pipe, s, y_val.loc[s.index], scoring="roc_auc",
        n_repeats=3, random_state=SEED, n_jobs=1)
    order = np.argsort(imp.importances_mean)[::-1][:15]
    importance = [{"feature": FEATURES[i], "importance": float(imp.importances_mean[i])}
                  for i in order]

    # valeurs de référence (réservation « typique ») pour l'application
    defaults = {c: float(df[c].median()) for c in NUMERIC_BASE}
    for c in ["lead_time", "adults", "stays_in_weekend_nights", "stays_in_week_nights",
              "children", "babies", "is_repeated_guest", "previous_cancellations",
              "previous_bookings_not_canceled", "booking_changes", "days_in_waiting_list",
              "required_car_parking_spaces", "total_of_special_requests"]:
        defaults[c] = int(round(defaults[c]))
    defaults["adr"] = round(defaults["adr"], 0)
    for c in CATEGORICAL:
        defaults[c] = df[c].mode().iloc[0]

    meta = {
        "model_name": best_name,
        "threshold": thr,
        "data_info": info,
        "split": split,
        "countries": countries,
        "categories": {c: sorted(df[c].unique().tolist()) for c in CATEGORICAL},
        "defaults": defaults,
        "models": results,
        "test": test_metrics,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "roc_validation": rocs,
        "importance": importance,
        "stats": dashboard_stats(df),
    }
    joblib.dump(best_pipe, out / "stayguard_model.joblib", compress=3)
    (out / "metadata.json").write_text(
        json.dumps(meta, cls=Encoder, ensure_ascii=False, indent=1), encoding="utf-8")
    size = (out / "stayguard_model.joblib").stat().st_size / 1e6
    print(f"6) Modèle sauvegardé ({size:.1f} Mo). Terminé en {time.time() - t0:.0f} s.")


if __name__ == "__main__":
    main()