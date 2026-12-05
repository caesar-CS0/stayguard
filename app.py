"""StayGuard - application Streamlit de prédiction des annulations de réservations.

Lancement :  streamlit run app.py
(il faut d'abord avoir exécuté  python train_model.py  pour créer le dossier model/)
"""
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from cycler import cycler
from matplotlib.colors import LinearSegmentedColormap

from common import (
    FEATURES,
    HIGH_RISK,
    INPUT_COLUMNS,
    LOW_RISK,
    MONTHS,
    add_features,
    risk_level,
)

st.set_page_config(page_title="StayGuard", page_icon="🛡️", layout="wide")

APP_DIR = Path(__file__).parent
MODEL_DIR = APP_DIR / "model"
CSV_NAME = "hotel_bookings-2.csv"   # le CSV est dans le même dossier que app.py

# ------------------------------------------------------------------ charte graphique
NAVY = "#0F172A"      # bleu marine de la barre latérale
TEAL = "#14B8A6"      # couleur d'accent 1 : turquoise (graphiques, repères)
TEAL_DARK = "#0F766E"  # version foncée du turquoise (boutons, texte)
AMBER = "#F59E0B"     # couleur d'accent 2 : ambre (contraste chaud)
INK = "#0F172A"
TRICOLOR = LinearSegmentedColormap.from_list("stayguard", ["#F0FDFA", TEAL, NAVY])
MUTED = "#64748B"
LINE = "#E2E8F0"
CARD_HEIGHT = 740  # hauteur commune des trois blocs du formulaire (px)
RISK_STYLE = {
    "faible": {"color": "#15803D", "bg": "#DCFCE7", "title": "Risque faible"},
    "moyen": {"color": "#B45309", "bg": "#FEF3C7", "title": "Risque moyen"},
    "élevé": {"color": "#B91C1C", "bg": "#FEE2E2", "title": "Risque élevé"},
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#CBD5E1",
    "axes.labelcolor": "#475569",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "axes.titleweight": "bold",
    "axes.titlecolor": INK,
    "axes.titlesize": 11,
    "axes.titlelocation": "left",
    "axes.prop_cycle": cycler(color=[TEAL, AMBER, "#3B82F6", "#94A3B8"]),
    "grid.color": LINE,
    "grid.linewidth": 0.8,
    "xtick.color": "#475569",
    "ytick.color": "#475569",
    "legend.frameon": False,
})

CSS = """
<style>
#MainMenu, footer, [data-testid="stAppDeployButton"], .stDeployButton {display: none !important;}
header[data-testid="stHeader"] {background: transparent;}
.block-container {padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1180px;}

/* En-tête de page */
.hero {background: linear-gradient(120deg, #0F172A 0%, #16233B 60%, #134E4A 100%);
       border-radius: 16px; padding: 28px 32px; margin-bottom: 22px; color: #fff;
       border-bottom: 4px solid #F59E0B; box-shadow: 0 6px 18px rgba(15,23,42,.25);}
.hero h1 {margin: 0; padding: 0; font-size: 1.9rem; font-weight: 700; color: #fff;}
.hero p {margin: 6px 0 0 0; font-size: 1rem; color: #99F6E4;}

/* Titres de section */
.section-title {display: flex; align-items: center; gap: 10px; margin: 2px 0 14px 0;
                font-size: 1.05rem; font-weight: 700; color: #0F172A;}
.section-title .dot {width: 30px; height: 30px; border-radius: 8px; background: #CCFBF1;
                     display: inline-flex; align-items: center; justify-content: center;
                     font-size: 1rem;}
h2, h3 {color: #0F172A;}

/* Cartes avec bordure (conteneurs Streamlit) */
[data-testid="stVerticalBlockBorderWrapper"] {background: #fff; border-radius: 14px;
    border-color: #E2E8F0 !important; box-shadow: 0 1px 3px rgba(15,23,42,.05);}

/* Cartes indicateurs */
.kpi {height: 112px; box-sizing: border-box; display: flex; flex-direction: column;
      justify-content: center; overflow: hidden;
      background: #fff; border: 1px solid #E2E8F0; border-radius: 14px; padding: 14px 18px;
      box-shadow: 0 1px 3px rgba(15,23,42,.05);}
.kpi .kpi-label {font-size: .78rem; font-weight: 600; letter-spacing: .04em;
                 text-transform: uppercase; color: #64748B;}
.kpi .kpi-value {font-size: 1.6rem; font-weight: 700; color: #0F172A; margin-top: 4px;
                 white-space: nowrap;}
.kpi .kpi-value.text {font-size: 1.25rem; line-height: 1.2; white-space: normal;}
.kpi .kpi-sub {font-size: .8rem; color: #64748B; margin-top: 2px;}

/* Résultat de la prédiction */
.res-card {background: #fff; border: 1px solid #E2E8F0; border-radius: 16px; padding: 22px 24px;
           box-shadow: 0 4px 14px rgba(15,23,42,.06); height: 100%;}
.res-label {font-size: .8rem; font-weight: 600; letter-spacing: .05em;
            text-transform: uppercase; color: #64748B;}
.res-value {font-size: 3.4rem; font-weight: 800; line-height: 1.1; margin: 6px 0 10px 0;}
.badge {display: inline-block; padding: 4px 12px; border-radius: 999px;
        font-size: .85rem; font-weight: 700;}
.res-sub {font-size: .82rem; color: #64748B; margin-top: 12px;}
.reco {font-size: 1rem; color: #0F172A; line-height: 1.5; margin-bottom: 20px;}
.reco b {font-weight: 700;}
.gauge {position: relative; margin: 26px 0 6px 0;}
.gauge-track {display: flex; height: 14px; border-radius: 999px; overflow: hidden;}
.gauge-track div {height: 100%;}
.gauge-marker {position: absolute; top: -6px; width: 4px; height: 26px; background: #0F172A;
               border-radius: 2px; transform: translateX(-50%); box-shadow: 0 0 0 2px #fff;}
.gauge-scale {display: flex; justify-content: space-between; font-size: .75rem;
              color: #64748B; margin-top: 6px;}
.gauge-note {font-size: .78rem; color: #64748B; margin-top: 10px;}

/* Barre latérale */
section[data-testid="stSidebar"] {background: #0F172A; border-right: none;}
section[data-testid="stSidebar"][aria-expanded="true"] {min-width: 264px; max-width: 264px;}
section[data-testid="stSidebar"] > div:first-child {padding-top: 0.5rem;}
section[data-testid="stSidebar"] * {color: #CBD5E1;}
.brand-name {font-size: 1.45rem; font-weight: 800; letter-spacing: -.01em;
             color: #F8FAFC !important; margin-top: 6px;}
.brand-name span {color: #2DD4BF !important;}
.brand-sub {font-size: .78rem; color: #94A3B8 !important; margin: 2px 0 22px 0;
            padding-bottom: 18px; border-bottom: 1px solid #1E293B;}
.side-section {font-size: .68rem; font-weight: 700; letter-spacing: .12em;
               text-transform: uppercase; color: #64748B !important; margin: 0 0 8px 6px;}

/* Menu de navigation : boutons-pastilles (aucun bouton radio) */
section[data-testid="stSidebar"] .stButton,
section[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.stButton) {
    width: 100% !important;}
section[data-testid="stSidebar"] .stButton > button {
    width: 100% !important; height: 48px; min-height: 48px; box-sizing: border-box;
    justify-content: flex-start; align-items: center; gap: 12px; text-align: left;
    padding: 0 14px; border-radius: 12px; border: 1px solid transparent;
    background: transparent; color: #CBD5E1; font-weight: 500; box-shadow: none;
    transition: all .18s ease;}
section[data-testid="stSidebar"] .stButton > button p {
    margin: 0; font-size: .95rem; font-weight: inherit; color: inherit !important;}
section[data-testid="stSidebar"] .stButton > button:hover {
    background: rgba(245,158,11,.14); border-color: rgba(245,158,11,.35);
    color: #FDE68A;}
section[data-testid="stSidebar"] .stButton > button:hover p {color: #FDE68A !important;}

/* Contenu (icône + texte) toujours aligné à gauche, blocs de même taille */
section[data-testid="stSidebar"] .stButton > button {justify-content: flex-start !important;}
section[data-testid="stSidebar"] .stButton > button > div,
section[data-testid="stSidebar"] .stButton > button [data-testid="stMarkdownContainer"] {
    display: flex; justify-content: flex-start !important; align-items: center;
    text-align: left !important; width: auto; margin: 0;}
section[data-testid="stSidebar"] .stButton > button [data-testid="stMarkdownContainer"] {flex: 1 1 auto;}
section[data-testid="stSidebar"] .stButton > button p {text-align: left !important;}

/* Page active : pastille turquoise avec un point ambre lumineux */
section[data-testid="stSidebar"] .stButton > button[kind="primary"],
section[data-testid="stSidebar"] .stButton > button[data-testid="stBaseButton-primary"],
section[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover,
section[data-testid="stSidebar"] .stButton > button[data-testid="stBaseButton-primary"]:hover {
    background: linear-gradient(90deg, rgba(20,184,166,.42), rgba(20,184,166,.08));
    border-color: rgba(45,212,191,.5); color: #F8FAFC; font-weight: 700;
    box-shadow: 0 4px 14px rgba(20,184,166,.18); transform: none;}
section[data-testid="stSidebar"] .stButton > button[kind="primary"] p,
section[data-testid="stSidebar"] .stButton > button[data-testid="stBaseButton-primary"] p {
    color: #F8FAFC !important;}
section[data-testid="stSidebar"] .stButton > button[kind="primary"]::after,
section[data-testid="stSidebar"] .stButton > button[data-testid="stBaseButton-primary"]::after {
    content: ""; margin-left: auto; width: 7px; height: 7px; border-radius: 50%;
    background: #F59E0B; box-shadow: 0 0 8px 1px #F59E0B;}

/* Bloc d'information sur le modèle */
.side-info {margin-top: 28px; padding: 14px 12px; border-radius: 14px;
            background: #162033; border: 1px solid #1E293B;}
.side-status {display: flex; align-items: center; gap: 8px; font-size: .7rem; font-weight: 700;
              letter-spacing: .1em; text-transform: uppercase; color: #94A3B8 !important;
              margin: 0 0 8px 6px;}
.side-status .dot {width: 8px; height: 8px; border-radius: 50%; background: #22C55E;
                   box-shadow: 0 0 0 3px rgba(34,197,94,.22);}
.side-row {display: flex; justify-content: space-between; align-items: baseline;
           font-size: .8rem; padding: 5px 6px;}
.side-row .k {color: #94A3B8 !important;}
.side-row .v {color: #F1F5F9 !important; font-weight: 600;}

/* Bouton principal */
[data-testid="stFormSubmitButton"] button {width: 100%; height: 3rem; font-size: 1.05rem;
    font-weight: 700; border-radius: 12px; background: #0F766E; border: none; color: #fff;
    border-bottom: 3px solid #F59E0B;}
[data-testid="stFormSubmitButton"] button:hover {background: #0F172A; color: #fff;}

/* Champs */
[data-testid="stForm"] {border: none; padding: 0;}
label[data-testid="stWidgetLabel"] p {font-size: .85rem; font-weight: 600; color: #334155;}

/* Trois couleurs partout : marine #0F172A, turquoise #14B8A6, ambre #F59E0B */
a {color: #0F766E !important;}
a:hover {color: #F59E0B !important;}
[data-baseweb="select"] > div:focus-within, [data-baseweb="input"]:focus-within,
[data-baseweb="base-input"]:focus-within {
    border-color: #14B8A6 !important; box-shadow: 0 0 0 1px #14B8A6 !important;}
[data-testid="stNumberInput"] button:hover {background: #14B8A6 !important; color: #fff !important;}
.section-title {border-left: 4px solid #F59E0B; padding-left: 10px;}
hr {border-color: #E2E8F0;}
</style>
"""

# ------------------------------------------------------------ libellés français
MONTHS_FR = dict(zip(MONTHS, [
    "Janvier", "Février", "Mars", "Avril", "Mai", "Juin",
    "Juillet", "Août", "Septembre", "Octobre", "Novembre", "Décembre"]))
MONTHS_SHORT = dict(zip(MONTHS, [
    "Janv", "Févr", "Mars", "Avr", "Mai", "Juin",
    "Juil", "Août", "Sept", "Oct", "Nov", "Déc"]))
HOTELS = {"City Hotel": "Hôtel de ville (Lisbonne)",
          "Resort Hotel": "Hôtel de villégiature (Algarve)"}
DEPOSIT = {"No Deposit": "Sans dépôt", "Non Refund": "Dépôt non remboursable",
           "Refundable": "Dépôt remboursable"}
CUSTOMER = {"Transient": "Individuel", "Transient-Party": "Individuel (groupe)",
            "Contract": "Contrat", "Group": "Groupe"}
MEAL = {"BB": "Petit-déjeuner (BB)", "HB": "Demi-pension (HB)",
        "FB": "Pension complète (FB)", "SC": "Sans repas (SC)", "Undefined": "Non défini"}
SEGMENT = {"Online TA": "Agence en ligne", "Offline TA/TO": "Agence / voyagiste hors ligne",
           "Direct": "Direct", "Corporate": "Entreprise", "Groups": "Groupes",
           "Complementary": "Offre gratuite", "Aviation": "Aviation", "Undefined": "Non défini"}
CHANNEL = {"TA/TO": "Agence / voyagiste", "Direct": "Direct", "Corporate": "Entreprise",
           "GDS": "GDS", "Undefined": "Non défini"}
COUNTRY = {"PRT": "Portugal", "GBR": "Royaume-Uni", "FRA": "France", "ESP": "Espagne",
           "DEU": "Allemagne", "ITA": "Italie", "IRL": "Irlande", "BEL": "Belgique",
           "BRA": "Brésil", "NLD": "Pays-Bas", "USA": "États-Unis", "CHE": "Suisse",
           "AUT": "Autriche", "SWE": "Suède", "CHN": "Chine", "POL": "Pologne",
           "RUS": "Russie", "NOR": "Norvège", "ROU": "Roumanie", "FIN": "Finlande",
           "DNK": "Danemark", "ISR": "Israël", "AUS": "Australie", "LUX": "Luxembourg",
           "TUR": "Turquie", "Autre": "Autre pays", "Inconnu": "Inconnu"}

DISPLAY = {
    "hotel": HOTELS, "arrival_date_month": MONTHS_FR, "deposit_type": DEPOSIT,
    "customer_type": CUSTOMER, "meal": MEAL, "market_segment": SEGMENT,
    "distribution_channel": CHANNEL, "country": COUNTRY,
}

FEATURE_LABELS = {
    "lead_time": "Délai de réservation",
    "stays_in_weekend_nights": "Nuits de week-end",
    "stays_in_week_nights": "Nuits en semaine",
    "adults": "Adultes", "children": "Enfants", "babies": "Bébés",
    "is_repeated_guest": "Client déjà venu",
    "previous_cancellations": "Annulations passées",
    "previous_bookings_not_canceled": "Réservations passées maintenues",
    "booking_changes": "Modifications de la réservation",
    "days_in_waiting_list": "Jours en liste d'attente",
    "adr": "Tarif journalier moyen",
    "required_car_parking_spaces": "Places de parking",
    "total_of_special_requests": "Demandes spéciales",
    "total_nights": "Durée du séjour", "total_guests": "Nombre de voyageurs",
    "hotel": "Hôtel", "arrival_date_month": "Mois d'arrivée", "meal": "Repas",
    "country": "Pays", "market_segment": "Segment de marché",
    "distribution_channel": "Canal de distribution", "deposit_type": "Type de dépôt",
    "customer_type": "Type de client", "reserved_room_type": "Type de chambre",
}

RECOMMENDATIONS = {
    "faible": "Réservation stable : aucune action particulière n'est nécessaire.",
    "moyen": "À surveiller : envoyer un rappel de confirmation avant l'arrivée.",
    "élevé": "Risque élevé : demander une confirmation ou un acompte, et en tenir "
             "compte dans la gestion de l'occupation (surréservation prudente).",
}


def label(mapping):
    return lambda x: mapping.get(x, x)


def show_value(col, value):
    if col in DISPLAY:
        return DISPLAY[col].get(value, value)
    if col == "is_repeated_guest":
        return "Oui" if value else "Non"
    return value


# --------------------------------------------------------------- éléments d'interface
def page_header(title, subtitle):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>',
                unsafe_allow_html=True)


TONES = {"teal": "#CCFBF1", "amber": "#FEF3C7", "navy": "#0F172A"}


def section(title, icon="", tone="teal"):
    dot = (f'<span class="dot" style="background:{TONES[tone]}">{icon}</span>'
           if icon else "")
    st.markdown(f'<div class="section-title">{dot}{title}</div>', unsafe_allow_html=True)


def kpi(col, name, value, sub="", accent=TEAL, text=False):
    sub_html = f'<div class="kpi-sub">{sub}</div>' if sub else ""
    cls = "kpi-value text" if text else "kpi-value"
    col.markdown(
        f'<div class="kpi" style="border-top:4px solid {accent}">'
        f'<div class="kpi-label">{name}</div>'
        f'<div class="{cls}">{value}</div>{sub_html}</div>',
        unsafe_allow_html=True)


def result_value_card(p, level, avg):
    s = RISK_STYLE[level]
    return (
        '<div class="res-card" style="border-top:4px solid #14B8A6">'
        '<div class="res-label">Risque d\'annulation</div>'
        f'<div class="res-value" style="color:{s["color"]}">{p:.0%}</div>'
        f'<span class="badge" style="background:{s["bg"]};color:{s["color"]}">{s["title"]}</span>'
        f'<div class="res-sub">Taux d\'annulation moyen dans la base : {avg:.0%}</div>'
        '</div>')


def result_reco_card(p, level):
    s = RISK_STYLE[level]
    low, high = LOW_RISK * 100, HIGH_RISK * 100
    pos = min(max(p, 0.0), 1.0) * 100
    return (
        '<div class="res-card" style="border-top:4px solid #F59E0B">'
        f'<div class="reco"><b style="color:{s["color"]}">Niveau de risque : {level}.</b> '
        f'{RECOMMENDATIONS[level]}</div>'
        '<div class="gauge"><div class="gauge-track">'
        f'<div style="width:{low}%;background:#86EFAC"></div>'
        f'<div style="width:{high - low}%;background:#FCD34D"></div>'
        f'<div style="width:{100 - high}%;background:#FCA5A5"></div>'
        '</div>'
        f'<div class="gauge-marker" style="left:{pos}%"></div></div>'
        '<div class="gauge-scale"><span>0 %</span>'
        f'<span>{LOW_RISK:.0%}</span><span>{HIGH_RISK:.0%}</span><span>100 %</span></div>'
        f'<div class="gauge-note">Seuils : faible &lt; {LOW_RISK:.0%} ≤ moyen &lt; '
        f'{HIGH_RISK:.0%} ≤ élevé. C\'est une estimation statistique, pas une certitude.</div>'
        '</div>')


def show_fig(fig):
    st.pyplot(fig)
    plt.close(fig)


# ------------------------------------------------------------------ chargement
@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_DIR / "stayguard_model.joblib")
    meta = json.loads((MODEL_DIR / "metadata.json").read_text(encoding="utf-8"))
    return model, meta

def find_csv():
    """Cherche le fichier CSV dans le dossier de l'application (puis dans data/)."""
    for folder in (APP_DIR, APP_DIR / "data"):
        path = folder / CSV_NAME
        if path.is_file():
            return path
    for folder in (APP_DIR, APP_DIR / "data"):
        for path in sorted(folder.glob("hotel_bookings*.csv")):
            return path
    return None

@st.cache_data(show_spinner="Lecture du fichier CSV…")
def load_dataset(path: str) -> pd.DataFrame:
    """Importe le fichier CSV depuis votre dossier (aucune connexion internet)."""
    return pd.read_csv(path)


def fmt(n) -> str:
    return f"{int(n):,}".replace(",", " ")

def predict(model, base: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(add_features(base)[FEATURES])[:, 1]


def local_effects(model, base, p, defaults, top=5):
    """Effet approximatif de chaque critère : écart de risque entre la valeur saisie
    et la valeur d'une réservation de référence (les autres critères restent identiques)."""
    alts = []
    for col in INPUT_COLUMNS:
        alt = base.copy()
        alt[col] = defaults[col]
        alts.append(alt)
    probs = predict(model, pd.concat(alts, ignore_index=True))
    rows = [(col, p - float(pr)) for col, pr in zip(INPUT_COLUMNS, probs)]
    rows = [r for r in rows if abs(r[1]) >= 0.005]
    rows.sort(key=lambda r: abs(r[1]), reverse=True)
    return rows[:top]


def index_of(options, value):
    return options.index(value) if value in options else 0


def effects_chart(effects, base):
    names = [f"{FEATURE_LABELS[c]}\n({show_value(c, base.iloc[0][c])})" for c, _ in effects]
    vals = [e * 100 for _, e in effects]
    colors = ["#DC2626" if v > 0 else "#16A34A" for v in vals]
    fig, ax = plt.subplots(figsize=(7.2, 0.75 * len(vals) + 1.0))
    ypos = list(range(len(vals)))[::-1]
    ax.barh(ypos, vals, color=colors, height=0.6)
    ax.set_yticks(ypos, names, fontsize=8.5)
    ax.axvline(0, color="#94A3B8", linewidth=1)
    span = max(abs(v) for v in vals)
    for y, v in zip(ypos, vals):
        ax.text(v + (span * 0.03 if v >= 0 else -span * 0.03), y,
                f"{'+' if v > 0 else ''}{v:.1f} pts", va="center",
                ha="left" if v >= 0 else "right", fontsize=8.5, color=INK)
    ax.set_xlim(-span * 1.35, span * 1.35)
    ax.set_xlabel("Effet sur le risque d'annulation (points de pourcentage)", fontsize=9)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    show_fig(fig)


# ---------------------------------------------------------------- page Prédiction
def page_prediction(model, meta):
    d, cats = meta["defaults"], meta["categories"]
    page_header("Prédire le risque d'annulation",
                "Saisissez les informations d'une réservation, puis cliquez sur « Prédire ».")

    months = [m for m in MONTHS if m in cats["arrival_date_month"]]
    with st.form("reservation", border=False):
        c1, c2, c3 = st.columns(3)
        with c1:
            with st.container(border=True, height=CARD_HEIGHT):
                section("Séjour", "🏨")
                hotel = st.selectbox("Hôtel", cats["hotel"],
                                     index=index_of(cats["hotel"], d["hotel"]),
                                     format_func=label(HOTELS))
                month = st.selectbox("Mois d'arrivée", months,
                                     index=index_of(months, d["arrival_date_month"]),
                                     format_func=label(MONTHS_FR))
                lead_time = st.number_input("Délai de réservation (jours avant l'arrivée)",
                                            0, 750, int(d["lead_time"]))
                weekend = st.number_input("Nuits de week-end", 0, 20,
                                          int(d["stays_in_weekend_nights"]))
                week = st.number_input("Nuits en semaine", 0, 40,
                                       int(d["stays_in_week_nights"]))
                adr = st.number_input("Tarif journalier moyen (€)", 0.0, 1000.0,
                                      float(d["adr"]), step=5.0)
                requests = st.number_input("Demandes spéciales", 0, 5,
                                           int(d["total_of_special_requests"]))
                parking = st.number_input("Places de parking demandées", 0, 3,
                                          int(d["required_car_parking_spaces"]))
        with c2:
            with st.container(border=True, height=CARD_HEIGHT):
                section("Voyageurs", "👥", tone="amber")
                adults = st.number_input("Adultes", 0, 10, int(d["adults"]))
                children = st.number_input("Enfants", 0, 10, int(d["children"]))
                babies = st.number_input("Bébés", 0, 5, int(d["babies"]))
                country = st.selectbox("Pays d'origine", cats["country"],
                                       index=index_of(cats["country"], d["country"]),
                                       format_func=label(COUNTRY))
                customer = st.selectbox("Type de client", cats["customer_type"],
                                        index=index_of(cats["customer_type"],
                                                       d["customer_type"]),
                                        format_func=label(CUSTOMER))
                repeated = st.checkbox("Client déjà venu", value=bool(d["is_repeated_guest"]))
                prev_cancel = st.number_input("Annulations passées du client", 0, 30,
                                              int(d["previous_cancellations"]))
                prev_ok = st.number_input("Réservations passées maintenues", 0, 80,
                                          int(d["previous_bookings_not_canceled"]))
        with c3:
            with st.container(border=True, height=CARD_HEIGHT):
                section("Réservation", "📋", tone="navy")
                deposit = st.selectbox("Type de dépôt", cats["deposit_type"],
                                       index=index_of(cats["deposit_type"], d["deposit_type"]),
                                       format_func=label(DEPOSIT))
                segment = st.selectbox("Segment de marché", cats["market_segment"],
                                       index=index_of(cats["market_segment"],
                                                      d["market_segment"]),
                                       format_func=label(SEGMENT))
                channel = st.selectbox("Canal de distribution", cats["distribution_channel"],
                                       index=index_of(cats["distribution_channel"],
                                                      d["distribution_channel"]),
                                       format_func=label(CHANNEL))
                meal = st.selectbox("Repas", cats["meal"],
                                    index=index_of(cats["meal"], d["meal"]),
                                    format_func=label(MEAL))
                room = st.selectbox("Type de chambre", cats["reserved_room_type"],
                                    index=index_of(cats["reserved_room_type"],
                                                   d["reserved_room_type"]))
                changes = st.number_input("Modifications de la réservation", 0, 20,
                                          int(d["booking_changes"]))
                waiting = st.number_input("Jours en liste d'attente", 0, 400,
                                          int(d["days_in_waiting_list"]))
        submitted = st.form_submit_button("Prédire le risque d'annulation", type="primary")

    if not submitted:
        return
    if adults + children + babies == 0:
        st.warning("Indiquez au moins un voyageur.")
        return

    base = pd.DataFrame([{
        "lead_time": lead_time, "stays_in_weekend_nights": weekend,
        "stays_in_week_nights": week, "adults": adults, "children": children,
        "babies": babies, "is_repeated_guest": int(repeated),
        "previous_cancellations": prev_cancel, "previous_bookings_not_canceled": prev_ok,
        "booking_changes": changes, "days_in_waiting_list": waiting, "adr": adr,
        "required_car_parking_spaces": parking, "total_of_special_requests": requests,
        "hotel": hotel, "arrival_date_month": month, "meal": meal, "country": country,
        "market_segment": segment, "distribution_channel": channel,
        "deposit_type": deposit, "customer_type": customer, "reserved_room_type": room,
    }])
    p = float(predict(model, base)[0])
    level = risk_level(p)

    st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
    section("Résultat de la prédiction", "🎯")
    left, right = st.columns([1, 2])
    with left:
        st.markdown(result_value_card(p, level, meta["data_info"]["taux_annulation"]),
                    unsafe_allow_html=True)
    with right:
        st.markdown(result_reco_card(p, level), unsafe_allow_html=True)

    effects = local_effects(model, base, p, d)
    if effects:
        st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
        with st.container(border=True):
            section("Pourquoi ce résultat ? Critères les plus influents", "🔍")
            effects_chart(effects, base)
            st.caption("Effet estimé par rapport à une réservation de référence (valeurs "
                       "les plus courantes). Une barre rouge signifie que la valeur saisie "
                       "augmente le risque, une barre verte qu'elle le diminue.")


# --------------------------------------------------------------- page Dashboard
def bar_chart(labels, rates, counts, title, rotate=0, color=TEAL, avg=None):
    fig, ax = plt.subplots(figsize=(5.6, 3.1))
    top = max(rates) if len(rates) else 0
    cols = [NAVY if r == top else color for r in rates]
    bars = ax.bar(labels, rates, color=cols, width=0.65)
    for b, r, n in zip(bars, rates, counts):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{r:.0f}%",
                ha="center", va="bottom", fontsize=8, color=INK)
    if avg is not None:
        ax.axhline(avg, color=AMBER, linestyle="--", linewidth=1.5,
                   label=f"Moyenne ({avg:.0f}%)")
        ax.legend(fontsize=8, loc="upper right")
    ax.set_title(title)
    ax.set_ylabel("Taux d'annulation (%)", fontsize=8)
    ax.set_ylim(0, max(list(rates) + [10]) * 1.25)
    ax.tick_params(axis="x", labelsize=8, rotation=rotate)
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(axis="x", visible=False)
    if rotate:
        plt.setp(ax.get_xticklabels(), ha="right", rotation_mode="anchor")
    fig.tight_layout()
    show_fig(fig)


def page_dashboard(meta):
    info, stats, test = meta["data_info"], meta["stats"], meta["test"]
    page_header("Tableau de bord",
                "Vue d'ensemble des données historiques et des performances du modèle.")

    k1, k2, k3, k4 = st.columns(4)
    kpi(k1, "Réservations analysées", f"{info['lignes_finales']:,}".replace(",", " "))
    kpi(k2, "Taux d'annulation", f"{info['taux_annulation']:.1%}", accent=AMBER)
    kpi(k3, "Meilleur modèle", meta["model_name"], text=True, accent=NAVY)
    kpi(k4, "AUC-ROC (test)", f"{test['roc_auc']:.3f}")

    avg = info["taux_annulation"] * 100

    st.markdown("<div style='height:22px'></div>", unsafe_allow_html=True)
    section("Statistiques d'annulation", "📊")
    a, b = st.columns(2)
    with a:
        with st.container(border=True):
            m = stats["month"]
            bar_chart([MONTHS_SHORT.get(x, x) for x in m["labels"]], m["rate"], m["count"],
                      "Par mois d'arrivée", avg=avg)
        with st.container(border=True):
            s = stats["deposit_type"]
            bar_chart([DEPOSIT.get(x, x) for x in s["labels"]], s["rate"], s["count"],
                      "Par type de dépôt", avg=avg)
        with st.container(border=True):
            s = stats["country"]
            bar_chart([COUNTRY.get(x, x) for x in s["labels"]], s["rate"], s["count"],
                      "Par pays (10 plus fréquents)", rotate=35, avg=avg)
    with b:
        with st.container(border=True):
            s = stats["lead_time"]
            bar_chart(s["labels"], s["rate"], s["count"], "Par délai de réservation",
                      avg=avg)
        with st.container(border=True):
            s = stats["special_requests"]
            bar_chart(s["labels"], s["rate"], s["count"],
                      "Par nombre de demandes spéciales", avg=avg)
        with st.container(border=True):
            s = stats["hotel"]
            bar_chart([HOTELS.get(x, x) for x in s["labels"]], s["rate"], s["count"],
                      "Par hôtel", avg=avg)

    st.markdown("<div style='height:22px'></div>", unsafe_allow_html=True)
    section("Comparaison des modèles (jeu de validation)", "🤖")
    with st.container(border=True):
        table = pd.DataFrame(meta["models"])
        table = table.rename(columns={
            "name": "Modèle", "roc_auc": "AUC-ROC", "pr_auc": "AUC précision-rappel",
            "f1": "F1-score", "precision": "Précision", "recall": "Rappel",
            "accuracy": "Exactitude", "threshold": "Seuil"})
        cols = ["Modèle", "AUC-ROC", "AUC précision-rappel", "F1-score", "Précision",
                "Rappel", "Exactitude", "Seuil"]
        st.dataframe(table[cols].round(3), hide_index=True)
        st.caption("Précision, rappel, F1 et exactitude sont calculés au seuil qui maximise "
                   "le F1-score sur la validation. Le modèle retenu est celui qui a la "
                   "meilleure AUC-ROC.")

    c, d = st.columns(2)
    with c:
        with st.container(border=True):
            fig, ax = plt.subplots(figsize=(5.2, 3.8))
            for name, pts in meta["roc_validation"].items():
                ax.plot(pts["fpr"], pts["tpr"], label=name, linewidth=2)
            ax.plot([0, 1], [0, 1], "--", color="#94A3B8", linewidth=1)
            ax.set_xlabel("Taux de faux positifs", fontsize=9)
            ax.set_ylabel("Taux de vrais positifs", fontsize=9)
            ax.set_title("Courbes ROC (validation)")
            ax.legend(fontsize=8, loc="lower right")
            fig.tight_layout()
            show_fig(fig)
    with d:
        with st.container(border=True):
            cm = meta["confusion_matrix"]
            mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
            fig, ax = plt.subplots(figsize=(5.2, 3.8))
            ax.imshow(mat, cmap=TRICOLOR)
            ax.grid(False)
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, f"{mat[i, j]:,}".replace(",", " "), ha="center",
                            va="center", fontsize=12, fontweight="bold",
                            color="white" if mat[i, j] > mat.max() / 2 else INK)
            ax.set_xticks([0, 1], ["Prédit maintenue", "Prédit annulée"], fontsize=9)
            ax.set_yticks([0, 1], ["Réel maintenue", "Réel annulée"], fontsize=9)
            ax.set_title(f"Matrice de confusion (test, seuil {meta['threshold']:.2f})")
            for sp in ax.spines.values():
                sp.set_visible(False)
            fig.tight_layout()
            show_fig(fig)

    st.caption(
        f"Résultats sur le jeu de test ({meta['split']['test']:,} réservations) : "
        f"F1 {test['f1']:.3f}, précision {test['precision']:.3f}, rappel {test['recall']:.3f}, "
        f"AUC-ROC {test['roc_auc']:.3f}.".replace(",", " "))

    st.markdown("<div style='height:22px'></div>", unsafe_allow_html=True)
    section("Variables les plus importantes", "⭐")
    with st.container(border=True):
        imp = meta["importance"][:12][::-1]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.barh([FEATURE_LABELS.get(i["feature"], i["feature"]) for i in imp],
                [i["importance"] for i in imp],
                color=[TEAL] * (len(imp) - 1) + [NAVY], height=0.65)
        ax.set_xlabel("Baisse d'AUC-ROC quand la variable est mélangée", fontsize=9)
        ax.tick_params(labelsize=9)
        ax.grid(axis="y", visible=False)
        fig.tight_layout()
        show_fig(fig)


# ------------------------------------------------------------------ page À propos
def page_about(meta):
    info = meta["data_info"]
    page_header("À propos de StayGuard",
                "Prédiction des annulations de réservations d'hôtel par apprentissage automatique.")
    with st.container(border=True):
        st.markdown(
            "StayGuard prédit si une réservation d'hôtel sera annulée ou maintenue, à partir "
            "de données historiques de réservations. Projet de Machine Learning, FSTF.")
    a, b = st.columns(2)
    with a:
        with st.container(border=True):
            section("Données", "🗂️")
            csv_path = find_csv()
            df = None
            if csv_path is None:
                st.warning(f"Fichier « {CSV_NAME} » introuvable. Placez-le dans le même "
                           "dossier que app.py.")
            else:
                try:
                    df = load_dataset(str(csv_path))
                except Exception as exc:
                    st.warning(f"Impossible de lire {csv_path.name} : {exc}")
            if df is not None:
                st.markdown(
                    f"Fichier local : `{csv_path.name}`, importé depuis votre dossier. "
                    f"{fmt(len(df))} lignes et {df.shape[1]} colonnes, taux d'annulation "
                    f"brut de {df['is_canceled'].mean():.1%}.")
            st.markdown(
                f"{fmt(info['lignes_brutes'])} réservations brutes de deux hôtels "
                f"portugais, {fmt(info['apres_doublons'])} après suppression des doublons, "
                f"{fmt(info['lignes_finales'])} après nettoyage.")
            st.markdown(
                "Variables exclues : `reservation_status` et `reservation_status_date` (elles "
                "révèlent la cible), `company` (presque toujours vide), `agent` (trop de "
                "modalités), `assigned_room_type` (connue seulement à l'arrivée).")
            if df is not None:
                with st.expander("Aperçu du fichier CSV"):
                    st.dataframe(df.head(10), hide_index=True)
        with st.container(border=True):
            section("Limites", "⚠️")
            st.markdown(
                "- Les données viennent de deux hôtels portugais (2015 à 2017) : le modèle ne "
                "se généralise pas forcément à d'autres hôtels.\n"
                "- Le résultat est une probabilité estimée, pas une certitude.\n"
                "- L'explication affichée dans la page de prédiction est approximative.")
    with b:
        with st.container(border=True):
            section("Méthode", "🧪")
            sp = meta["split"]
            st.markdown(
                f"Découpage stratifié 60 % / 30 % / 10 % ({sp['train']:,} / {sp['val']:,} / "
                f"{sp['test']:,} réservations), quatre modèles comparés, évaluation finale "
                "sur le jeu de test (une seule fois).".replace(",", " "))


# --------------------------------------------------------------------------- main
NAV = [("Prédiction", ":material/insights:"),
       ("Tableau de bord", ":material/dashboard:"),
       ("À propos", ":material/info:")]


def main():
    st.markdown(CSS, unsafe_allow_html=True)

    if not (MODEL_DIR / "stayguard_model.joblib").exists():
        st.error("Modèle introuvable. Lancez d'abord `python train_model.py` "
                 "(voir le fichier README.md).")
        st.stop()
    model, meta = load_artifacts()

    if "page" not in st.session_state:
        st.session_state["page"] = NAV[0][0]

    with st.sidebar:
        st.markdown(
            '<div class="brand-name">Stay<span>Guard</span></div>'
            '<div class="brand-sub">Prédiction des annulations hôtelières</div>'
            '<div class="side-section">Menu</div>',
            unsafe_allow_html=True)
        for name, icon in NAV:
            active = st.session_state["page"] == name
            if st.button(name, icon=icon, key=f"nav_{name}",
                         type="primary" if active else "secondary"):
                st.session_state["page"] = name
                st.rerun()
        st.markdown(
            '<div class="side-info"><div class="side-status"><span class="dot"></span>Modèle actif</div>'
            f'<div class="side-row"><span class="k">Algorithme</span>'
            f'<span class="v">{meta["model_name"]}</span></div>'
            f'<div class="side-row"><span class="k">AUC-ROC (test)</span>'
            f'<span class="v">{meta["test"]["roc_auc"]:.3f}</span></div>'
            f'<div class="side-row"><span class="k">Seuil</span>'
            f'<span class="v">{meta["threshold"]:.2f}</span></div></div>',
            unsafe_allow_html=True)

    page = st.session_state["page"]
    if page == "Prédiction":
        page_prediction(model, meta)
    elif page == "Tableau de bord":
        page_dashboard(meta)
    else:
        page_about(meta)


main()