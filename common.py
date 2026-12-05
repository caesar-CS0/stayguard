"""StayGuard - constantes et fonctions partagées (entraînement + application)."""
import pandas as pd

TARGET = "is_canceled"

# Variables numériques saisies par l'utilisateur
NUMERIC_BASE = [
    "lead_time",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "babies",
    "is_repeated_guest",
    "previous_cancellations",
    "previous_bookings_not_canceled",
    "booking_changes",
    "days_in_waiting_list",
    "adr",
    "required_car_parking_spaces",
    "total_of_special_requests",
]
# Variables dérivées (calculées automatiquement)
DERIVED = ["total_nights", "total_guests"]
NUMERIC = NUMERIC_BASE + DERIVED

CATEGORICAL = [
    "hotel",
    "arrival_date_month",
    "meal",
    "country",
    "market_segment",
    "distribution_channel",
    "deposit_type",
    "customer_type",
    "reserved_room_type",
]

INPUT_COLUMNS = NUMERIC_BASE + CATEGORICAL
FEATURES = NUMERIC + CATEGORICAL

MONTHS = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]

# Niveaux de risque affichés dans l'application (à justifier dans le rapport)
LOW_RISK = 0.30
HIGH_RISK = 0.60


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Ajoute les variables dérivées : durée totale du séjour, nombre de voyageurs."""
    df = df.copy()
    df["total_nights"] = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    df["total_guests"] = df["adults"] + df["children"] + df["babies"]
    return df


def risk_level(p: float) -> str:
    if p < LOW_RISK:
        return "faible"
    if p < HIGH_RISK:
        return "moyen"
    return "élevé"
