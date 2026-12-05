# StayGuard : prédiction des annulations de réservations hôtelières

Projet de Machine Learning (FSTF). Le modèle prédit si une réservation d'hôtel sera annulée ou maintenue, et une application Streamlit affiche le risque d'annulation d'une réservation saisie par un gestionnaire. Voir le cahier des charges pour le détail des besoins.

## Contenu du dossier

```
stayguard/
├── .streamlit/config.toml       # thème de l'application
├── data/hotel_bookings-2.csv    # jeu de données Kaggle (Hotel Booking Demand)
├── model/                       # modèle entraîné et statistiques (générés)
├── app.py                       # application Streamlit
├── common.py                    # variables et fonctions partagées
├── train_model.py               # entraînement et export du modèle
└── requirements.txt             # bibliothèques Python
```

Données : https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand

## Installation et lancement

```bash
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install -r requirements.txt

python -m streamlit run app.py     # application sur http://localhost:8501
```

**Entraînement (optionnel) :** le dossier `model/` fourni permet de lancer l'application directement. Relancez l'entraînement seulement si `model/` manque, si Streamlit signale une erreur au chargement du modèle (version de scikit-learn différente), ou si vous modifiez les données ou le code :

```bash
python train_model.py              # 1 à 2 min ; --fast pour sauter le réglage
```

## Méthode

- **Nettoyage :** 119 390 lignes brutes, 85 792 sans doublons, 85 629 après retrait des réservations sans voyageur et des tarifs aberrants.
- **Variables exclues :** `reservation_status` et `reservation_status_date` (fuite de la cible), `company`, `agent`, `assigned_room_type`, année, semaine et jour d'arrivée.
- **Découpage stratifié 60 / 30 / 10** (apprentissage, validation, test).
- **Quatre modèles comparés** (régression logistique, arbre, forêt aléatoire, Gradient Boosting), réglés par validation croisée. Le meilleur en AUC-ROC est retenu, et le seuil maximise le F1-score sur la validation.

## Résultats

| Modèle | AUC-ROC | F1 |
|---|---|---|
| Régression logistique | 0.830 | 0.625 |
| Arbre de décision | 0.856 | 0.653 |
| Forêt aléatoire | 0.881 | 0.686 |
| **Gradient Boosting** (seuil 0.36) | **0.890** | **0.697** |

Jeu de test : AUC-ROC 0.893, F1 0.696. Les chiffres peuvent varier légèrement selon la version des bibliothèques.

## L'application

- **Prédiction :** formulaire, probabilité d'annulation, niveau de risque (faible < 30 %, moyen, élevé ≥ 60 %), recommandation et critères les plus influents.
- **Tableau de bord :** statistiques d'annulation, comparaison des modèles, courbes ROC, matrice de confusion, importance des variables.
- **À propos :** données, méthode et limites.

## À signaler dans le rapport

- Le taux d'annulation passe de 37.0 % (fichier brut) à 27.7 % après suppression des doublons.
- Les réservations à dépôt non remboursable sont annulées à environ 95 % dans cette base, ce qui est contre-intuitif.
- Deux hôtels portugais seulement (2015 à 2017) : le modèle ne se généralise pas forcément ailleurs.