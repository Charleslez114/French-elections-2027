# Présidentielle 2027 : prévisions probabilistes

[![Daily forecast](https://github.com/Charleslez114/French-elections-2027/actions/workflows/daily.yml/badge.svg)](https://github.com/Charleslez114/French-elections-2027/actions/workflows/daily.yml)
[![Tests](https://github.com/Charleslez114/French-elections-2027/actions/workflows/tests.yml/badge.svg)](https://github.com/Charleslez114/French-elections-2027/actions/workflows/tests.yml)

### 👉 [Tableau de bord mis à jour chaque jour](https://charleslez114.github.io/French-elections-2027/)

Ce projet estime, chaque matin, la probabilité de chaque candidat de **se qualifier pour le second tour** et de **remporter l'élection présidentielle française** des 18 avril et 2 mai 2027. Il combine trois familles de données :

- **tous les sondages publiés**, scénario par scénario, avec correction des effets d'instituts et une matrice de reports de voix estimée à partir des scénarios testés ;
- **les marchés prédictifs** (Polymarket, Kalshi, Manifold), utilisés pour les probabilités de candidature et comme second avis ;
- **des données alternatives** : vues Wikipédia, volume et tonalité de la presse (GDELT, Google Actualités), recherches Google, YouTube, Bluesky et Reddit. Elles ne modifient la prévision que si elles ont prouvé, hors échantillon, qu'elles anticipent les sondages.

20 000 simulations des deux tours tirent la liste des candidats, l'évolution de l'opinion jusqu'au vote (calibrée sur les erreurs des sondages en 2017 et 2022) et l'issue de chaque duel.

📄 **[Méthodologie détaillée → METHODOLOGY.md](METHODOLOGY.md)**

## Ce que montre le tableau de bord

| Vue | Contenu |
|---|---|
| Probabilité de victoire | Prévision combinée, modèle et marchés côte à côte |
| Qualification au 2nd tour | Chance de finir dans les deux premiers |
| Duels probables | Probabilité de chaque duel et favori de chacun |
| Score au 1er tour | Médiane et intervalles à 50 % et 90 %, si le candidat se présente |
| Évolution | Historique quotidien des probabilités, modèle contre marchés |
| Intentions de vote | Moyenne des sondages, intervalle de confiance, chaque sondage |
| Qui bat qui | Matrice des duels de second tour |
| Effets d'instituts | Écart de chaque institut à la moyenne, à scénario égal |
| Alt data | Pics d'attention par candidat et pouvoir prédictif mesuré |
| Contexte | Chômage, inflation, confiance des ménages ; chronologie de campagne |

Chaque graphique a sa vue en tableau, en mode clair ou sombre. Les chiffres du jour sont aussi disponibles en JSON ([`data/forecasts/latest.json`](data/forecasts/latest.json)) et l'historique complet en CSV ([`data/forecasts/history.csv`](data/forecasts/history.csv)).

## Sources de données

| Source | Données | Clé |
|---|---|---|
| Wikipédia (API MediaWiki) | Sondages 1er et 2nd tour, tous scénarios ; événements de campagne | aucune |
| Polymarket, Kalshi, Manifold | Vainqueur, qualification, présence sur le bulletin, historique des prix | aucune |
| Wikimedia Pageviews | Vues quotidiennes des pages des candidats (fr) | aucune |
| GDELT DOC 2.0 | Articles de presse en français, tonalité | aucune |
| Google Actualités (RSS) | Articles des dernières 24 h | aucune |
| Google Trends | Intérêt de recherche (pytrends, souvent bloqué depuis GitHub) | optionnelle : `SERPAPI_KEY` |
| YouTube Data API v3 | Vidéos publiées la veille et vues | `YOUTUBE_API_KEY` |
| Bluesky | Messages mentionnant chaque candidat | optionnelle : `BSKY_HANDLE`, `BSKY_APP_PASSWORD` |
| Reddit | Fils de r/france et voisins | `REDDIT_CLIENT_ID`, `REDDIT_CLIENT_SECRET` |
| Eurostat | Chômage, inflation IPCH, confiance des ménages | aucune |
| NSPPolls, Wikipédia 2017 | Sondages historiques pour le backtest | aucune |

### Ajouter des clés API (toutes gratuites)

Le pipeline fonctionne sans aucune clé. Chaque clé ajoute une source d'alt data. Ajoutez-les dans **Settings → Secrets and variables → Actions → New repository secret** :

| Secret | Où l'obtenir | Quota gratuit |
|---|---|---|
| `YOUTUBE_API_KEY` | [Google Cloud Console](https://console.cloud.google.com/apis/library/youtube.googleapis.com) → activer *YouTube Data API v3* → *Identifiants* → *Clé API* | 10 000 unités/jour (le projet en utilise environ 1 600) |
| `SERPAPI_KEY` | [serpapi.com](https://serpapi.com/users/sign_up) | 100 recherches/mois (le projet en utilise 3 par jour) |
| `BSKY_HANDLE` et `BSKY_APP_PASSWORD` | Bluesky → *Paramètres* → *Confidentialité et sécurité* → *Mots de passe d'application* | gratuit (utile seulement si l'API publique refuse la recherche) |
| `REDDIT_CLIENT_ID` et `REDDIT_CLIENT_SECRET` | [reddit.com/prefs/apps](https://www.reddit.com/prefs/apps) → *create app* → type *script* | usage non commercial |

## Lancer en local

```bash
git clone https://github.com/Charleslez114/French-elections-2027.git
cd French-elections-2027
pip install -e ".[dev,trends]"

fe27 collect      # sondages, marchés, alt data, économie
fe27 model        # agrégation, simulations, export vers _site/
fe27 backtest     # recalibration et rejeu des campagnes 2017 et 2022
fe27 score        # notation du journal des prévisions (après le vote)
pytest            # tests

python -m http.server -d _site 8000   # puis http://localhost:8000
```

## Organisation du dépôt

```
config/candidates.yaml      candidats : parti, bloc, couleur, page Wikipédia, probabilité de candidature a priori
src/fe27/collect/           collecte : sondages (Wikipédia), marchés, alt data, économie
src/fe27/model/
  firstround.py             agrégation 1er tour : P-spline + effets instituts + matrice de reports
  runoff.py                 second tour : Bradley-Terry
  altdata.py                pics d'attention, tonalité, ridge bayésienne
  simulate.py               Monte-Carlo des deux tours
  ensemble.py               combinaison modèle × marchés
src/fe27/backtest.py        calibration et rejeu de 2017 et 2022
src/fe27/ledger.py          journal des prévisions publiées (ajout seul)
src/fe27/scoring.py         notation après le vote (Brier, log-score, calibration)
config/results.yaml         résultats officiels, à remplir les soirs d'élection
src/fe27/pipeline.py        orchestration quotidienne
site/                       tableau de bord (HTML/SVG, sans dépendance)
data/raw/                   données collectées (versionnées : l'historique fait partie du projet)
data/forecasts/             ledger.csv (journal), history.csv (graphiques), latest.json, scores.json
.github/workflows/          exécution quotidienne et déploiement GitHub Pages
```

## Validation historique

Rejoué semaine par semaine sur 2017 et 2022 avec les seuls sondages disponibles à chaque date, l'agrégateur se trompe en moyenne de **1,3 à 2,2 points par candidat dans le dernier mois** et de **2,6 à 4 points deux à quatre mois avant** (détails : [METHODOLOGY.md §8](METHODOLOGY.md#8-calibration-historique-2017-et-2022)). Ces erreurs fixent l'incertitude des simulations.

## Suivi de la précision

Chaque prévision publiée est archivée dans [`data/forecasts/ledger.csv`](data/forecasts/ledger.csv), une ligne par jour et par candidat (modèle, marchés, combinée), avec l'heure de publication et la version du code. Le pipeline refuse de modifier un jour passé et vérifie le fichier avant chaque commit. On ne peut donc pas réécrire l'historique après coup.

Le soir de chaque tour, remplir [`config/results.yaml`](config/results.yaml) suffit. La notation (score de Brier, log-score, calibration des intervalles) compare alors le modèle, les marchés et la combinaison jour par jour. Elle s'affiche sur le tableau de bord et dans [`data/forecasts/scores.json`](data/forecasts/scores.json).

En attendant, le modèle rejoué sur les campagnes passées donnait en moyenne **87 % de chances à Emmanuel Macron en 2022** (score de Brier 0,03, contre 0,92 au hasard), mais seulement **35 % en 2017**, l'année de l'affaire Fillon (Brier 0,79, contre 0,90 au hasard). Détails : [METHODOLOGY.md §10](METHODOLOGY.md#10-archivage-et-notation-des-prévisions).

## Limites et cadre légal

Une probabilité n'est pas une prédiction certaine : un favori à 70 % perd 3 fois sur 10. Les limites du modèle sont détaillées dans [METHODOLOGY.md §11](METHODOLOGY.md#11-limites-connues).

La loi n° 77-808 assimile les simulations de vote fondées sur des sondages à des sondages. Le pipeline ne publie donc **aucune nouvelle prévision la veille et le jour de chaque tour** (jusqu'à 20 h). Projet étudiant indépendant, sans lien avec les instituts ni les plateformes cités ; ce n'est ni un conseil juridique ni un conseil financier.

## Licence

Code sous licence MIT. Les sondages appartiennent à leurs auteurs et commanditaires ; les autres données suivent les conditions de leurs sources respectives.
