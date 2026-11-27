# Méthodologie

Ce document décrit comment le projet transforme les sondages, les marchés prédictifs et des données alternatives en probabilités pour les deux tours de l'élection présidentielle des **18 avril et 2 mai 2027**. Chaque étape correspond à un module de `src/fe27/`, et les paramètres cités sont ceux du code.

## Sommaire

1. [Vue d'ensemble](#1-vue-densemble)
2. [Données](#2-données)
3. [Agrégation des sondages de premier tour](#3-agrégation-des-sondages-de-premier-tour)
4. [Second tour : modèle de Bradley-Terry](#4-second-tour--modèle-de-bradley-terry)
5. [Données alternatives](#5-données-alternatives--un-ajustement-qui-doit-se-mériter)
6. [Incertitude sur les candidatures](#6-incertitude-sur-les-candidatures)
7. [Simulation de Monte-Carlo](#7-simulation-de-monte-carlo)
8. [Calibration historique (2017 et 2022)](#8-calibration-historique-2017-et-2022)
9. [Marchés prédictifs et prévision combinée](#9-marchés-prédictifs-et-prévision-combinée)
10. [Archivage et notation des prévisions](#10-archivage-et-notation-des-prévisions)
11. [Limites connues](#11-limites-connues)
12. [Cadre légal](#12-cadre-légal)
13. [Références](#13-références)

---

## 1. Vue d'ensemble

```mermaid
flowchart LR
    W[Wikipédia<br/>tous les sondages et scénarios] --> A[Agrégation 1er tour<br/>P-spline + effets instituts<br/>+ matrice de reports]
    W --> R[Second tour<br/>Bradley-Terry]
    M[Polymarket · Kalshi · Manifold] --> C[Probabilités de candidature]
    M --> E[Prévision combinée]
    X[Wikipédia vues · GDELT · Google Actualités<br/>Google Trends · YouTube · Bluesky · Reddit] --> D[Ajustement alt data<br/>ridge bayésienne]
    A --> S[Simulation Monte-Carlo<br/>20 000 tirages]
    D --> S
    C --> S
    R --> S
    H[Backtest 2017 et 2022] --> S
    S --> E
    E --> B[Dashboard quotidien<br/>GitHub Pages]
```

Une exécution quotidienne (GitHub Actions, `.github/workflows/daily.yml`) collecte les données, réestime tout et republie le tableau de bord. Une source en panne n'arrête pas le pipeline : elle est journalisée et le modèle tourne avec les autres.

## 2. Données

| Bloc | Source | Accès | Usage |
|---|---|---|---|
| Sondages 1er et 2nd tour | [Suivi Wikipédia des sondages 2027](https://en.wikipedia.org/wiki/Opinion_polling_for_the_2027_French_presidential_election) via l'API MediaWiki | libre | cœur du modèle |
| Événements de campagne | mêmes tableaux (lignes « X annonce sa candidature », débats…) | libre | chronologie |
| Marchés prédictifs | Polymarket (gamma + historique CLOB), Kalshi, Manifold | API publiques sans clé | candidatures, comparaison, prévision combinée |
| Attention en ligne | vues des pages Wikipédia en français (API Wikimedia) | libre | alt data |
| Presse | GDELT DOC 2.0 : volume d'articles en français et tonalité moyenne | libre | alt data |
| Presse | Google Actualités (RSS) : articles des dernières 24 h | libre | alt data |
| Recherches | Google Trends (pytrends, ou SerpAPI si `SERPAPI_KEY`) | libre / clé gratuite | alt data |
| Vidéo | YouTube Data API v3 : vidéos publiées la veille et leurs vues | clé gratuite `YOUTUBE_API_KEY` | alt data |
| Réseaux sociaux | Bluesky (`searchPosts`), Reddit (r/france et voisins) | libre / identifiants gratuits | alt data |
| Économie | Eurostat : chômage, inflation IPCH, confiance des ménages | libre | contexte |
| Historique | Wikipédia 2017 et jeu de données ouvert [NSPPolls](https://github.com/nsppolls/nsppolls) pour 2022 | libre | calibration |

**Pourquoi Wikipédia pour les sondages ?** C'est le seul recensement gratuit, exhaustif et structuré qui garde **tous les scénarios** testés par chaque institut. En 2026, chaque enquête teste jusqu'à six listes de candidats (avec ou sans Philippe, Attal, Lagarde, Villepin…), et ces variations sont l'information la plus précieuse du modèle (§3.2). Le parseur reconstruit la grille des tableaux (cellules fusionnées), normalise les noms d'instituts et de candidats, et rattache automatiquement un candidat nouveau dans un bloc « autres ». Les doublons entre tableaux sont éliminés par la signature des scores, et les scénarios dont le total n'est pas compris entre 85 et 115 % sont écartés.

Le réseau X/Twitter n'est pas utilisé : son API n'a plus d'offre gratuite exploitable.

## 3. Agrégation des sondages de premier tour

`src/fe27/model/firstround.py`

### 3.1 Le modèle

Pour chaque candidat $c$, on estime une régression pénalisée sur toutes les lignes (sondage × scénario) où il figure, sur une fenêtre de 240 jours :

$$
y_i = f_c(t_i) + h_{c,k(i)} + \sum_{j} \delta_{cj}\,\big(\mathbb{1}[j \in S_i] - r_j\big) + \varepsilon_i
$$

- $y_i$ : score du candidat dans le scénario $i$ (en % des exprimés) ;
- $t_i$ : milieu de la période de terrain ;
- $f_c(t)$ : **tendance lissée**, une spline linéaire avec un nœud tous les 14 jours et une pénalité sur les différences secondes (P-spline, Eilers & Marx 1996, $\lambda = 3$, choisi par backtest) ;
- $h_{c,k}$ : **effet institut** de l'institut $k$, rétréci vers 0 (ridge, $\lambda = 3$). La moyenne des instituts est donc supposée non biaisée ;
- $\delta_{cj}$ : **effet de scénario**, variation du score de $c$ quand $j$ est dans la liste (§3.2) ;
- $r_j \in \{0,1\}$ : présence de $j$ dans le **champ de référence**, défini comme les candidats présents dans au moins la moitié des scénarios des 30 derniers jours.

Ainsi $f_c(t)$ se lit directement comme le score de $c$ dans le champ de référence. Les coefficients sont obtenus par moindres carrés pondérés pénalisés, et leur covariance donne l'erreur standard de la moyenne actuelle.

**Pondérations.** La variance d'une observation est $\text{deff}\cdot p(1-p)/n + \sigma_{ns}^2$. L'effet de plan $\text{deff} = 1{,}8$ reflète les échantillons par quotas en ligne, et l'erreur non due à l'échantillonnage vaut $\sigma_{ns} = 1$ point. Le poids est ensuite divisé par $\sqrt{K}$, où $K$ est le nombre de scénarios du même sondage : ils partagent les mêmes répondants et ne sont pas des informations indépendantes sur le niveau.

**Candidats qui ne sont plus testés.** La tendance n'est pas extrapolée au-delà du dernier sondage. Au-delà de 21 jours sans mesure, le niveau est figé et son incertitude croît de 1 point par mois. Pour un groupe exclusif (Le Pen / Bardella), le membre non testé suit le membre actif : son niveau est égal à celui de Le Pen aujourd'hui, multiplié par le rapport Bardella / Le Pen à la dernière date où les deux étaient mesurés.

### 3.2 Les scénarios comme matrice de reports

Quand un institut teste, le même jour et auprès des mêmes répondants, une liste avec et une liste sans Édouard Philippe, la différence des scores de chaque autre candidat mesure directement où vont ses électeurs. Les $\delta_{cj}$ sont donc identifiés surtout **à l'intérieur** de chaque sondage, ce qui les protège des effets d'institut et de calendrier. Ils forment une matrice empirique de reports de voix, recalculée chaque jour.

Exemples estimés fin novembre 2026 :

- la présence de Philippe retire environ 5,5 points à Attal ;
- la présence de Retailleau retire environ 2 points à Lisnard.

Pour un champ quelconque $F$, le score attendu est $f_c + \sum_j \delta_{cj}(\mathbb{1}[j\in F] - r_j)$. Les voix d'un candidat absent qui ne sont pas captées par les $\delta$ (faute de scénario le testant) sont redistribuées pour moitié au sein de son bloc politique, pour moitié à tous, au prorata. On renormalise enfin à 100 %.

### 3.3 Moyenne « en temps réel »

Pour l'historique et la couche alt data, l'agrégation est recalculée pour chaque date passée **avec les seuls sondages publiés à cette date** (`data/processed/nowcast_realtime.csv`). Cela évite d'utiliser des informations postérieures.

## 4. Second tour : modèle de Bradley-Terry

`src/fe27/model/runoff.py`

Chaque sondage de second tour entre $A$ et $B$ donne une observation :

$$
\operatorname{logit}(y_{A}) = s_A - s_B + g_k\,(e_A - e_B) + \varepsilon
$$

- $s_c$ : « force » de second tour du candidat ;
- $g_k$ : penchant de l'institut $k$ envers les candidats d'extrême droite ($e_c = 1$ pour eux), rétréci vers 0 ;
- pondération : variance binomiale avec effet de plan, et demi-vie de 75 jours pour les sondages anciens.

Les forces sont rétrécies vers la moyenne de leur bloc (Bayes empirique). Un candidat jamais testé en duel, comme David Lisnard fin 2026, reçoit donc la force typique de son bloc, avec un écart-type a priori de 0,35 en logit, soit environ ±9 points. Un duel jamais sondé reçoit 0,12 logit d'incertitude en plus. Les forces sont tirées conjointement à partir de leur covariance, car seules leurs différences sont identifiées.

## 5. Données alternatives : un ajustement qui doit se mériter

`src/fe27/collect/altdata.py`, `src/fe27/model/altdata.py`

L'alt data est bruitée. Le nombre d'abonnés reflète la notoriété plus que l'intention de vote, et les réseaux peuvent être manipulés : fin 2026, la presse a soupçonné des comptes automatisés autour d'un candidat. On ne la laisse donc influencer la prévision **que dans la mesure où elle a montré un pouvoir prédictif pendant cette campagne**.

1. **Pic d'attention.** Pour chaque source et chaque candidat, $x = \log(1 + \text{valeur})$ est standardisé par rapport à la moyenne et à l'écart-type du candidat sur les 90 jours précédents. Un judoka célèbre et un maire peu connu deviennent ainsi comparables. Le pic d'attention $A_c(t)$ est la moyenne sur 7 jours de ces scores z, moyennée sur les sources disponibles.
2. **Tonalité.** Tonalité moyenne GDELT sur 14 jours, centrée entre candidats.
3. **Test prédictif.** On régresse la variation sur 14 jours de la moyenne des sondages **en temps réel** (§3.3) sur $A_c(t)$ et $T_c(t)$. Les données sont regroupées entre candidats, avec une observation par semaine pour limiter le chevauchement des fenêtres.
4. **Ridge bayésienne sceptique.** L'a priori est centré sur un effet nul (écart-type 0,5 point par unité). Si l'alt data ne prédit rien, les coefficients restent à zéro et la prévision repose uniquement sur les sondages.
5. **Validation hors échantillon.** Le modèle est ajusté sur les 70 % premières dates et testé sur les 30 % restantes. La réduction d'erreur par rapport à « pas de changement » est affichée sur le tableau de bord.
6. **Ajustement.** $\text{adj}_c = \hat\beta\cdot x_c(\text{aujourd'hui})$, plafonné à ±2 points. Son incertitude a posteriori s'ajoute à celle de la moyenne des sondages.

Au lancement, l'historique des sources quotidiennes (Google Actualités, YouTube, Bluesky, Reddit) commence à zéro. Les vues Wikipédia sont récupérées depuis novembre 2025 et GDELT sur 85 jours. Le poids de l'alt data croîtra donc naturellement avec les données accumulées.

**Indicateurs économiques.** Le chômage, l'inflation et la confiance des ménages sont affichés comme contexte mais **ne modifient pas** les probabilités. Les modèles « fondamentaux » français (vote-fonction de popularité, Lewis-Beck, Nadeau, Bélanger) prédisent le score du camp sortant à l'élection présidentielle. Or en 2027 le président sortant ne se représente pas, et son camp est éclaté entre plusieurs candidats. Les estimer sur une poignée d'élections ajouterait plus de bruit que d'information.

## 6. Incertitude sur les candidatures

À cinq mois du vote, la liste des candidats n'est pas connue. Les 500 parrainages doivent être réunis avant le 12 mars 2027, une primaire de la droite et du centre est discutée, et la Cour de cassation doit se prononcer sur le pourvoi de Marine Le Pen avant le premier tour. Chaque simulation tire donc d'abord **qui se présente** :

- probabilité de candidature = prix du marché Polymarket « qui sera sur le bulletin ? », point médian entre l'offre et la demande ;
- à défaut, une probabilité a priori fixée dans `config/candidates.yaml` (`run_prior`), modifiable ;
- **groupes exclusifs** : exactement un candidat RN, Marine Le Pen ou Jordan Bardella, selon le rapport de leurs probabilités.

Le tirage est indépendant entre candidats, en dehors des groupes. C'est une simplification : une primaire rendrait les candidatures Attal, Retailleau et Lisnard mutuellement exclusives. Les probabilités marginales restent toutefois celles du marché.

## 7. Simulation de Monte-Carlo

`src/fe27/model/simulate.py` réalise 20 000 tirages des deux tours. Chaque tirage enchaîne les étapes suivantes.

1. **Champ** : tirage des candidatures (§6).
2. **Niveau actuel** : $f_c + \text{adj}_c + \mathcal N(0, \text{se}_c^2)$.
3. **Scores du champ** : application de la matrice de reports (§3.2), puis renormalisation.
4. **Dérive jusqu'au vote** : bruit de Student à 5 degrés de liberté, ajouté dans l'espace racine carrée des scores (qui stabilise la variance des proportions), avec un écart-type
   $$\sigma_1(T) = \sqrt{a^2 + b^2 T},\qquad a = 0{,}61,\; b = 0{,}0226$$
   où $T$ est le nombre de jours restants. Les queues épaisses laissent la place aux surprises (Macron 2017, Mélenchon 2022).
5. **Premier tour** : les deux premiers sont qualifiés, sauf si un candidat dépasse 50 %.
6. **Second tour** : marge en logit $= s_A - s_B - b_{RN}(e_A - e_B) + \kappa(z_A - z_B) + \sigma_2(T)\,t_5$. Ses composantes :
   - $b_{RN} = 0{,}049$ : correction de la surestimation historique de l'extrême droite par les sondages de second tour, soit 60 % de l'écart moyen observé en 2017 et 2022 ;
   - $\kappa = 0{,}05$ : couplage avec la surprise de premier tour $z$ de chaque finaliste ;
   - $\sigma_2(T) = \sqrt{0{,}092^2 + (0{,}0013\,T)^2}$, soit environ 0,21 logit (±5 points) à cinq mois. Le plancher est l'erreur quadratique moyenne du backtest. La pente est fixée pour retrouver l'erreur des sondages de second tour réalisés cinq mois avant les élections de 2007 et 2012 (3 à 5,5 points). Elle est plus large que celle des seuls duels Macron–Le Pen, car la plupart des duels de 2027 n'ont jamais eu lieu.

**Sorties** : probabilité de victoire, de qualification et de première place, probabilité de gagner si qualifié, quantiles du score de premier tour (si candidat), probabilité de chaque duel et du vainqueur de chacun.

## 8. Calibration historique (2017 et 2022)

`src/fe27/backtest.py` (`fe27 backtest`)

Les mêmes modèles sont réexécutés pour chaque semaine des huit derniers mois des campagnes 2017 et 2022, avec les seuls sondages publiés à chaque date et la liste finale des candidats, puis comparés aux résultats officiels.

Erreur absolue moyenne par candidat au premier tour (points) :

| Jours avant le vote | 2017 | 2022 |
|---|---|---|
| 0–30 | 1,3 | 2,2 |
| 31–60 | 2,4 | 3,7 |
| 61–120 | 2,6 | 4,0 |
| 121–180 | 2,8 | 3,8 |
| 181–245 | 2,8 | 3,4 |

L'essentiel de l'erreur est déjà présent huit mois avant le vote et ne se résorbe qu'au dernier mois (Pécresse surestimée, Mélenchon sous-estimé en 2022). C'est pourquoi le terme constant $a$ domine la dérive.

En validation croisée (calibrer sur une élection, tester sur l'autre), l'intervalle à 80 % couvre 94 % des résultats de 2017 mais seulement 60 % de ceux de 2022, sous hypothèse gaussienne. 2022 a été une campagne plus mouvante que 2017. Les queues de Student de la simulation élargissent les intervalles par rapport à ce test gaussien, mais deux élections restent un échantillon minuscule : les intervalles doivent être lus comme des ordres de grandeur.

Au second tour, les sondages Macron–Le Pen ont sous-estimé Emmanuel Macron de 0,10 logit en 2017 et de 0,06 logit en 2022 (environ 2,5 et 1,5 points), à tous les horizons. Le modèle n'en garde que 60 %, deux élections ne suffisant pas à établir un biais permanent.

Paramètres du P-spline : une grille ($\lambda_\text{tendance} \in \{2, 6, 20\}$, $\lambda_\text{scénario} \in \{0{,}1;\ 0{,}4;\ 2\}$) a été évaluée sur l'erreur à 0–60 jours. Les différences sont faibles, et les valeurs retenues sont les moins lissées parmi les plus précises.

## 9. Marchés prédictifs et prévision combinée

**Nettoyage.** La somme des prix d'un marché dépasse 100 % (marge, illiquidité des outsiders). On la ramène à 100 % (à 200 % pour la qualification) par la **méthode des puissances** ($p_i^k$, $k$ tel que $\sum p_i^k = 1$). Celle-ci réduit davantage les outsiders que les favoris, ce qui corrige une partie du biais favori-outsider (Clarke et al., 2017). Pour chaque contrat, on prend le point médian entre l'offre et la demande quand l'écart est inférieur à 10 centimes, sinon le dernier prix.

**Consensus des marchés.** Moyenne pondérée : Polymarket 60 % (le plus liquide, plus de 180 M$ échangés), Kalshi 30 %, Manifold 10 % (monnaie fictive).

**Prévision combinée.** Agrégation logarithmique à poids égaux :

$$
\operatorname{logit}(p) = \tfrac12\operatorname{logit}(p_\text{modèle}) + \tfrac12\operatorname{logit}(p_\text{marché}),
$$

puis renormalisation. Les poids égaux sont un choix par défaut délibéré : sans historique de performance sur cette élection, ils sont difficiles à battre (« forecast combination puzzle », Stock & Watson 2004 ; Clemen 1989). Les deux sources sont complémentaires :

- les marchés intègrent ce que les sondages ne mesurent pas encore (alliances, désistements, calendrier judiciaire) ;
- le modèle apporte une incertitude explicite et n'a ni marché étroit ni biais de plateforme. Polymarket est inaccessible depuis la France, et ses parieurs ne sont pas des électeurs.

Le tableau de bord affiche toujours les trois chiffres : modèle, marchés et prévision combinée.

## 10. Archivage et notation des prévisions

`src/fe27/ledger.py`, `src/fe27/scoring.py`

### 10.1 Un journal qu'on ne peut pas réécrire

Chaque jour, les probabilités publiées sont ajoutées à `data/forecasts/ledger.csv`, une ligne par candidat. Chaque ligne contient :

- la probabilité de victoire et de qualification selon le modèle, les marchés et la prévision combinée ;
- la probabilité d'arriver en tête au premier tour ;
- l'intervalle du score de premier tour (10e, 50e et 90e centiles) ;
- l'heure de publication et la version du code (`model_version`, le commit Git), pour que les changements de modèle restent visibles au moment de la notation.

Le fichier n'accepte que des ajouts :

- un passage ne peut écrire que le bloc du jour, ou le remplacer s'il tourne plusieurs fois le même jour ;
- `ledger.append` refuse toute écriture sur un jour passé ;
- le workflow exécute `fe27 verify-ledger` avant chaque commit, ce qui compare le fichier à sa dernière version publiée. Si une prévision passée a changé, le workflow s'arrête.

Comme le fichier est commité chaque jour, l'historique Git date aussi chaque prévision. On ne pourra donc pas « améliorer » le passé après coup.

`data/forecasts/history.csv` est différent : il est recalculé à chaque passage et contient aussi les jours rétro-calculés (lignes `backfill`, recalculées pour chaque date depuis le 8 juillet 2026 avec les seuls sondages connus à cette date, mais avec les probabilités de candidature d'aujourd'hui et sans ajustement alt data). Il sert aux graphiques, pas à la notation.

### 10.2 Notation après le vote

Le soir de chaque tour, il suffit de remplir `config/results.yaml` (scores du premier tour, finalistes, vainqueur) puis de lancer `fe27 score`. Le workflow le fait aussi chaque jour. Le résultat va dans `data/forecasts/scores.json` et sur le tableau de bord. Pour chaque source (modèle, marchés, combinée) et pour chaque jour archivé, on calcule :

| Mesure | Définition | Lecture |
|---|---|---|
| Score de Brier du vainqueur | $\sum_c (p_c - \mathbb 1[c \text{ gagne}])^2$, avec une case « autre » pour la probabilité non attribuée | 0 = parfait, 2 = pire possible ; un tirage au hasard entre $K$ candidats fait $1 - 1/K$ |
| Log-score | $-\ln p(\text{vainqueur})$ | punit fortement les erreurs très confiantes |
| Brier de qualification | moyenne sur les candidats de $(p_q - \mathbb 1[\text{qualifié}])^2$ | même lecture, sur le premier tour |
| Score de premier tour | erreur absolue de la médiane, part des résultats dans l'intervalle 10–90 % | la couverture devrait être proche de 80 % |

Les mesures sont aussi données par horizon (plus de 120 jours, 61–120, 31–60, 8–30, dernière semaine). La question à trancher : le modèle, les marchés ou leur combinaison étaient-ils les plus justes, et à partir de quand ?

Une seule élection ne suffit pas à prouver qu'un modèle est bon ou mauvais : un favori à 70 % qui perd reste un événement fréquent. La notation dit surtout lequel des trois a été le plus juste, et si les probabilités annoncées étaient réalistes (calibration).

### 10.3 Ce qu'on peut déjà mesurer : 2017 et 2022 rejoués

En attendant 2027, `fe27 backtest` rejoue la simulation complète, semaine par semaine, sur les huit derniers mois des campagnes 2017 et 2022. Il n'utilise que les sondages connus à chaque date, et les paramètres d'incertitude sont calibrés **sur l'autre élection uniquement** (validation croisée). La liste finale des candidats est supposée connue, ce qui avantage un peu les dates les plus anciennes.

| | 2017 (Macron) | 2022 (Macron) |
|---|---|---|
| Chance moyenne donnée au vainqueur | 35 % | 87 % |
| À 140 jours, 60 jours, 7 jours du vote | 11 %, 53 %, 61 % | 93 %, 87 %, 97 % |
| Semaines où le vainqueur était favori | 31 % | 100 % |
| Score de Brier moyen (hasard) | 0,79 (0,90) | 0,03 (0,92) |

En 2022, le vainqueur a été bien identifié de bout en bout. En 2017, la campagne a basculé avec l'affaire Fillon (fin janvier) : le modèle ne donnait que 11 % à Macron en décembre, mais il bat le hasard et devient favori dès février. C'est l'ordre de grandeur à garder en tête pour 2027 : à cinq mois du vote, un événement de campagne peut retourner la course.

## 11. Limites connues

- **Les sondages peuvent se tromper ensemble.** L'erreur commune à tous les instituts n'est connue qu'à travers deux élections.
- **Reports de voix supposés stables.** Les $\delta$ et les forces de second tour sont estimés sur la période récente. Un ralliement ou un débat peut les changer.
- **Duels jamais sondés.** Lisnard face à Le Pen, par exemple, repose sur l'a priori de bloc, d'où une incertitude élargie et signalée sur le tableau de bord.
- **Candidatures tirées indépendamment** en dehors des groupes exclusifs (§6).
- **Wikipédia comme point unique de collecte.** Une modification de la mise en page des tableaux casserait le parseur. Les tests (`tests/test_polls.py`) et l'arrêt du pipeline sans sondage le rendent visible immédiatement.
- **Alt data jeune.** Son ajustement reste proche de zéro tant que son pouvoir prédictif n'est pas démontré.

## 12. Cadre légal

La loi n° 77-808 du 19 juillet 1977 assimile à des sondages « les opérations de simulation de vote réalisées à partir de sondages » (art. 1er). Elle en interdit la publication, la diffusion et le commentaire la veille et le jour de chaque tour (art. 11). Le pipeline refuse donc de publier une nouvelle prévision du samedi 0 h au dimanche 20 h (heure de Paris), les 17 et 18 avril puis les 1er et 2 mai 2027 (`pipeline.in_blackout`). Le site reste alors figé sur sa version du vendredi. Ce projet n'est pas un avis juridique.

## 13. Références

- Eilers, P. & Marx, B. (1996). *Flexible smoothing with B-splines and penalties*. Statistical Science.
- Bradley, R. A. & Terry, M. E. (1952). *Rank analysis of incomplete block designs*. Biometrika.
- Jackman, S. (2005). *Pooling the polls over an election campaign*. Australian Journal of Political Science.
- Linzer, D. (2013). *Dynamic Bayesian forecasting of presidential elections in the states*. JASA.
- Stock, J. & Watson, M. (2004). *Combination forecasts of output growth in a seven-country data set*. Journal of Forecasting.
- Clemen, R. (1989). *Combining forecasts: a review and annotated bibliography*. International Journal of Forecasting.
- Clarke, S., Kovalchik, S. & Ingram, M. (2017). *Adjusting bookmaker's odds to allow for overround*. American Journal of Sports Science.
- Wolfers, J. & Zitzewitz, E. (2004). *Prediction markets*. Journal of Economic Perspectives.
- Yasseri, T. & Bright, J. (2016). *Wikipedia traffic data and electoral prediction: towards theoretical and empirical foundations*. EPJ Data Science.
- Lewis-Beck, M., Nadeau, R. & Bélanger, É. (2012). *French Presidential Elections*. Palgrave.
