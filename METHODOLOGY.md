# Méthodologie

Ce document décrit comment le projet transforme les sondages, les marchés prédictifs et des données alternatives en probabilités pour les deux tours de l'élection présidentielle des **18 avril et 2 mai 2027**. Chaque étape correspond à un module de `src/fe27/`, et les paramètres cités sont ceux du code.
Les choix de modélisation ont été choisis pour etre les plus pertients possibles et en adéquation avec les données recues. 

## Sommaire

1. [Vue d'ensemble](#1-vue-densemble) · [résumé statistique](#11-en-résumé-statistique) · [ce qui est appris](#12-ce-qui-est-appris-et-sur-quelles-données)
2. [Données](#2-données)
3. [Agrégation des sondages de premier tour](#3-agrégation-des-sondages-de-premier-tour)
4. [Second tour : modèle de Bradley-Terry](#4-second-tour--modèle-de-bradley-terry)
5. [Données alternatives](#5-données-alternatives--un-ajustement-qui-doit-se-mériter)
6. [Incertitude sur les candidatures](#6-incertitude-sur-les-candidatures)
7. [Simulation de Monte-Carlo](#7-simulation-de-monte-carlo)
8. [Calibration historique (2017 et 2022)](#8-calibration-historique-2017-et-2022)
9. [Marchés prédictifs et prévision combinée](#9-marchés-prédictifs-et-prévision-combinée)
10. [Mesurer la précision du modèle](#10-mesurer-la-précision-du-modèle)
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
    E --> L[Journal des prévisions<br/>ledger.csv, ajout seul]
    O[Résultats officiels<br/>results.yaml] --> N[Notation<br/>Brier, log-score, calibration]
    L --> N
    N --> B
```

**La routine quotidienne.** GitHub Actions (`.github/workflows/daily.yml`) est programmé quatre fois par jour (vers 5 h, 10 h, 16 h et 21 h, heure de Paris), car GitHub retarde souvent de plusieurs heures, voire saute, les tâches programmées. Le premier créneau qui s'exécute publie la prévision du jour ; les suivants voient qu'elle existe déjà dans le journal et s'arrêtent aussitôt. La publication enchaîne :

1. `fe27 collect` : sondages, marchés, alt data et indicateurs économiques. Une source en panne n'arrête pas le pipeline : elle est journalisée et le modèle tourne avec les autres ;
2. `fe27 model` : agrégation, simulation, prévision combinée, ajout de la prévision du jour au journal (§10.2), notation (§10.3) et construction du site ;
3. `fe27 verify-ledger` : vérifie qu'aucune prévision des jours précédents n'a été modifiée, sinon le passage s'arrête ;
4. commit des données dans le dépôt, puis déploiement du tableau de bord sur GitHub Pages.

La veille et le jour de chaque tour, l'étape 2 ne publie rien (§12).

### 1.1 En résumé statistique

Le modèle assemble des **modèles linéaires pénalisés**, qui sont l'équivalent bayésien de régressions avec un a priori gaussien. Ils sont reliés par une **simulation de Monte-Carlo**, puis combinés aux marchés.

| Brique | Modèle statistique | Estimation | Section |
|---|---|---|---|
| Moyenne des sondages (1er tour) | régression avec tendance lisse (P-spline), effets instituts et effets de scénario | moindres carrés pondérés pénalisés, forme fermée | §3 |
| Second tour | modèle de comparaisons par paires de Bradley-Terry, en logit (même logique qu'un classement Elo) | moindres carrés pondérés pénalisés, a priori par bloc (Bayes empirique) | §4 |
| Alt data | régression ridge bayésienne, a priori centré sur un effet nul | a posteriori gaussien exact, validation hors échantillon | §5 |
| Candidatures | variables de Bernoulli, tirage catégoriel pour le RN | probabilités données par le marché | §6 |
| Incertitude jusqu'au vote | marche aléatoire avec plancher, bruit de Student à 5 degrés de liberté | moindres carrés sur les erreurs de 2017 et 2022 | §7, §8 |
| Marchés | retrait de la marge par la méthode des puissances | sans estimation | §9 |
| Combinaison | moyenne des logits à poids égaux (moyenne géométrique des cotes) | poids fixé | §9 |
| Évaluation | règles de score propres : Brier, log-score | | §10 |

**Lecture bayésienne des pénalités.** Une estimation de la forme

$$\hat\beta = (X^\top W X + P)^{-1} X^\top W y$$

où $W$ contient l'inverse des variances des observations et $P$ les pénalités, est le **mode a posteriori** d'un modèle gaussien avec un a priori $\beta \sim \mathcal N(0, P^{-1})$ (« ridge »). La matrice $(X^\top W X + P)^{-1}$, multipliée par la variance résiduelle, donne la covariance des paramètres. C'est elle qui fournit l'incertitude de la moyenne actuelle des sondages et des forces de second tour, ensuite propagée dans la simulation.

**Erreur de simulation.** Les probabilités publiées sont des fréquences sur 20 000 tirages. L'erreur Monte-Carlo vaut $\sqrt{p(1-p)/20\,000}$, soit au plus ±0,35 point pour une probabilité de 50 %. Elle est négligeable devant l'incertitude du modèle.

**Pourquoi pas plus sophistiqué ?** Il n'y a ni MCMC ni réseau de neurones. Avec quelques centaines de sondages par an et deux élections pour calibrer l'incertitude, un modèle plus flexible surapprendrait, et des modèles linéaires régularisés restent lisibles et testables. L'étape suivante naturelle serait un modèle compositionnel joint (§11).

### 1.2 Ce qui est appris, et sur quelles données

| Élément | Données | Fréquence |
|---|---|---|
| Tendance, effets instituts, reports de voix (1er tour) | sondages 2027 des 240 derniers jours, tous scénarios (Wikipédia) | réestimé chaque jour |
| Forces de second tour | sondages de duel des 420 derniers jours, demi-vie de 75 jours | réestimé chaque jour |
| Effet de l'alt data | campagne 2027 uniquement : vues Wikipédia depuis novembre 2025, Google Trends, presse, réseaux | réestimé chaque jour |
| Probabilités de candidature | prix Polymarket « qui sera sur le bulletin ? », ou a priori de `config/candidates.yaml` | lu chaque jour |
| Dérive du 1er tour ($a$, $b$), erreur et biais du 2nd tour | sondages 2017 (Wikipédia) et 2022 (NSPPolls) comparés aux résultats | figé, recalculé par `fe27 backtest` |
| Lissage (pénalités du P-spline) | grille testée sur 2017 et 2022 | figé |
| Pente de l'incertitude des duels jamais vus, part du biais historique conservée (60 %), poids modèle/marchés (50/50), effet de plan, a priori de l'alt data | choix argumentés, voir les sections correspondantes | fixé à la main |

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

**Pourquoi Wikipédia pour les sondages ?** C'est le seul recensement gratuit, exhaustif et structuré qui garde **tous les scénarios** testés par chaque institut. En 2026, chaque enquête teste jusqu'à six listes de candidats (avec ou sans Philippe, Attal, Lagarde, Villepin…), et ces variations sont l'information la plus précieuse du modèle (§3.2). Le parseur reconstruit la grille des tableaux (cellules fusionnées), normalise les noms d'instituts et de candidats, et rattache automatiquement un candidat nouveau dans un bloc « autres ». Les doublons entre tableaux sont éliminés par la signature des scores, et les scénarios dont le total n'est pas compris entre 85 et 115 % sont écartés. Les noms sont rapprochés d'une source à l'autre : nom seul (« Mélenchon LFI »), accents (« Eric Zemmour »), particule (« Christine de Lagarde »).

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

Ces erreurs portent sur les scores. Le rejeu complet des probabilités de victoire sur les deux campagnes, qui mesure la précision du modèle tel qu'il est publié, est présenté au §10.1.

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

## 10. Mesurer la précision du modèle

`src/fe27/backtest.py`, `src/fe27/ledger.py`, `src/fe27/scoring.py`

Un modèle de prévision se juge sur des prévisions faites **avant** de connaître le résultat. Le projet le fait de deux façons : en rejouant les campagnes passées (§10.1) et en archivant chaque jour les prévisions de 2027 pour les noter après le vote (§10.2 à §10.5).

### 10.1 Ce qu'on peut déjà mesurer : 2017 et 2022 rejoués

`fe27 backtest` rejoue la simulation complète des deux tours, semaine par semaine, sur les huit derniers mois des campagnes 2017 et 2022 :

- seuls les sondages publiés à chaque date sont utilisés ;
- les paramètres d'incertitude (dérive du premier tour, erreur et biais du second tour) sont calibrés **sur l'autre élection uniquement** (validation croisée « une élection laissée de côté ») ;
- la liste finale des candidats est supposée connue, ce qui avantage un peu les dates les plus anciennes (en 2027, l'incertitude sur les candidatures s'ajoute).

| | 2017 (Macron) | 2022 (Macron) |
|---|---|---|
| Chance moyenne donnée au vainqueur | 35 % | 87 % |
| À 140 jours, 60 jours, 7 jours du vote | 11 %, 53 %, 61 % | 93 %, 87 %, 97 % |
| Semaines où le vainqueur était favori | 31 % | 100 % |
| Chance moyenne donnée aux deux vrais finalistes | 62 % | 78 % |
| Score de Brier moyen (tirage au hasard) | 0,79 (0,90) | 0,03 (0,92) |
| Score de compétence par rapport au hasard (§10.4) | 0,11 | 0,96 |

En 2022, le vainqueur a été bien identifié de bout en bout. En 2017, la campagne a basculé avec l'affaire Fillon (fin janvier). Le modèle ne donnait que 11 % à Macron en décembre, puis il est devenu favori à partir de février. Sur l'ensemble de la campagne, il fait un peu mieux que le hasard. C'est l'ordre de grandeur à garder en tête pour 2027 : à cinq mois du vote, un événement de campagne peut retourner la course. Les résultats détaillés sont dans `data/backtest/winprob.csv` et sur le tableau de bord.

### 10.2 Un journal des prévisions qu'on ne peut pas réécrire

Chaque jour, la prévision publiée est ajoutée à `data/forecasts/ledger.csv`, une ligne par candidat :

| Colonne | Contenu |
|---|---|
| `date`, `published_at` | jour de la prévision et heure exacte de publication (UTC) |
| `model_version` | commit Git du code qui l'a produite, pour repérer les changements de modèle au moment de la notation |
| `p_run` | probabilité d'être candidat |
| `p_win_model`, `p_win_market`, `p_win_combined` | probabilité de victoire : modèle, marchés, prévision combinée |
| `p_qualify_model`, `p_qualify_market`, `p_qualify_combined` | probabilité de qualification pour le second tour |
| `p_first_model` | probabilité d'arriver en tête au premier tour |
| `share_q10`, `share_q50`, `share_q90` | score de premier tour : 10e centile, médiane, 90e centile (si candidat) |

Le fichier n'accepte que des ajouts :

- un passage ne peut écrire que le bloc du jour, ou le remplacer s'il tourne plusieurs fois le même jour ;
- `ledger.append` refuse toute écriture sur un jour passé ;
- avant chaque commit, `fe27 verify-ledger` compare le fichier à sa dernière version publiée. Si une prévision passée a changé, le passage s'arrête.

Comme le fichier est commité chaque jour, l'historique Git date aussi chaque prévision. On ne pourra donc pas « améliorer » le passé après coup.

`data/forecasts/history.csv` est un autre fichier, qui sert aux graphiques. Il est recalculé à chaque passage et contient aussi des jours rétro-calculés (lignes `backfill` depuis le 8 juillet 2026, avec les seuls sondages connus à chaque date, mais les probabilités de candidature d'aujourd'hui et sans alt data). Ces lignes ne sont **jamais notées** : seules comptent les prévisions réellement publiées.

### 10.3 Notation après le vote

`fe27 score` compare le journal aux résultats officiels saisis dans `config/results.yaml` et écrit `data/forecasts/scores.json`, repris sur le tableau de bord. Il tourne chaque jour : tant que les résultats ne sont pas saisis, il se contente de compter les jours archivés. Les prévisions datées du jour du vote ou d'après sont exclues. Pour chaque source (modèle, marchés, prévision combinée) et chaque jour archivé :

| Mesure | Définition | Lecture |
|---|---|---|
| Score de Brier du vainqueur | $\sum_c (p_c - \mathbb 1[c \text{ gagne}])^2$, plus une case « autre » pour la probabilité non attribuée aux candidats listés | 0 = parfait, 2 = pire possible ; un tirage au hasard entre $K$ candidats fait $1 - 1/K$ |
| Log-score du vainqueur | $-\ln p(\text{vainqueur})$, avec $p$ plancher à 0,001 | punit fortement les erreurs très confiantes |
| Brier de qualification | moyenne sur les candidats de $(p_q - \mathbb 1[\text{qualifié}])^2$ | même lecture, sur le premier tour |
| Log-score de qualification | $-\ln p_q(A) - \ln p_q(B)$ pour les deux finalistes $A$ et $B$ | |
| Erreur sur les scores (modèle) | écart absolu entre la médiane annoncée et le score réel, par candidat | en points |
| Couverture (modèle) | part des scores réels dans l'intervalle 10e–90e centile | devrait être proche de 80 % |

Chaque mesure est donnée en moyenne sur toute la campagne, pour la dernière prévision avant le vote et par horizon (plus de 120 jours, 61–120, 31–60, 8–30, dernière semaine). Le score de Brier et le log-score sont des règles de notation **propres** : on obtient le meilleur score attendu en annonçant ses vraies probabilités, ce qui empêche de « jouer » la notation (Gneiting & Raftery, 2007).

Une probabilité absente compte pour 0. Par exemple, un candidat que les marchés ne cotent pas reçoit 0 pour la source « marchés ». Un vainqueur absent du journal tombe dans la case « autre ».

### 10.4 Lire les résultats

- **Comparer les trois sources sur les mêmes jours.** La question est de savoir si le modèle, les marchés ou leur combinaison ont été les plus justes, et à partir de quand.
- **Comparer au hasard.** Le score de compétence $1 - \text{Brier}/\text{Brier}_{\text{hasard}}$ vaut 1 pour une prévision parfaite, 0 pour une prévision qui ne fait pas mieux qu'un tirage au sort entre les candidats, et devient négatif si elle fait pire.
- **Une seule élection ne prouve rien à elle seule.** Un favori à 70 % qui perd reste un événement fréquent. Les prévisions quotidiennes sont très corrélées entre elles : 140 jours archivés ne font pas 140 tests indépendants, et un test statistique formel d'écart entre sources aurait peu de puissance. La notation de 2027 s'ajoute à celle de 2017 et 2022 (§10.1), et c'est l'accumulation qui permettra de conclure.
- **La couverture des intervalles** est le test le plus informatif dès 2027, car elle porte sur une douzaine de candidats à la fois : si bien moins de 80 % des scores réels tombent dans les intervalles à 80 %, la dérive de campagne (§7) était sous-estimée.

### 10.5 Procédure des soirs d'élection

1. **Dimanche 18 avril 2027, après 20 h** : dans `config/results.yaml`, saisir les scores du premier tour (en % des exprimés, noms identiques à ceux du tableau de bord) et les deux finalistes.
2. Lancer **Actions → Daily forecast → Run workflow**, ou attendre le passage du lendemain matin. La qualification et les scores sont notés.
3. **Dimanche 2 mai 2027, après 20 h** : saisir le vainqueur et relancer. La notation finale s'affiche.
4. Après la proclamation officielle par le Conseil constitutionnel, corriger les chiffres si nécessaire. La notation est recalculée, mais le journal des prévisions, lui, ne change pas.

## 11. Limites connues

- **Les sondages peuvent se tromper ensemble.** L'erreur commune à tous les instituts n'est connue qu'à travers deux élections.
- **Reports de voix supposés stables.** Les $\delta$ et les forces de second tour sont estimés sur la période récente. Un ralliement ou un débat peut les changer.
- **Duels jamais sondés.** Lisnard face à Le Pen, par exemple, repose sur l'a priori de bloc, d'où une incertitude élargie et signalée sur le tableau de bord.
- **Candidatures tirées indépendamment** en dehors des groupes exclusifs (§6).
- **Wikipédia comme point unique de collecte.** Une modification de la mise en page des tableaux casserait le parseur. Les tests (`tests/test_polls.py`) et l'arrêt du pipeline sans sondage le rendent visible immédiatement.
- **Alt data jeune.** Son ajustement reste proche de zéro tant que son pouvoir prédictif n'est pas démontré.
- **Estimation candidat par candidat.** Tendance, effets instituts et reports sont estimés séparément pour chaque candidat, puis renormalisés à 100 %. Un modèle compositionnel joint, par exemple un modèle d'état multinomial bayésien comme ceux de Linzer (2013) ou de *The Economist*, respecterait directement la contrainte de somme et partagerait l'information entre candidats.
- **Peu d'élections pour juger.** La précision n'est mesurée que sur 2017, 2022 et bientôt 2027 (§10.4). Le rejeu historique suppose de plus la liste des candidats connue à l'avance.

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
- Brier, G. (1950). *Verification of forecasts expressed in terms of probability*. Monthly Weather Review.
- Gneiting, T. & Raftery, A. (2007). *Strictly proper scoring rules, prediction, and estimation*. JASA.
