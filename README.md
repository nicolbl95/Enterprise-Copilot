---
title: Enterprise Knowledge Copilot
emoji: 🤖
colorFrom: indigo
colorTo: purple
sdk: gradio
sdk_version: 6.19.0
app_file: app.py
python_version: "3.11"
models:
  - BAAI/bge-small-en-v1.5
tags:
  - rag
  - langgraph
  - fastapi
  - anthropic
  - qdrant
  - fr
  - en
short_description: RAG multi-agents bilingue sur documentation d'entreprise
---

# 🤖 Enterprise Knowledge Copilot

![Python 3.11 Space](https://img.shields.io/badge/Python-3.11_Space-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Gradio 6](https://img.shields.io/badge/Gradio-6.19-FF7C00?style=for-the-badge&logo=gradio&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-121212?style=for-the-badge&logo=langchain&logoColor=white)
![Qdrant embarqué](https://img.shields.io/badge/Qdrant-Embarqu%C3%A9_DC244C?style=for-the-badge&logo=qdrant&logoColor=white)
![Anthropic Claude](https://img.shields.io/badge/Claude-Anthropic-191919?style=for-the-badge&logo=anthropic&logoColor=white)
![RAG bilingue](https://img.shields.io/badge/RAG-FR_%2F_EN-7B3FE4?style=for-the-badge&logoColor=white)

## 📖 Description

**Enterprise Knowledge Copilot** interroge une documentation d'entreprise avec une
architecture **RAG multi-agents**. La démo simule l'assistant de connaissance interne
de **NovaTech Industries** (entreprise fictive) à partir d'un manuel d'entreprise PDF.

Chaque réponse est **sourcée par page** (`NovaTech.pdf — p. 23`), le **parcours des
agents** est affiché, et une évaluation **LLM-as-judge** donne des scores de fidélité,
pertinence et complétude. L'interface est **bilingue FR / EN** : la langue choisie
s'impose à la réponse, même si le document est en français.

🔗 **Démo publique, sans compte et sans clé API côté visiteur :**
<https://huggingface.co/spaces/nicolbl95/enterprise-knowledge-copilot>

---

## 🧠 Architecture

```text
Navigateur
   ↓  (aucune authentification)
Gradio  interface/gradio_app.py            →  sert $PORT (7860)
   ↓  HTTP interne, JSON
FastAPI  api/routes/chat.py                →  127.0.0.1:8000 (processus fils)
   ↓
LangGraph  core/graph.py → agents/orchestrator.py
   ↓
1. retrieve   Qdrant embarqué (en mémoire) + BAAI/bge-small-en-v1.5
2. grade      routeur Claude : le contexte suffit-il ?  → generate | web_search
3. generate   Claude (contexte + historique + langue)
4. evaluate   LLM-as-judge (jamais bloquant)
   ↓
Réponse + sources (page) + parcours agents + scores + tokens
```

### Recherche vectorielle embarquée

Le projet **n'utilise aucun service vectoriel externe**. La base Qdrant tourne dans
le processus FastAPI (`QdrantClient(":memory:")`) et est alimentée par un **index
pré-calculé versionné** :

| Élément | Valeur |
| --- | --- |
| Index | `knowledge/novatech_index.json` (versionné, ~315 Kio) |
| Points | 69 passages pour 28 pages |
| Modèle | `BAAI/bge-small-en-v1.5`, 384 dims, cosinus, chargé **une fois par processus** |
| Chunking | fenêtre de 110 mots, recouvrement 20, **bandeaux de page répétés supprimés** |
| Signature | schéma + version chunker + modèle + instructions + `sha256` du PDF |
| Fallback | index absent / illisible / incompatible → **reconstruction automatique** |

La suppression des bandeaux répétés (en-tête/pied de page) est la correction de
retrieval la plus efficace mesurée : elle remontait dans ~17 mots sur 180 de chaque
chunk et monopolisait la similarité au profit du nom de l'entreprise, ce qui excluait
le tableau des certifications (p. 23) du top-k. Après correction, la page 23 réapparaît
au rang 2 et le MRR passe de **0,379 → 0,490** à taille de chunk inchangée.

### Choix de l'encodeur (mesuré, pas supposé)

Trois encodeurs candidats ont été comparés sur un jeu FR + EN avec un jeu de questions
**tenu en réserve** (jamais utilisé pour régler quoi que ce soit) :

| Encodeur | recall@8 FR | recall@8 EN | disque |
| --- | --- | --- | --- |
| **BAAI/bge-small-en-v1.5 (retenu)** | **1,000** | **0,714** | **134 Mio** |
| intfloat/multilingual-e5-small | 0,929 | 0,714 | 470 Mio |
| sentence-transformers/paraphrase-multilingual-MiniLM | 0,929 | 0,643 | 470 Mio |

### Pertinence : le score cosine ne suffit pas

Mesure sur 37 questions (`evaluation/metrics/score_bands.json`) : les scores top-1 se
recouvrent — médiane **0,687** pour les questions couvertes par le PDF, **0,577** hors
sujet, **0,689** pour des questions sur NovaTech sans réponse dans le document. Aucun
seuil absolu ne peut donc juger la pertinence sans provoquer de faux refus : le
`SIMILARITY_FLOOR` reste un simple coupe-circuit anti-bruit, et **la décision appartient
au grader LLM**.

Sur 23 questions testées (`evaluation/metrics/grader_decisions.json`) : **12/12**
questions pertinentes conservent leur contexte, **11/11** questions hors sujet ou hors
document sont écartées. Les passages écartés par le grader sont **retirés du contexte et
des sources** : une question hors sujet renvoie une déclaration d'absence, jamais une
citation inventée.

---

## 🛡️ Résilience

Contraintes de conception, toutes vérifiées par injection de pannes réelle :

* **Un modèle d'embedding et un client Anthropic par processus** (pool de connexions réutilisée).
* **Délais explicites partout** : `LLM_CONNECT_TIMEOUT=10s`, `LLM_READ_TIMEOUT=120s`,
  retry SDK borné `LLM_MAX_RETRIES=2` (vérifié : 3 tentatives sur 503, **1 seule** sur 401).
* **`/health` ≠ `/ready`** : `/health` constate le processus, `/ready` exige des points
  vectoriels, un appel Claude valide et l'état de la télémétrie.
* **Aucune question acceptée avant que le pipeline ne soit prêt** : l'interface verrouille
  la zone de saisie tant que `/ready` n'est pas vert (sonde toutes les 4 s), et le backend
  renvoie `503` avec un message dans la langue choisie.
* **Une panne secondaire ne bloque jamais une réponse valide** : évaluateur en panne →
  réponse conservée, score annoncé indisponible ; routeur en panne → génération directe
  depuis les documents ; Langfuse injoignable → mode `degrade`, pipeline continue.
* **Une panne définitive du fournisseur ferme la démonstration, sans la déguiser** :
  401/402/403/404 et le message « credit balance is too low » (Anthropic répond HTTP 400,
  pas 402) sont classés `permanent` par `classify_llm_error`. Le backend abaisse alors sa
  readiness, refuse les questions suivantes **avant** tout appel payant, et l'interface
  affiche un bandeau rouge nommant la cause (`credits du fournisseur épuisés`) au lieu d'un
  « initialisation en cours » mensonger qui ferait cliquer les visiteurs dans le vide.
* **Concurrence bornée** : `MAX_CONCURRENT_RUNS` (sémaphore) + limiteur glissant par
  adresse (`RATE_LIMIT_REQUESTS/RATE_LIMIT_WINDOW_S`) → refus `503`/`429` lisibles, pas
  de file infinie ni d'explosion de la facture API.
* **Backend surveillé** : `app.py` relance le processus uvicorn s'il meurt (3 relances)
  et remonte ses logs dans ceux du Space.
* **Aucune divulgation** : pas de traceback, pas de clé, pas d'en-tête dans les réponses
  HTTP ni dans les logs (`core/telemetry.py` masque tout champ KEY/TOKEN/SECRET/PASSWORD).

### Résultats d'injection de pannes

13 scénarios in-processus et 6 scénarios sur de vrais processus uvicorn
(`evaluation/metrics/test_faults.json`, 19/19) : index absent, index tronqué, index de mauvaise
dimension, Qdrant Cloud forcé et injoignable, question hors sujet, évaluateur en panne,
routeur en panne, 503 transitoire, coupure réseau persistante, 401 réel, Langfuse mort,
clé API invalide, limites de fréquence, backend tué.

S'y ajoutent 10 contrôles obtenus sur une **panne réelle et non simulée** : le compte
Anthropic de l'environnement de développement a vu ses crédits passer à zéro en cours de
tests. `evaluation/metrics/test_provider_gate.json` vérifie que `/ready` refuse (503) en
nommant `provider_kind="billing"`, que `llm_ok` tombe à `false` alors que la base vectorielle
reste chargée (69 points), que les questions FR et EN reçoivent un message d'indisponibilité
localisé sans la moindre fuite du message fournisseur, et qu'ensuite **aucun appel payant
n'est retenté** (0 exécution de graphe mesurée après le premier refus).

---

## ⚙️ Configuration

Les variables d'environnement ont toutes un défaut fonctionnel : **aucune n'est
obligatoire pour démarrer**, sauf `ANTHROPIC_API_KEY`.

| Variable | Défaut | Rôle |
| --- | --- | --- |
| `ANTHROPIC_API_KEY` | — | **seul secret requis** (génération, routage, évaluation) |
| `ANTHROPIC_MODEL` | `claude-sonnet-4-6` | modèle utilisé |
| `LLM_READ_TIMEOUT` / `LLM_CONNECT_TIMEOUT` | `120` / `10` | délais HTTP vers Anthropic |
| `LLM_MAX_RETRIES` | `2` | tentatives supplémentaires bornées |
| `QDRANT_URL` / `QDRANT_API_KEY` | — | **optionnel** : serveur Qdrant (cloud ou local) |
| `QDRANT_PREFER_CLOUD` | `false` | base vectorielle **dans le processus** (`QdrantClient(":memory:")`) ; à `true` on tente Qdrant distant, avec repli embarqué si injoignable |
| `QDRANT_TIMEOUT` | `10` | délai de la sonde `get_collections()` vers un Qdrant distant |
| `VECTOR_INDEX_PATH` | `knowledge/novatech_index.json` | index pré-calculé |
| `KNOWLEDGE_SOURCE_DIR` | `interface/assets` | PDF sources de la reconstruction |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `110` / `20` | découpage (invalide l'index si changé) |
| `RETRIEVAL_TOP_K` / `SIMILARITY_FLOOR` | `8` / `0.20` | retrieval |
| `MAX_CONCURRENT_RUNS` | `3` | exécutions simultanées max |
| `RATE_LIMIT_REQUESTS` / `RATE_LIMIT_WINDOW_S` | `12` / `60` | budget par visiteur |
| `MAX_QUESTION_CHARS` | `800` | garde-fou anti-abus |
| `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` | — | **optionnel**, télémesure jamais bloquante |
| `USE_REDIS_CHECKPOINT` | `false` | checkpoint LangGraph Redis (optionnel) |
| `BOOT_DEADLINE_S` | `420` | délai max avant l'échec de démarrage |

---

## 📂 Structure

```text
├── app.py                      # point d'entrée Space : backend fils + attente /ready + Gradio
├── api/routes/chat.py          # /chat /ready /health /ingest, readiness, limites, mapping d'erreurs
├── core/graph.py               # graphe public, prepare(), sonde LLM/télémétrie/checkpoint
├── agents/orchestrator.py      # retrieval → grading → génération → évaluation, usage tokens
├── agents/evaluator.py         # parsing et normalisation des scores LLM-as-judge
├── agents/ingestion.py         # ingestion vers Qdrant (embarqué ou distant)
├── core/vector_store.py        # Qdrant embarqué, chunking, signature, reconstruction auto
├── core/telemetry.py           # logs structurés par étape, masquage des secrets
├── knowledge/novatech_index.json   # index vectoriel pré-calculé (versionné, volontairement)
├── interface/gradio_app.py     # interface bilingue, verrou de disponibilité, sources et scores
├── evaluation/                 # jeux de questions, oracles PDF, métriques et harnais de test
└── docker-compose.yml          # services OPTIONNELS (profils), non utilisés par la démo
```

---

## 🚀 Déploiement Hugging Face

Le Space fonctionne en **`sdk: gradio`** (builder géré, `cpu-basic` : 2 vCPU, 16 Go de
RAM, 50 Go de disque non persistant, un
seul réplica). Conséquences assumées :

* **Pas de `Dockerfile`** : le builder géré l'ignore. Un `Dockerfile` vide traînait dans
  le dépôt, il a été supprimé ; basculer en `sdk: docker` serait un changement de mode de
  déploiement, pas une correction.
* **Pas de stockage persistant** : c'est précisément pour cela que l'index vectoriel est
  **versionné dans le dépôt** (315 KiB). Pipeline prêt en 18,2 s avec l'index du dépôt —
  chargement du modèle d'embedding inclus — contre 24,3 s quand il faut le reconstruire
  (mesures `autonomy.py`).
* **Modèle d'embedding pré-déclaré** (`models:` du frontmatter) pour qu'il soit déjà
  présent dans le cache du conteneur après un rebuild d'image.
* **Secrets** : `ANTHROPIC_API_KEY` (obligatoire), `LANGFUSE_*` (optionnels) dans les
  Variables du Space. Aucune clé n'est envoyée au navigateur, l'appel Anthropic part du
  backend.
* **Accès public sans authentification** (`gated: false`), protégé par limites de débit.

`app.py` démarre uvicorn en processus fils, **attend `/ready`** (pas `/health`), puis
lance Gradio sur `$PORT`. Les logs du backend sont remontés avec le préfixe `[backend]`.

### Procédure de mise à jour

```bash
# depuis la copie locale du dépôt
python -m compileall -q app.py api core agents interface     # 1. syntaxe
python -u evaluation/harness.py inprocess                    # 2. injections de pannes
python -u evaluation/backend_grid.py                         # 3. grille fonctionnelle
git add -A && git commit -m "..."                            # 4. GitHub
git push origin main
git push spaces main                                         # 5. Hugging Face
# 6. vérifier que le sha publié == sha poussé, puis suivre les logs de build/run
curl -H "Authorization: Bearer $HF_TOKEN" \
  https://huggingface.co/api/spaces/nicolbl95/enterprise-knowledge-copilot
```

---

## 📊 Validation

Deux colonnes seulement comptent : **ce qui a été réellement mesuré** et **ce qui est
simulé ou estimé**. Aucun score n'est présenté comme objectif s'il sort d'un bouchon local.
Plateforme de mesure : Windows, Python 3.14.6, `cpu` local — le Space vise Python 3.11,
l'écart est rappelé plus bas.

### Qualité documentaire (jeu **HELDOUT** : 15 questions jamais utilisées pour régler quoi que ce soit)

| Indicateur | Valeur | Nature |
|---|---|---|
| recall@8 | **0,867** (12/15) | mesuré (`retrieval_quality.json`) |
| recall@1 | 0,400 | mesuré |
| MRR | 0,549 | mesuré |
| rappel français (9 questions) | **1,000**, MRR 0,559 | mesuré |
| rappel anglais (6 questions) | 0,667, MRR 0,533 | mesuré |
| Page citée = page de l'oracle | 0,867 (1,000 en FR) | mesuré |
| Questions non récupérables | « EN headcount » (rang 17), « EN payment » (hors top-20) | mesuré |
| Contrôle de surapprentissage | Δ recall TUNED→HELDOUT = −0,133, Δ MRR = **+0,098** | mesuré |
| Latence de la recherche vectorielle | médiane **31 ms**, max 33 ms (top-8, base en mémoire) | mesuré |
| Passages uniques / redondants | 6,3 pages uniques, 0,2 paire redondante pour top-8 | mesuré |
| Contexte rendu au générateur | 4 987 caractères ≈ **1 385 tokens** par question | mesuré en caractères, tokens **estimés** (÷ ≈3,6) |

Le jeu TUNED (6 questions de réglage) sert uniquement de témoin : il affiche rappel 1,000 /
MRR 0,451. Le MRR du jeu HELDOUT étant **supérieur**, les réglages ne sont pas un ajustement
aux questions d'exemple.

### Disponibilité et robustesse (processus réels, lancés depuis ce dépôt)

| Suite | Résultat | Ce qui est réellement exercé |
|---|---|---|
| `boot.py` — `app.py` réel | **9/9** | interface publique à 18,4 s, pipeline prêt à 13,8 s, backend tué puis relancé en 20,7 s, aucune clé ni traceback dans la page (198 261 caractères analysés) |
| `ui_gate.py` — interface contre un vrai backend | **14/14** | panne **réelle** : bannière FR **et** EN, verrou d'envoi maintenu après un clic de langue, câblage Gradio vérifié (`status_md` bien dans les sorties du bouton), réponse affichée sans texte documentaire inventé |
| `harness.py all` — injections de pannes | **19/19** | Langfuse injoignable, Qdrant Cloud mort, gRPC injoignable, index absent/tronqué, 401, 429, 529, panne enveloppée par LangGraph, backend tué en cours de service |
| `autonomy.py` — autonomie du Space | **9/9** | reconstruction sans index 24,3 s, rechargement de l'index versionné 18,2 s, index corrompu écarté puis reconstruit, deux processus sur le même fichier sans verrou |
| `backend_grid.py` — grille HTTP | **15/15** | concurrence, limiteur par adresse, isolation de session, 413/422, `/ingest` verrouillé, non-divulgation — **fournisseur bouchonné** |
| `provider_gate.py` — verrou fournisseur | **10/10** | panne **réelle** (crédits épuisés) : `/ready` 503 avec `provider_kind=billing`, question refusée avant appel payant |
| `real_grid.py` — grille à appels réels | **5/6** (`real_grid.json`) | backend + Claude réels : la seule ligne échouée est `/ready` = 200, impossible sans crédit fournisseur (attendu 301 s) ; le sentier bloqué est mesuré (503 à cause nommée `billing`, question coupée avant l'appel payant, base vectorielle intacte à 69 points) |

### Génération réellement obtenue de Claude (mesurée le 2026-12-24 à 17:52, avant l'épuisement des crédits)

| Question | Latence | Sources retournées | Auto-évaluation |
|---|---|---|---|
| Certifications obtenues / en cours | 10,0 s | p. 2, p. 23 | fidélité 0,85 · pertinence 1,0 · complétude 0,95 |
| Remise pour 36 mois | 7,3 s | p. 12, p. 13 | 1,0 · 1,0 · 1,0 |
| Délai Business Critical | 7,0 s | p. 14, p. 24 | 0,85 · 1,0 · 0,9 |
| Budget formation | 10,0 s | p. 18, p. 20 | 1,0 · 1,0 · 1,0 |
| RPO / RTO Premium | 9,8 s | p. 12, p. 9 | non évaluée (coupe crédits en cours de route) |

5 questions sur 5 ont cité une page où le fait attendu figure (contrôle `attendu=[...]
present=[(..., True)]`). Les 6 contrôles suivants de cette même grille ont échoué avec un
HTTP 500 « erreur interne » — **bug produit, depuis corrigé** : une erreur fournisseur
enveloppée par LangGraph était reclassée en erreur inconnue. La correction (classification
consciente de la chaîne d'exceptions, `core/telemetry.py` + `api/routes/chat.py`) est
vérifiée par `provider_gate.py` et par le contrôle 11 de `harness.py`.

### Empreinte et coût

| Grandeur | Valeur | Nature |
|---|---|---|
| RAM pic, arbre complet (backend + embedding) | 658 MiB en grille, 840 MiB avec Gradio | mesuré |
| Taille de l'index versionné | 315 KiB (69 points, 384 dimensions) | mesuré |
| Cache du modèle d'embedding | 11,2 GiB sur disque, retéléchargé après rebuild d'image | mesuré |
| Entrées par question | ≈ 2 400 tokens, dont **1 385 tokens de contexte vectorisé** (4 987 caractères réellement mesurés sur le jeu HELDOUT) et le reste en consigne système | volume **mesuré** en caractères, tokens **estimés** (÷ ≈3,6) ; comptage Anthropic non obtenu |
| Sorties par question | ≈ 500 tokens | **estimation** — les 5 générations réellement obtenues de Claude n'ont pas laissé de comptage `usage` dans l'artefact, et les crédits ont été coupés avant qu'on puisse le relever |
| Coût par question | ≈ 0,015 $ (Sonnet 4.6, 3 $/M entrées, 15 $/M sorties) | **estimation** sur tarifs publics, non facturés mesurés |
| Questions simultanément servies | 2 servies, 3 refusées proprement (5 visiteurs) ; plafond par défaut `MAX_CONCURRENT_RUNS=3` | mesuré en simulé |

### Space publique

Les contrôles anonymes sur `https://nicolbl95-enterprise-knowledge-copilot.hf.space`
(`evaluation/public_probe.py` → `public_validation_*.json`) sont **le seul verdict qui vaille
pour la démonstration** : ils sont rejoués sans token, sans session connectée, via l'interface
Gradio publique — le seul port exposé par un Space `sdk: gradio`.

**Avant la correction** (sha `81a9a5cf`, mesuré 2026-12-24 21:04, aucune authentification) — la
panne d'origine s'y reproduit mot pour mot :

```
❌ Erreur HTTP pendant l'appel API : 500 Server Error for url: http://localhost:8000/chat
Détail : {'detail': '[Errno 104] Connection reset by peer'}
```

6 questions sur 6 en échec (0,9 s chacune), aucune source paginée, et le message technique
interne était affiché au visiteur.

**Après la correction** — dernière campagne sur la révision `9f2cdfcc` (GitHub `88098ab`),
mesurée 2026-12-24 21:53 puis 21:58 après un **redémarrage réel de la Space** (`POST
/api/spaces/…/restart`, les deux campagnes sont identiques, **6/14**) ; la campagne précédente
sur `28bd7a89` (21:27 et 21:30, harness à 12 contrôles) donnait déjà 4/12 avec le même motif
d'échec. Une troisième campagne (**6/14**, veille/reprise 0,3 s) a été rejouée sur la révision
finale `2a58eb46`, celle qui est en ligne, après synchronisation complète des deux dépôts :

| Grandeur | Valeur mesurée | Nature |
|---|---|---|
| Code réellement servi par la Space | 4 marqueurs de la correction retrouvés dans `interface/gradio_app.py` lu en `raw/main` à la révision `9f2cdfcc` (26 940 caractères) | mesuré, production |
| Réponse HTTP de la page publique, sans token | 200 | mesuré, production |
| Délai de reprise après veille | 0,4–0,5 s | mesuré, production |
| Voyant d'état visible | « 🛑 Démonstration indisponible — les crédits du fournisseur Claude sont épuisés » | mesuré |
| Langue du voyant après clic sur **EN** | « 🛑 **Demo unavailable** — the Claude provider credits are exhausted » | mesuré |
| Questions posées (4 FR + 2 EN vierges) | refusées en **0,4–0,5 s**, médiane 0,5 s, max 0,5 s | mesuré |
| Marqueurs internes dans la réponse (`Traceback`, `Errno`, `.py", line`, `sk-ant`, `Bearer`…) | **0** sur les 6 réponses + le voyant | mesuré |
| Zone de saisie, bouton « Envoyer », 5 boutons d'exemple | **désactivés** tant que le pipeline n'est pas prêt | mesuré, DOM public |
| 3 visiteurs simultanés | 3 refus en 0,4–0,5 s, aucune réponse inventée | mesuré |
| Redémarrage complet de la Space | `PAUSED/BUILDING` → `APP_STARTING` à 15 s → `RUNNING` à 91 s, page publique à 200 dans la foulée (0,5 s) | mesuré, API HF |
| Démarrage à froid du conteneur | 73 s au total : 58 s avant `app.py`, backend à l'écoute + `/ready` répondu à 68 s, Gradio public à 73 s | mesuré, logs de build/run HF |
| Démarrage à froid après le redémarrage du 21:50 | 88 s : 68 s avant `app.py`, backend à l'écoute et `/ready` à 503 à 82 s, Gradio public à 88 s | mesuré, logs de run HF |
| Charges facturées | `cpu-basic` (2 vCPU / 16 Go), 1 réplica, `gcTimeout` 172 800 s — inchangées | mesuré, API HF |

Les journaux du conteneur redémarré (25/12 03:50:05 UTC) confirment ligne à ligne l'état réel :

```
[boot] Python 3.11.18 | backend http://127.0.0.1:8000 | PORT 7860
[boot-32c76720] Qdrant Cloud indisponible (desactive (QDRANT_PREFER_CLOUD=false)), repli embarque
[backend] model.safetensors: downloading bytes: ██████████| 86.7MB, 8.38MB/s
[boot-32c76720] fournisseur LLM definitivement hors service: credits du fournisseur epuises (http=400) — readiness abaissee, questions refusees avant appel
[boot] panne definitive du fournisseur apres 0.0s : billing (…) — l'interface l'affiche au visiteur
GET /ready HTTP/1.1" 503 Service Unavailable        ← répété, jamais 200 tant que le fournisseur refuse
* Running on local URL:  http://0.0.0.0:7860, with SSR ⚡
```

Le refus en 0,4 s n'est **pas** une réponse : c'est le verrou fournisseur qui parle avant tout
appel payant. Les contrôles « question générée avec source paginée » et « trois visiteurs
obtiennent une réponse citée » sont donc en échec assumé (6/14), et la démonstration ne pourra
afficher de réponse réelle que quand le compte Anthropic de la Space sera rétabli — voir
[Limites connues](#️-limites-connues-aucune-masquée).

Ce qui n'est **pas** atteignable par un appelant externe : `gr.State`. L'API publique de
`/respond` ne déclare que `(message, history)` ; la langue et la session se règlent en
déclenchant les endpoints des boutons, ce que `public_probe.py` fait réellement (il découvre
`/lambda_5` = FR et `/lambda_6` = EN en les appelant, sans deviner leur nom).

---

## ⚠️ Limites connues (aucune masquée)

* **2 questions anglaises sur 15 du jeu tenu en réserve ne sont pas récupérables** par
  les trois encodeurs testés : « How many employees did NovaTech have at the end of
  2024 ? » (rang 17) et « What supplier payment terms does NovaTech apply ? » (hors
  top-20). Le PDF est rédigé en français ; les questions anglaises très factuelles
  restent pénalisées. Un reranker multilingue serait la correction, pas un réglage de
  seuil.
* **Les scores qualité sont des estimations LLM**, pas des mesures objectives.
* **Pas de mémoire persistante** : la conversation vit dans l'historique transmis entre
  Gradio, FastAPI et LangGraph ; après mise en veille du Space, les sessions sont perdues.
* **Python 3.11 sur le Space, 3.14.6 en local** : l'écart de fidélité est documenté, les
  mêmes tests sont rejoués en production.
* **Free tier** : un seul réplica `cpu-basic` ; au-delà de `MAX_CONCURRENT_RUNS`
  questions simultanées, les visiteurs reçoivent un message d'attente poli.
* **`/ready` renvoie `boot_error` avec le message brut du fournisseur** (y compris son
  `request_id`). Cette route n'écoute que `127.0.0.1` dans le conteneur et n'est pas
  joignable depuis l'extérieur — seul `$PORT` (Gradio) est public — mais elle reste faite
  pour l'opérateur, pas pour le visiteur : l'interface ne relaye que la cause traduite.
* **Un seul point de défaillance externe assumé : le compte Anthropic.** La base
  vectorielle ne dépend plus d'aucun service, mais la génération reste un appel payant.
  Constaté le 2026-12-24 : les crédits du compte de développement sont épuisés (HTTP 400
  « Your credit balance is too low »). **Mesuré identiquement en production** : la Space,
  avec son propre secret `ANTHROPIC_API_KEY`, reçoit le même HTTP 400 dès `prepare()`
  (logs du conteneur, 03:16:21, 03:29:05, puis 03:51:27 après le redémarrage du 21:50 —
  `req_011CiMmHe38ezNNAi8RECo6U`), donc la démonstration affiche le bandeau
  « indisponible — crédits du fournisseur épuisés » plutôt que de générer. Aucun substitut
  n'a été branché automatiquement : changer de fournisseur ou recharger le compte est une
  décision du propriétaire, pas un correctif technique.
* **Le poids du modèle d'embedding n'est pas dans l'image.** A chaque démarrage, le
  conteneur retélécharge `BAAI/bge-small-en-v1.5` (86,7 Mo transférés, reconstruct 133 Mo,
  ~2 s à 8 Mo/s) **sans token HF**, donc sous les limites non authentifiées du Hub. Le champ
  `models:` du frontmatter ne pré-installe pas le cache lu par `sentence-transformers`.
  Mesuré dans les logs de run ; tant que le Hub est joignable, le démarrage réussit.
* **Bruit de logs serveur, sans effet visiteur** : `Exception ignored in
  BaseEventLoop.__del__ … ValueError: Invalid file descriptor: -1` apparaît au moment du
  lancement de Gradio (Python 3.11 du Space). Ces traceback restent dans les journaux HF,
  ne sont pas renvoyés au navigateur, et n'interrompent ni le backend ni l'interface.
* **Le fallback web** (DuckDuckGo Instant Answer) est limité et sert à démontrer un
  routage alternatif, pas à concurrencer un moteur de recherche.

---

## 🔮 Améliorations possibles

* Reranker multilingue (par ex. `bge-reranker-v2-m3`) pour les questions anglaises.
* Indexation incrémentale par document et import de PDF côté interface.
* Streaming des réponses et visualisation des passages cités.
* Évaluation RAGAS complète sur un corpus élargi.
* Tests unitaires permanents dans CI (le harnais d'évaluation est déjà versionné).

---

## 👨‍💻 Auteur

Projet développé par **nicolbl95** —
GitHub : <https://github.com/nicolbl95> ·
Démo : <https://huggingface.co/spaces/nicolbl95/enterprise-knowledge-copilot>

## 📄 Licence

Projet publié à des fins d'apprentissage, de démonstration et de portfolio.
