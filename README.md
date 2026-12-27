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
preload_from_hub:
  - "BAAI/bge-small-en-v1.5 1_Pooling/config.json,config.json,config_sentence_transformers.json,model.safetensors,modules.json,sentence_bert_config.json,special_tokens_map.json,tokenizer.json,tokenizer_config.json,vocab.txt 5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
tags:
  - rag
  - langgraph
  - fastapi
  - groq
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
![Groq gratuit](https://img.shields.io/badge/Groq-Free%20Tier-F55036?style=for-the-badge&logo=groq&logoColor=white)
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
2. grade      routeur openai/gpt-oss-20b : le contexte suffit-il ?  → generate | web_search
3. generate   openai/gpt-oss-120b, secours openai/gpt-oss-20b (contexte + historique + langue)
4. evaluate   LLM-as-judge openai/gpt-oss-20b (jamais bloquant)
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

Mesure sur 37 questions, **avec la fusion adoptée** (`evaluation/metrics/score_bands.json`,
relevé 2026-12-25) : les scores top-1 se recouvrent — médiane **0,684** pour les 21 questions
couvertes par le PDF, **0,533** pour les 10 questions hors sujet, **0,689** pour les 6 questions
sur NovaTech sans réponse dans le document. La fusion écarte davantage le hors-sujet (médiane
0,577 → 0,533) sans supprimer le chevauchement. Aucun seuil absolu ne peut donc juger la
pertinence sans provoquer de faux refus : le `SIMILARITY_FLOOR` reste un simple coupe-circuit
anti-bruit, et **la décision appartient au grader LLM**.

Campagne de 23 questions (`evaluation/metrics/grader_decisions.json`) : **12/12** questions
pertinentes conservent leur contexte, **11/11** questions hors sujet ou hors document sont
écartées. Ce relevé est celui du **routeur Claude de la phase 0** ; sa ré-émission sur le routeur
Groq est **mesurée impossible aujourd'hui**, non reportée par confort — la première question de la
grille réelle a reçu un HTTP 429 `tokens per day` (`openai/gpt-oss-20b`, « Limit 200000, Used
199 543, Requested 1 582, try again in 8m6s », trace publiée dans
`evaluation/metrics/groq_quota_cut.json`), soit ≈ 195 tokens/min de reprise et donc plusieurs
heures avant les 23 appels. L'artefact versionné porte `complete: false` et sa cause plutôt qu'une
grille silencieusement incomplète. Le filtre lui-même ne dépend pas du modèle : les passages
écartés par le grader sont **retirés du contexte et des sources**, donc une question hors sujet
renvoie une déclaration d'absence, jamais une citation inventée — et un routeur affamé rend la
main, il ne fait pas échouer la réponse (`agents/orchestrator.py`, `grade_documents_route`).

**Ce que la moitié mesurable gratuitement dit déjà** (`evaluation/metrics/grader_decisions_dryrun.json`,
23 questions, `real_provider_calls: 0`, 2026-12-26T01:17Z, arbre `ddacfca`). `--dry-run` rejoue
exactement le côté retrieval — contexte assemblé, scores, sources — sans appeler aucun modèle. Deux
faits en sortent, et ils ne sont pas la décision du routeur :

* le retrieval **ne rend jamais un contexte vide** : 23 lignes sur 23 avec **8 sources** retenues,
  5 265 à 6 658 caractères de prompt, y compris pour la recette de crêpes, le football ou le cours
  de bourse. La colonne `routed` du dry-run n'est donc que le reflet de « le contexte est-il
  exploitable » ; elle vaut 12/6/5 « generate » précisément parce qu'il n'est jamais vide. Autrement
  dit, **le grader est la seule porte** entre une question étrangère et une réponse inventée, et la
  grille réelle reste ce qui doit le prouver ;
* le **top-1 ne sépare rien**, mesuré sur ces 23 questions : « Quel est le numéro de TVA
  intracommunautaire ? » — sans réponse dans le PDF — atteint **0,7068**, plus haut que **9 des 12**
  questions réellement couvertes (dont RPO/RTO à **0,6257**), et « Qui a gagné la coupe du monde
  2022 ? » dépasse cette dernière avec **0,6557**. Le recouvrement n'est pas un artefact du jeu de
  37 questions de `score_bands.json`, il se reproduit question par question.

Aucun seuil de similarité ne peut donc être substitué au grader sans faux refus : la ré-émission de
la grille sur Groq est reportée à la fenêtre de quota, pas abandonnée.

---

## 🛡️ Résilience

Contraintes de conception, toutes vérifiées par injection de pannes réelle :

* **Un modèle d'embedding et un client HTTP par processus** (pool de connexions réutilisée).
* **Délais explicites partout** : `LLM_CONNECT_TIMEOUT=10s`, `LLM_READ_TIMEOUT=90s`,
  tentatives bornées `LLM_MAX_ATTEMPTS=2` par modèle (vérifié : 2 appels HTTP sur 503,
  **1 seul** sur 401 — une clé refusée n'est pas retentée).
* **`/health` ≠ `/ready`** : `/health` constate le processus, `/ready` exige des points
  vectoriels, une validation du fournisseur (liste des modèles, **zéro token généré**) et
  l'état de la télémétrie.
* **Aucune question acceptée avant que le pipeline ne soit prêt** : l'interface verrouille
  la zone de saisie tant que `/ready` n'est pas vert (sonde toutes les 4 s), et le backend
  renvoie `503` avec un message dans la langue choisie.
* **Une panne secondaire ne bloque jamais une réponse valide** : évaluateur en panne →
  réponse conservée, score annoncé indisponible ; routeur en panne → génération directe
  depuis les documents ; Langfuse injoignable → mode `degrade`, pipeline continue. Vérifié
  depuis l'espace public le 2026-12-26 pendant que `openai/gpt-oss-20b` — le modèle du
  routeur, du juge **et** du secours de génération — était à **0 requête** sur 100 pour la
  journée : un visiteur anonyme a quand même reçu sa réponse, en 2,5 s et avec sa page citée
  (`evaluation/metrics/degraded_light_model.json`).
* **Une panne définitive du fournisseur ferme la démonstration, sans la déguiser** :
  401/402/403/404 et le message « credit balance is too low » (réponse HTTP 400 chez
  Anthropic, jamais 402) sont classés `permanent` par `classify_llm_error`. Un 429 « tokens
  per day » qui annonce une reprise en quelques minutes (mesuré chez Groq : « try again in
  4m24s ») reste **temporaire** : seul un délai ≥ 1 h verrouille le modèle pour la journée.
  Le backend abaisse alors sa
  readiness, refuse les questions suivantes **avant** tout appel payant, et l'interface
  affiche un bandeau rouge nommant la cause (`credits du fournisseur épuisés`) au lieu d'un
  « initialisation en cours » mensonger qui ferait cliquer les visiteurs dans le vide.
* **Concurrence bornée** : `MAX_CONCURRENT_RUNS` (sémaphore) + limiteur glissant par
  adresse (`RATE_LIMIT_REQUESTS/RATE_LIMIT_WINDOW_S`) → refus `503`/`429` lisibles, pas
  de file infinie ni d'explosion de la facture API.
* **Backend surveillé** : `app.py` relance le processus uvicorn s'il meurt (3 relances)
  et remonte ses logs dans ceux du Space.
* **Aucune divulgation** : pas de traceback, pas de clé, pas d'en-tête dans les réponses
  HTTP. Dans les journaux, `core/telemetry.py` masque tout champ KEY/TOKEN/SECRET/PASSWORD **et**
  toute empreinte rencontrée dans le texte libre (`redact()` + filtre sur le handler) : identifiants
  `org_…` que le fournisseur écrit lui-même dans ses messages 429, clés `gsk_…`/`sk-ant-…`,
  jetons `Bearer` et JWT. Motif de contrôle : le message réellement reçu de Groq, journalisé
  (`harness.py`, 37/37).

### Résultats d'injection de pannes

27 scénarios in-processus et 10 scénarios sur de vrais processus uvicorn
(`evaluation/metrics/test_faults.json`, 37/37) : index absent, index tronqué, index de mauvaise
dimension, Qdrant Cloud forcé et injoignable, backend mémoire en panne puis recharge de secours
sur **les deux chemins de classement** (cosine seule et fusion), question hors sujet, évaluateur
en panne, routeur en panne, 503 transitoire, coupure réseau persistante, 401 réel, Langfuse mort,
clé API invalide, clé absente (cause distincte de la révocation), limites de fréquence, quota
du jour avec heure de reprise annoncée, backend tué.

Les contrôles de panne fournisseur sont obtenus sur **deux pannes réelles et non simulées**
(`evaluation/provider_gate.py`, sortie `test_provider_gate.json`) :

* `groq_cle_invalide` — la vraie API Groq répond HTTP 401 à une clé falsifiée : `/ready` refuse
  (503) en nommant `provider_kind="auth"`, `llm_ok` tombe à `false` pendant que la base
  vectorielle reste chargée (69 points, mode `hybride_cosine_lexicale`), les questions FR et EN
  reçoivent un message d'indisponibilité localisé sans la moindre fuite du message fournisseur,
  et le deuxième visiteur est coupé **avant** que le graphe ne s'exécute (0 appel, 0 exécution
  mesurée).
* `anthropic_credit_epuise` — HTTP 400 « Your credit balance is too low » sur le compte Anthropic
  local (mesuré en phase 0, re-mesuré ici). Ce cas enseigne une asymétrie qu'il faut dire :
  `GET /v1/models` répond **200** même crédits à zéro, donc une readiness qui ne paie pas de
  tokens ne peut pas voir cette panne-là au démarrage — la fermer aurait coûté une génération de
  test, ce que le brief interdit. Ce qui est vérifié est plus fort qu'un 503 immédiat : la
  **première** question découvre la panne, `/ready` bascule alors en 503 avec
  `provider_kind="billing"`, et **plus aucune question suivante ne retente l'appel** (tentatives
  comptées dans les logs du processus). Le cas est conservé parce qu'il prouve la propriété qui
  compte pour le brief : **aucune dépense ne peut être déclenchée sans autorisation**.

Ce comptage a découvert un **défaut d'exploitation, corrigé depuis** : `core.telemetry.log()`
renvoyait un logger sans handler lorsque `configure_logging()` n'avait pas été appelé — le cas du
backend uvicorn, qui n'appelle que `agents.ingestion`. Seuls WARNING et plus remontaient donc par
le handler de dernier recours : les traces `step_start`, l'heure de démarrage du pipeline et les
lignes `chat session=` disparaissaient des journaux du conteneur. La configuration est désormais
paresseuse (premier usage = logger configuré), ce qui rend ces traces lisibles dans les logs du
Space et rend le contrôle « plus aucune tentative après une panne définitive » réellement
vérifiable — sans lui, `provider_gate.py` comptait 0 tentative par construction.

---

## ⚙️ Configuration

Les variables d'environnement ont toutes un défaut fonctionnel : **aucune n'est
obligatoire pour démarrer**, sauf la clé du fournisseur retenu (`GROQ_API_KEY` par défaut).

| Variable | Défaut | Rôle |
| --- | --- | --- |
| `LLM_PROVIDER` | `groq` | fournisseur utilisé par toute la chaîne (génération, routage, évaluation) |
| `GROQ_API_KEY` | — | **seul secret requis** en configuration par défaut |
| `GROQ_GENERATION_MODEL` | `openai/gpt-oss-120b` | modèle de génération primaire |
| `GROQ_FALLBACK_MODEL` | `openai/gpt-oss-20b` | secours gratuit (routeur et évaluateur l'utilisent aussi par défaut) |
| `GROQ_ROUTER_MODEL` / `GROQ_JUDGE_MODEL` | secours gratuit | modèle visé par le routeur / le juge, avant bascule |
| `ENABLE_PAID_FALLBACK` | `false` | à `true` seulement, Anthropic peut intervenir en secours — jamais en fonctionnement normal |
| `ANTHROPIC_API_KEY` / `ANTHROPIC_MODEL` | — / `claude-sonnet-4-6` | **facultatif**, ignoré tant que `ENABLE_PAID_FALLBACK` est faux |
| `LLM_READ_TIMEOUT` / `LLM_CONNECT_TIMEOUT` | `90` / `10` | délais HTTP vers le fournisseur |
| `LLM_MAX_ATTEMPTS` | `2` | tentatives HTTP bornées par modèle |
| `LLM_DAILY_REQUEST_LIMIT` / `LLM_DAILY_TOKEN_LIMIT` | `92` / `180000` | budget applicatif, sous le quota gratuit mesuré du fournisseur |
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
├── agents/evaluator.py         # hérité de la phase 0 (evaluateur Anthropic) : plus importé par aucune route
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
* **Modèle d'embedding préchargé à l'image depuis le 2026-12-26** : la référence officielle distingue
  `models:` — une **métadonnée** d'inventaire (« *HF model IDs used in the Space* », parsée
  automatiquement depuis le code si absente), sans effet sur l'image — du champ `preload_from_hub:`,
  qui écrit les fichiers « *during the build time of your Space* » dans le cache par défaut
  `~/.cache/huggingface/hub`, c'est-à-dire l'endroit que lit `SentenceTransformer` (vérifié : le
  dépôt ne redéfinit pas `HF_HOME`). C'est ce second champ qui est **activé ici**, à la liste près des
  **10 fichiers réellement lus** (134 411 157 octets, 128,18 MiB) épinglés sur la revision
  `5c38ec7c…`. Les journaux du conteneur servi ne montrent plus **aucune** descente de
  `model.safetensors` au démarrage, ni après reconstruction d'image ni après redémarrage réel —
  mesuré, §Limites connues.
* **Secrets Hugging Face** : `GROQ_API_KEY` (obligatoire), `LANGFUSE_*` (optionnels) dans les
  **Secrets** du Space (Section Settings → Secrets), jamais dans un fichier versionné ni dans le
  navigateur. `ANTHROPIC_API_KEY` n'est lu que si `ENABLE_PAID_FALLBACK=true`.
  Aucune clé n'est envoyée au navigateur, l'appel fournisseur part du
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

### Qualité documentaire (jeu **HELDOUT** : 15 questions tenues en réserve)

Mesures ci-dessous prises **avec la fusion cosine + BM25 active** (`RETRIEVAL_HYBRID_ALPHA = 0,1`,
`retrieval_quality.json` → `index.retrieval.mode = hybride_cosine_lexicale`) ; la colonne « avant »
rappelle le comportement cosine seule mesuré en phase 1. Ces indicateurs de **retrieval** ne
dépendent pas du fournisseur de génération : ils sont établis sur le même PDF, le même encodeur et
le même oracle, avant comme après la migration Anthropic → Groq. Les chiffres liés au fournisseur
(Anthropic historique vs Groq actuel) sont séparés plus bas, §Génération réellement obtenue — Groq.

> **Indépendance du jeu, écrite honnêtement** : ces 15 questions n'ont jamais servi à régler le
> retrieval (seuils, chunking, encodeur) — le TUNED de 6 questions joue ce rôle. **En revanche, le
> coefficient de fusion `α = 0,1` a été choisi en comparant le rappel de ce même jeu HELDOUT**
> (`hybrid_ab.json` → `decision.best_config = "0,1"`, rappel HELDOUT 0,867 → 0,933). Pour ce seul
> réglage, HELDOUT n'est donc **plus un ensemble totalement indépendant** : le 0,933 est un optimum
> vis-à-vis de ce jeu, pas une estimation sans biais de sélection. Le rappel « frais » (`FRESH`,
> 7 questions définies dans `evaluation/groq_benchmark.py:32` et jamais utilisées pour un réglage)
> reste, lui, indépendant.

| Indicateur | Valeur | Avant (cosine seule) | Nature |
|---|---|---|---|
| recall@8 | **0,933** (14/15) | 0,867 (13/15) | mesuré (`retrieval_quality.json`) |
| recall@1 | **0,667** | 0,400 | mesuré |
| MRR | **0,722** | 0,549 | mesuré |
| rappel français (9 questions) | **1,000**, MRR 0,837 | 1,000, MRR 0,559 | mesuré |
| rappel anglais (6 questions) | 0,833, MRR 0,549 | 0,667, MRR 0,533 | mesuré |
| Page citée = page de l'oracle | 0,933 (1,000 en FR) | 0,867 | mesuré |
| Questions non récupérables | « EN payment » — le fait n'apparaît qu'au **63ᵉ** des 69 passages | + « EN headcount » (rang 17) | mesuré |
| Contrôle de surapprentissage | Δ recall TUNED→HELDOUT = −0,067, Δ MRR = **+0,194** | −0,133 / +0,098 | mesuré |
| Latence de la recherche vectorielle | médiane **31,9 ms**, max 40,1 ms (top-8, encodage de la requete inclus) | 31,0 / 33,2 ms | mesuré |
| Coût propre au classement fusionné | médiane **2,72 ms**, max 11,99 ms (recherches sur requêtes pré-encodées, 69 passages classés, backend embarqué local) | 0 (classement Qdrant) | mesuré (`hybrid_ab.json`, réémis 2026-12-25 sur l'arbre versionné) |
| Memoire du cache lexical | **+0,415 MiB** d'objets Python, 0 MiB au releve processus, identique pour α = 0 / 0,1 / 1 | — | mesuré (object walk 0,415 / tracemalloc 0,414 + releve RAM) |
| Passages uniques / redondants | 5,9 pages uniques, 0,3 paire redondante pour top-8 | 6,3 / 0,2 | mesuré |
| Contexte rendu au générateur | 5 073 caractères ≈ **1 409 tokens** par question | 4 987 / 1 385 | mesuré en caractères, tokens **estimés** (÷ ≈3,6) |

Le jeu TUNED (6 questions de réglage) sert uniquement de témoin : il affiche rappel 1,000 /
MRR 0,528. Le MRR du jeu HELDOUT étant **supérieur**, les réglages ne sont pas un ajustement
aux questions d'exemple.

Le passage de 0,867 à 0,933 ne vient pas d'un modèle plus gros mais du score lexical calcule sur
le texte **déjà** stocké dans l'index : `evaluation/hybrid_ab.py` classe les 69 passages par
`(1−α)·cosine + α·BM25 normalisé` à travers `core.vector_store.search()` elle-même (donc
l'ordre mesuré est l'ordre de production), balaye α de 0 à 1 plus un RRF(k=60), et n'adopte une
valeur que si **aucune** question déjà trouvée n'est perdue. À 0,1 : une question gagnée
(« EN headcount », rang 17 → 8), zéro perdue, et **zéro bascule de route** sur les 32 questions
de la grille — les questions hors sujet et hors document reçoivent le même verdict de routage
qu'avant. Le refus lui-même reste la décision du routeur LLM : le filtre `SIMILARITY_FLOOR` laisse
passer les 8 passages même sur « recette des crêpes » (mesuré : 8 passages retenus sur 8), donc
`hybrid_ab.py` marque ce contrôle **non testé** hors ligne plutôt que « refus préservé ».

### Disponibilité et robustesse (processus réels, lancés depuis ce dépôt)

| Suite | Résultat | Ce qui est réellement exercé |
|---|---|---|
| `boot.py` — `app.py` réel | **9/9** | interface publique à 23,0 s, pipeline prêt à 16,3 s, backend tué puis relancé en 16,2 s, `/ready` jamais 200 avant la fin du chargement, aucune clé ni traceback dans la page (199 034 caractères analysés) |
| `ui_gate.py` — interface contre un vrai backend | **19/19** | panne **rejouée** (HTTP 402 renvoyé par `llm_stub.py` à un vrai uvicorn, 0 appel payant) : bannière FR **et** EN, verrou d'envoi maintenu après un clic de langue, câblage Gradio vérifié (`status_md` bien dans les sorties du bouton), réponse affichée sans texte documentaire inventé, et **deux causes distinctes** pour clé absente et clé révoquée dans les deux langues, chacune avec le geste opérateur qui la nomme |
| `harness.py all` — injections de pannes | **44/44** | Langfuse injoignable, Qdrant Cloud mort, gRPC injoignable, index absent/tronqué, panne du backend mémoire puis recharge sur les deux chemins (cosine et fusion), 401, 429, 529, quota du jour avec heure annoncée, panne enveloppée par LangGraph, backend tué en cours de service, **masquage des identifiants de compte** dans toute ligne journalisée (motif repris du message 429 réel de Groq, `org_…`/`gsk_…` neutralisés), **le 429 TPD recopié tel que reçue en production** : fenêtre nommée `TPD`, portée `modèle`, évaluation rendue sur le modèle alternatif, plafond de **compte** qui arrête la chaîne au premier appel, et **4 contrôles d'alignement des citations** : filtrage aux pages affirmées, provenance conservée quand la réponse ne cite rien, aucune étiquette retirée quand une page citée est hors contexte, et bout en bout 2 pages affirmées sur 8 récupérées → 2 citations affichées |
| `autonomy.py` — autonomie du Space | **10/10** | reconstruction sans index 24,4 s, rechargement de l'index versionné 18,2 s, index corrompu écarté puis reconstruit, deux processus sur le même fichier sans verrou, et **3 questions réellement générées par Groq sur le backend en cours de démarrage** (HTTP 200, `NovaTech.pdf — p. 12` cité, réponse exacte : 36 mois → 28 %) |
| `backend_grid.py` — grille HTTP | **15/15** | concurrence, limiteur par adresse, isolation de session, 413/422, `/ingest` verrouillé, non-divulgation — **fournisseur bouchonné** |
| `provider_gate.py` — verrou fournisseur | **20/20** | deux pannes **réelles** : clé Groq falsifiée → HTTP 401 de l'API, `/ready` 503 `provider_kind=auth` dès le boot, 2 questions coupées **avant** le graphe (0 appel) ; crédits Anthropic épuisés → HTTP 400, readiness ouverte au boot (`/v1/models` répond 200 crédits à zéro), la 1ʳᵉ question déclenche **1** tentative réelle, `/ready` bascule en 503 `provider_kind=billing`, les questions suivantes **0** nouvelle tentative |
| `real_grid.py` — grille à appels réels | **5/6** (`real_grid.json`) | backend + Claude réels : la seule ligne échouée est `/ready` = 200, impossible sans crédit fournisseur (attendu 301 s) ; le sentier bloqué est mesuré (503 à cause nommée `billing`, question coupée avant l'appel payant, base vectorielle intacte à 69 points) |

### Génération réellement obtenue — Groq (fournisseur de production actuel)

Trace versionnée `evaluation/metrics/groq_smoke.json`, mesurée le 2026-12-25 à 15:44 UTC, **avant**
l'adoption de la fusion lexicale : trois questions posées au pipeline complet, backend réel,
`openai/gpt-oss-120b` en génération et `openai/gpt-oss-20b` en routage/évaluation.

| Question | Latence bout en bout | Sources citées | Auto-évaluation du juge | Tokens facturés |
|---|---|---|---|---|
| Effectif fin 2024 | 1,39 s | p. 6, p. 18, p. 2, p. 11, p. 7 | 0,2 · 0,9 · 0,5 | 3 988 / 218 (+121 raisonnement) |
| Prime de cooptation | 1,35 s | p. 18, p. 24, p. 20, p. 6, p. 27, p. 12 | 0,95 · 0,95 · 0,95 | 3 722 / 203 (+104 raisonnement) |
| EN headcount | 1,71 s | aucune (route web, refus poli) | 0,95 · 0,9 · 0,9 | 2 171 / 286 (+188 raisonnement) |

Les réponses sont justes et en 1,4 s environ — deux fois moins cher et sept fois plus vite que
l'époque Claude mesurée ci-dessous. Deux enseignements à dire tels quels : le juge a noté
**fidélité 0,2** une réponse factuellement correcte (« 847 collaborateurs », p. 6), donc
l'auto-évaluation reste faillible et ne vaut pas preuve ; et la troisième question, hors PDF,
reçoit un refus honnête plutôt qu'une réponse inventée. La même question, après adoption de la
fusion α = 0,1, est récupérée par le retrieval (rang 17 → 8, `hybrid_ab.json`) — la grille
complète de comparaison des deux modèles reste à rejouer après la remise à zéro glissante du quota
(`evaluation/groq_benchmark.py`, ~78 appels réels attendus).

S'y ajoutent, hors suite dédiée : **trois questions réellement générées par Groq contre le backend
en cours de démarrage** (`autonomy.py`, HTTP 200, `NovaTech.pdf — p. 12` cité, réponse exacte
« 36 mois → 28 % »).

### Génération réellement obtenue de Claude (phase 0, héritée — plus le chemin de production)

Mesurée le 2026-12-24 à 17:52, avant l'épuisement des crédits ; conservée comme trace, aucune de
ces lignes ne décrit le comportement Groq.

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
| Cache du modèle d'embedding | 11,2 GiB sur disque (cache local de développement) ; dans le conteneur, les 128,18 MiB déclarés sont **préchargés dans l'image** depuis le 2026-12-26 et ne sont plus redescendus au démarrage | mesuré |
| Entrées par question | **1 587 + 1 666 + 735 = 3 988 tokens** pour la question « effectif » (routeur + générateur + juge), 3 722 et 2 171 pour les deux autres — comptage `usage` réellement renvoyé par Groq | **mesuré** (`groq_smoke.json`) ; le contexte vectorisé représente la majeure partie de l'entrée du routeur |
| Sorties par question | 203 à 286 tokens, dont **104 à 188 tokens de raisonnement** comptés par le fournisseur comme sortie | **mesuré** |
| Coût par question | **0 €** — le compte gratuit est facturé à l'usage, et l'usage est plafonné côté application (`LLM_DAILY_REQUEST_LIMIT=92`, `LLM_DAILY_TOKEN_LIMIT=180 000`) sous le plafond gratuit mesuré (100 requêtes, 200 000 tokens par modèle et par jour glissant) | mesuré (aucune carte bancaire sur le compte ; aucun appel payant activé, `ENABLE_PAID_FALLBACK=false`) |
| Questions simultanément servies | 2 servies, 3 refusées proprement (5 visiteurs) ; plafond par défaut `MAX_CONCURRENT_RUNS=3` | mesuré en simulé |
| **Coût mensuel** | **0 €** | Groq free tier sans carte bancaire (`ENABLE_PAID_FALLBACK=false`), Space `cpu-basic` gratuite, dépôt public donc minutes GitHub Actions gratuites, base vectorielle embarquée (aucun Qdrant Cloud facturé), aucun service secondaire branché sur le chemin de génération |
| **Coût annuel** | **0 €** | même chaîne, sans renouvellement manuel de crédits ni abonnement à maintenir ; la seule dépendance payable (le compte LLM) est volontairement laissée sous son plafond gratuit, donc aucune facture n'est possible sans intervention du propriétaire |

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
| Délai mesuré par le harnais entre son premier GET et le 200 public | 0,4–0,5 s | mesuré, production — **conteneur déjà chaud** : la Space n'était pas endormie, ce chiffre n'est donc **pas** un délai de réveil depuis la veille |
| Voyant d'état visible | « 🛑 Démonstration indisponible — les crédits du fournisseur Claude sont épuisés » | mesuré, phase 1 (le voyant ne nomme plus le fournisseur : « les crédits payants du fournisseur sont épuisés ») |
| Langue du voyant après clic sur **EN** | « 🛑 **Demo unavailable** — the Claude provider credits are exhausted » | mesuré, phase 1 (« the paid provider credits are exhausted » depuis) |
| Questions posées (4 FR + 2 EN vierges) | refusées en **0,4–0,5 s**, médiane 0,5 s, max 0,5 s | mesuré |
| Marqueurs internes dans la réponse (`Traceback`, `Errno`, `.py", line`, `sk-ant`, `Bearer`…) | **0** sur les 6 réponses + le voyant | mesuré |
| Zone de saisie, bouton « Envoyer », 5 boutons d'exemple | **désactivés** tant que le pipeline n'est pas prêt | mesuré, DOM public |
| 3 visiteurs simultanés | 3 refus en 0,4–0,5 s, aucune réponse inventée | mesuré |
| Redémarrage complet de la Space | `PAUSED/BUILDING` → `APP_STARTING` à 15 s → `RUNNING` à 91 s, page publique à 200 dans la foulée (0,5 s) | mesuré, API HF |
| Démarrage à froid du conteneur | 73 s au total : 58 s avant `app.py`, backend à l'écoute + `/ready` répondu à 68 s, Gradio public à 73 s | mesuré, logs de build/run HF |
| Démarrage à froid après le redémarrage du 21:50 | 88 s : 68 s avant `app.py`, backend à l'écoute et `/ready` à 503 à 82 s, Gradio public à 88 s | mesuré, logs de run HF |
| Charges facturées | `cpu-basic` (2 vCPU / 16 Go), 1 réplica, `gcTimeout` 172 800 s — inchangées | mesuré, API HF |

**Trois événements distincts, que ces chiffres ne doivent pas mélanger** :

* **redémarrage** — conteneur relancé sur l'image déjà construite (`POST /api/spaces/…/restart`) :
  `PAUSED/BUILDING` → `APP_STARTING` à 15 s → `RUNNING` à 91 s, page publique à 200 dans la foulée.
  Mesuré, aucune authentification du visiteur requise ensuite.
* **redéploiement** — nouvelle révision poussée sur `main` de la Space, donc reconstruction puis
  redémarrage : build→servi **51 s**, **81 s**, **82 s** sur les trois poussées du 2026-12-26
  (`1c0f724` est la révision servie à la clôture).
* **véritable reprise après veille** — conteneur **arrêté par la plateforme** faute de trafic depuis
  48 h, que le premier visiteur relance. **Jamais mesurée dans ce projet** : aucune campagne n'a
  attendu 48 h sans trafic, et les 0,3–0,5 s relevés ci-dessus correspondent à des conteneurs chauds.
  Ce qui est établi, c'est le mécanisme du côté visiteur — une requête HTTP anonyme sur l'URL
  publique déclenche la reprise, et rien dans le code ne demande une session — et le coût de
  démarrage une fois la reprise engagée : 16,3 s pour le pipeline (`boot.py`), 23,0 s pour
  l'interface. Le délai *d'enclenchement* décidé par Hugging Face, lui, reste **non mesuré**.

Les journaux du conteneur redémarré (25/12 03:50:05 UTC, **avant** le préchargement des poids ajouté
le 26/12) confirment ligne à ligne l'état réel :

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
obtiennent une réponse citée » sont donc en échec assumé (6/14), la démonstration ne pouvant
afficher de réponse réelle tant que le compte payant est à sec. Ce qui a changé depuis : la
phase 2 a basculé la génération, le routage et l'évaluation sur les modèles gratuits de Groq,
et la campagne publique anonyme est rejouée sur cette base (voir « Phase 2 — fournisseur
gratuit » en fin de document).

Ce qui n'est **pas** atteignable par un appelant externe : `gr.State`. L'API publique de
`/respond` ne déclare que `(message, history)` ; la langue et la session se règlent en
déclenchant les endpoints des boutons, ce que `public_probe.py` fait réellement (il découvre
`/lambda_5` = FR et `/lambda_6` = EN en les appelant, sans deviner leur nom).

---

## ⚡ Phase 2 — fournisseur gratuit Groq

La phase 1 a buté sur un seul point : le compte payant du générateur était à sec (HTTP 400
`Your credit balance is too low`, mesuré **dans** le conteneur). La phase 2 déplace toute la
chaîne sur l'offre **gratuite** de Groq, sans toucher à l'architecture validée (Qdrant embarqué,
index pré-calculé + rebuild automatique, LangGraph, FastAPI + Gradio, readiness réelle,
instrumentation, anti-abus, UI bilingue).

### Ce qui sert réellement aujourd'hui

| Fonction du pipeline | Modèle visé | Secours automatique |
| --- | --- | --- |
| Génération de la réponse | `openai/gpt-oss-120b` | `openai/gpt-oss-20b` |
| Routage (le contexte suffit-il ?) | `openai/gpt-oss-20b` | `openai/gpt-oss-120b` |
| Auto-évaluation | `openai/gpt-oss-20b` | `openai/gpt-oss-120b` |

Anthropic reste **importable mais désactivé** : `ENABLE_PAID_FALLBACK=false` par défaut, aucun
modèle Anthropic dans les chaînes de secours, aucune dépendance de readiness. `agents/evaluator.py`
est un script de phase 0 qu'aucune route n'appelle.

### Autonomie à long terme — ce qui est mesuré, ce qui ne peut que être raisonné

| Ce qui doit survivre sans intervention | État | Sur quoi ça repose |
| --- | --- | --- |
| Démarrage après **redémarrage** du conteneur, sans geste manuel | **mesuré** | redémarrage **réel** déclenché par l'API du Hub puis recontrôlé par un visiteur anonyme : `stage=RUNNING` à 129,8 s, voyant « opérationnel » à 132,5 s, puis **15/15 contrôles** et six réponses réellement générées (`metrics/restart_measured.json`, `metrics/public_validation_redemarre_9070ac5.json`) ; la page publique répondait HTTP 200 dès 0,5 s, ce qui ne prouvait rien. `app.py` réel : interface publique à 23,0 s, pipeline prêt à 16,3 s (`boot.py`). La **reprise depuis une veille de 48 h** n'est, elle, **pas mesurée** — voir le paragraphe « Trois événements distincts » |
| Index vectoriel autonome, aucun Qdrant Cloud requis | **mesuré** | index versionné de 315 KiB rechargé en 18,2 s, reconstruit depuis le PDF en 24,4 s, index corrompu écarté puis rebâti ; Qdrant Cloud **forcé puis tué** → démonstration fonctionnelle (`test_faults.json`, `test_autonomy.json`) |
| Réveil **sans téléchargement des 128 MiB** de poids d'embedding | **mesuré** | `preload_from_hub` déclare les 10 fichiers réellement lus à la revision épinglée `5c38ec7c…` ; sur les **six démarrages consécutifs** relevés et versionnés — reconstruction d'image (`7bfc5db`, 20:07:47), **redémarrage réel** via `POST /api/spaces/…/restart` (20:26:28), puis les reconstructions `63f5f1f` (20:41:35), `b58d9b5` (00:07:21), `544d0ac` (00:28:47) et `40a54e4` (00:34:01) — les journaux du conteneur servi ne contiennent **aucune** ligne `model.safetensors` et montrent `Loading weights: 100%` lu sur disque : seule la fiche `README.md` du dépôt de modèle passe encore (94,8 ko). `prepare.vector_store` à 15 266,8 / 13 170,8 / 11 566,2 / 11 413,3 / 8 013,1 / 7 183,3 ms — les six valeurs sont adossées à `metrics/embed_preload.json` (`historique_des_demarrages`), où la durée « 11 514,8 ms » un temps citée a été **écartée** faute de trace dans les journaux — `points=69`, voyant anonyme « opérationnel » à 34,4 s. `HF_HUB_OFFLINE=1` reste **volontairement désactivé** : cache vide + offline = `OSError` mesuré, donc un préchargement raté redevient un téléchargement, jamais un démarrage impossible (`metrics/embed_preload.json`) |
| Anthropic entièrement facultatif | **mesuré** | aucun **import** de l'SDK dans le chemin d'exécution — `core/llm.py` parle en HTTP brut et `requirements.txt` ne conserve `anthropic` que pour les scripts de diagnostic hérités ; fournisseur actif et rôles relus sans modèle claude (`deps_report.json`), **0 occurrence** de `anthropic` dans les journaux du conteneur sur la requête publique `4dd2b29404` |
| Modèles Groq configurables sans redéploiement de code | **mesuré** | rôles et modèles exposés par `/ready` (`generate`/`router`/`evaluate`) ; le rôle de génération se règle par la **variable `GROQ_GENERATION_MODEL`** du Space, changement réellement appliqué et annulé le 2026-12-26 sans toucher au code ni redéployer (`provider_secours.py`) — attention : HF redémarre **en différé** après un changement de variable, `runtime.stage` repasse RUNNING en ~2 s alors que le conteneur servi porte encore l'ancienne configuration, seul le voyant public fait foi |
| Aucun service secondaire ne bloque la génération | **mesuré** | Langfuse injoignable → `/ready` 200 et `/chat` 200 (`telemetry required=False`) ; Qdrant Cloud mort → repli embarqué ; backend mémoire en panne → recharge depuis le fichier versionné, bornée |
| Fonctionner **sans le poste du propriétaire, sans Qoder, sans automatisation locale** | **mesuré** | l'automatisation des campagnes différées n'a **jamais été exécutée** (`lastRunAt: null`, `pauseReason: "manual"` depuis la clôture) et n'a donc servi à rien de nécessaire ; pendant ce temps la démonstration répondait seule à un visiteur anonyme — révision `b55d3d3`, question servie en **2,47 s**, 1 898 caractères, `p. 23` et `p. 27` citées, juge inclus, 0 trace interne. Le chemin de génération ne consulte ni le poste, ni Qoder, ni GitHub Actions |
| Aucun abonnement payant, aucun renouvellement manuel de crédits | **mesuré** | aucune carte bancaire sur le compte Groq, `ENABLE_PAID_FALLBACK=false`, et un refus de débit lu comme **provisoire** avec sa fenêtre et sa portée (`groq_429_secours_production.json`) : la reprise est automatique, personne ne doit « recharger » quoi que ce soit |
| Fonctionnement après **plusieurs mois** sans visite | **raisonné, non mesurable** | rien ne s'use côté service : l'index est versionné, le conteneur se recrée à partir de l'image, la clé est un secret persistant. Les conditions côté fournisseur sont détaillées juste après. |

#### Risques résiduels documentés chez les trois fournisseurs

Ce qui suit est **lu dans la documentation des éditeurs** (vérifié sur les pages officielles le
2026-12-26), pas déduit de nos tests. Rien ici ne garantit douze mois de disponibilité : **aucun
des trois services ne le fait**, et je ne présente pas cette disponibilité comme acquise.

* **Hugging Face — veille** *(documenté)* : sur `cpu-basic`, aucun sommeil personnalisé, la Space
  « *will automatically be paused after 48h of inactivity* » et un visiteur la relance — exactement
  le comportement accepté. Côté notre Space, `runtime.gcTimeout = 172800` (48 h) est **lu dans la
  réponse de l'API du Hub** ; ce champ n'existe **pas** dans la référence du frontmatter, qui ne
  propose que `startup_duration_timeout` — il n'y a donc pas de levier documenté pour le changer.
* **Hugging Face — disque** *(documenté)* : « *This disk space is ephemeral … lost if your Space
  restarts or is stopped* ». C'est la raison pour laquelle l'index est versionné dans le dépôt et
  rebâti si absent — mesure déjà en place et mesurée (`test_faults.json`, `test_autonomy.json`).
* **Hugging Face — dormance prolongée** *(non documenté)* : aucune durée de mise en pause longue,
  aucune règle de suppression d'une Space gratuite pour inactivité n'est publiée ; le seul fait
  certain est que la Space **démarre sur demande d'un visiteur anonymement**. Conséquence
  opérationnelle : la démo doit être **réveillée par quelqu'un**, avec un délai de prise en charge
  variable, pas servie instantanément.
* **Hugging Face — politique d'accès au gratuit** *(documenté, risque pour l'avenir du projet)* :
  créer une Space Gradio `cpu-basic` demande désormais un abonnement PRO ; le gratuit passe par
  **ZeroGPU** (2 Spaces, e-mail vérifié et compte de plus de 30 jours). Rien ne dit si une Space
  `cpu-basic` déjà créée est épargnée (*grandfathering* non documenté). **Aucune action engagée** :
  migrer serait un changement d'infrastructure, et la Space actuelle fonctionne et est mesurée.
* **Groq — clés et inactivité** *(non documenté)* : ni expiration ni révocation programmée de clé,
  ni suspension de compte gratuit pour inactivité ne figurent dans la documentation ; seuls les
  droits de résiliation unilatérale des Conditions sont énoncés. Les plafonds `gpt-oss-120b` /
  `-20b` sont confirmés à 10 RPM / **100 RPD** / 8 K TPM / **200 K TPD**, et la **fenêtre**
  (glissante vs calendaire) n'est pas documentée — d'où le budget applicatif raboté
  (`DAILY_REQUEST_LIMIT=92`, `DAILY_TOKEN_LIMIT=180000`) plutôt qu'une course à la frontière.
* **Groq — retrait de modèle** *(documenté, et déjà observé)* : dépréciation annoncée (e-mail +
  date), puis erreurs sur l'ancien identifiant, « *applies to free and developer-tier usage* ».
  `llama-3.1-8b-instant` et `llama-3.3-70b-versatile` ont été retirés le **2026-08-16** en faveur
  de `gpt-oss` : le renouvellement du catalogue est donc un fait, pas une hypothèse. `gpt-oss-120b`
  et `-20b` ne sont pas dépréciés ce jour. Mitigation déjà en place sans maintenance : les rôles
  `generate`/`router`/`evaluate` et leurs modèles sont des **Secrets Hugging Face** `LLM_*`
  modifiables depuis la console, et chaque rôle a un second modèle — un retrait se répare en
  changeant une variable, pas en redéployant du code.
* **GitHub Actions — 60 jours** *(documenté)* : sur dépôt public, « *scheduled workflows are
  automatically disabled when no repository activity has occurred in 60 days* » ; le watchdog
  hebdomadaire s'éteindrait de lui-même et se réactive en un clic. Ce qui réinitialise le compteur
  n'est pas précisé. **Le fonctionnement de la démo ne dépend pas du watchdog** : il ne fait que
  surveiller.
* **Modèle d'embedding** *(documenté chez l'éditeur, déployé et mesuré ici)* :
  `BAAI/bge-small-en-v1.5` est public, sous licence MIT, sans bandeau de retrait, et son identifiant
  est cité dans la documentation Groq/`sentence-transformers` courante. Le levier qui sortait le
  téléchargement du chemin de démarrage — `preload_from_hub:`, appliqué « *during the build time of
  your Space* », fichiers écrits « *in the default `huggingface_hub` disk cache
  ~/.cache/huggingface/hub`* », l'endroit que lit `SentenceTransformer` tant que `HF_HOME` n'est pas
  redéfini (vérifié : le code du dépôt ne le redéfinit pas) — **est activé depuis le 2026-12-26**, non
  pas sur le dépôt entier mais sur les **10 fichiers réellement lus**, revision épinglée. Le
  préchargement déplace la dépendance d'exécution vers l'étape de build : une reconstruction d'image
  avec le Hub injoignable ce jour-là pourrait échouer, et le champ n'a pas de section
  « behaviour guarantees ». Le risque est borné par ce qui a été mesuré — build de 4 s, six
  démarrages consécutifs sans descente de poids, `HF_HUB_OFFLINE=1` **non** activé pour que le
  téléchargement reste le repli — et la correction, si elle devenait nécessaire, tient en une ligne
  de frontmatter sans toucher au code.

### Déployé sur l'espace public — vérifications des 2026-12-25 et 2026-12-26

* **Identité d'arbre prouvée par hash** : `origin/main` = `882e428` (GitHub), `main` du Space =
  `99e0ad0`, un commit de synchronisation ajouté **par-dessus** `c325998` — aucun force push,
  aucune réécriture. L'API du Hub liste **74 fichiers**, exactement ceux du dépôt, **aucun
  chemin en écart et aucun contenu en écart**, l'arbre Git des deux côtés est `2542f7be…`.
* **`/ready` n'est pas joignable depuis l'extérieur** : un Space `sdk: gradio` n'expose que son
  port Gradio, et `/ready`, `/health` comme `/api/ready` y renvoient le **HTML** de l'application
  (mesuré : HTTP 200, `Content-Type: text/html`). La préparation ne se vérifie donc pas par une
  requête publique sur `/ready` mais par ce que le visiteur voit (voyant + bannière) et par les
  journaux internes — les chiffres `/ready` de ce document viennent de mesures locales et des logs
  du conteneur, jamais d'un appel public.
* **Le voyant public se vérifie sans dépenser une requête** : `evaluation/ready_probe.py` passe par
  Gradio comme un visiteur, sonde les deux voyants et ne pose **aucune** question. Rejoué sur **deux
  redéploiements consécutifs** — révision servie `b9f0bf9` à 01:28:13Z puis `0d44236` à 01:31:32Z,
  arbre Git à chaque fois identique à GitHub (`c4e6446`, puis `6f4e3dc`) : page publique **HTTP 200
  en 0,4 s**, **2/2** voyants « ✅ Pipeline opérationnel — 69 passages indexés, générateur
  `openai/gpt-oss-120b` » en **0,47–0,53 s**, **aucune** trace interne exposée, `gcTimeout`
  172 800 s (48 h avant veille), **0 appel fournisseur** (`metrics/public_ready.json`,
  `provider_calls: 0`, `questions posées: 0`). Le conteneur s'est donc relevé **seul**, deux fois de
  suite — index rechargé, modèle nommé, aucun geste manuel et aucun quota entamé pour le constater,
  ce qui est exactement la distinction que la contrainte « les quotas gratuits ne doivent pas être
  consommés par la surveillance ou la readiness » attendait de voir mesurée en production.
* **Premier visiteur anonyme sur `99e0ad0`, avant la clé** : refus en **0,49 s**, base
  documentaire intacte, **aucune** fuite (`gsk_`, `sk-ant`, `Traceback`, `Bearer`, `org_01`), mais
  la bannière annonçait « la clé API du fournisseur est **invalide ou révoquée** » alors qu'aucune
  clé n'est installée dans le conteneur. Les deux états ont un code distinct (`key_missing` vs
  `auth`) depuis ce commit, contrôlé par `harness.py` (cle absente) et `ui_gate.py` (bannière FR
  et EN).
* **Même visiteur sur `533603e`, après le correctif** : refus en **0,64 s**, base documentaire
  intacte, **aucune** fuite, et la bannière dit « la clé API du fournisseur **n'a jamais été
  configurée dans le conteneur** » — la cause vraie. La phrase de reprise nomme le geste attendu
  (libellé **verbatim** de `interface/gradio_app.py:566` : « ajouter la clé du fournisseur dans les
  Variables du déploiement ») au lieu de demander de « rétablir le compte » : une clé absente et un
  secret révoqué ne se réparent pas de la même façon. **Précision de terminologie** : l'emplacement
  réel est la section **Secrets** du Space (Settings → Secrets, API `POST /api/spaces/…/secret/{name}`),
  et c'est là qu'est `GROQ_API_KEY` — la bannière dit « Variables » parce que le texte est générique
  et ne nomme pas la plateforme. Le libellé de la bannière n'a **pas** été modifié pour ce mot : une
  chaîne visible est du code déployé, et la Space en ligne ne se revalide pas pour une coquille.
  L'artefact `public_provider_cause.json` garde la paire avant/après.
* **Premier visiteur anonyme après installation de la clé (`d22ff8e`)** : question réellement
  générée en **1,3 s**, 6 pages citées (`p. 2, 6, 8, 11, 23, 27`), **aucune** fuite. Le bandeau
  de parcours affichait en revanche « **Évaluation indisponible** » : le 429 TPD du juge était lu
  comme une panne de crédits, donc définitive, donc sans modèle de secours. Corrigé et rejeté au
  niveau des contrôles ci-dessous.
* **Le secours de l'évaluateur tombé juste en production (`04bdc2d`, 2026-12-26 01:06:56 UTC)** :
  un juge réel a refusé pour une vraie raison. Les journaux du conteneur (versionnés par
  `metrics/groq_429_secours_production.json`) :

  ```
  step_start step=groq.evaluate service=groq model=openai/gpt-oss-20b attempt=1
  ERROR  step_fail step=groq.evaluate http_status=429 error=groq quota : requests
         rate_limit_exceeded Rate limit reached for model `openai/gpt-oss-20b` … (org redigee)
  WARNING evaluate: openai/gpt-oss-20b refuse par le fournisseur
          (limite RPD atteinte sur le modele, reprise annoncee dans 864 s)
  step_start step=groq.evaluate service=groq model=openai/gpt-oss-120b attempt=1
  step_ok  step=groq.evaluate duration_ms=510.7 tokens_in=1010 tokens_out=204
  tokens in=4177 out=676 calls=['evaluate', 'generate', 'router']
  ```

  La réponse publique s'est terminée par « **Évaluation LLM-as-judge** — Fidélité 0,4 ·
  Pertinence 0,9 · Complétude 0,8 » en **1,75 s** au lieu du bandeau « Évaluation indisponible » :
  la fenêtre (`RPD`), la portée (`modèle`) et la reprise annoncée (864 s) sont lues sur le refus,
  le juge repart sur le modèle dont le compteur est libre, et la réponse principale n'a jamais été
  bloquée par la panne d'un appel de second rang. **0 occurrence d'`anthropic`** dans les journaux
  du conteneur, et l'identifiant d'organisation arrive déjà redigé (`org_redige`) du fournisseur.

### Exactitude factuelle de la réponse publique (hors ligne, 0 appel)

`evaluation/answer_audit.py` → `evaluation/metrics/answer_audit.json` : la réponse capturée sur
l'espace public est confrontée **champ par champ** au tableau 10.2 extrait du `NovaTech.pdf`
par pypdf. Aucune attente n'est écrite à la main : les lignes du tableau sont découpées par leurs
8 ancrages officiels, le pied de page de l'interface (sources, parcours, chronomètre) est retiré
avant comparaison.

| Mesure | Résultat | Ce que ça veut dire |
|---|---|---|
| **Fidélité** | **7/7** | chaque échéance, durée et statut repris par le modèle est celui de la ligne PDF correspondante — aucun champ déplacé d'une certification à l'autre, aucun champ inventé |
| **Dates inventées** | **0** | les 9 dates et trimestres énoncés existent tous dans le document (p. 23 pour le tableau, p. 11 et 27 pour les rappels) |
| **Complétude** | **7/8** | **DORA (Conformité prévue T3 2025)** figure dans le tableau et disparaît de la réponse : exacte mais partielle |
| **Pages citées utiles** | **3/6** | seules p. 23, p. 27 et p. 11 portent un fait repris ; p. 2, p. 6 et p. 8 sont des voisines de retrieval, citées sans porter la réponse |
| **Citations alignées sur la réponse** | **non** | la réponse publique ne contenait **aucune** référence de page en ligne ; les 6 pages affichées étaient **intégralement** le jeu récupéré (`citations_surabondantes: [2, 6, 8, 11, 23, 27]`, `citations_inline: []`) — le bloc « Sources » créditait donc des pages qu'aucune affirmation ne reprend |

Le même audit, rejoué sur deux réponses publiques distinctes (`d22ff8e` puis `04bdc2d`, chacune
réellement générée par le conteneur), rend **les mêmes chiffres** : la réponse est stable, et son
omission l'est aussi.

### Correction ciblée des citations et de la complétude (2026-12-26)

Le diagnostic ci-dessus a une cause unique et locale : `retrieve_node` fabrique une étiquette par
passage retenu, et `run_agentic_rag` les affichait toutes (`agents/orchestrator.py:164-169`). Ce
n'est pas un défaut de retrieval — les 8 passages étaient bien les candidats — mais un défaut de
**traitement des citations**. Correction en deux points, sans toucher au retrieval, au scoring ni à
l'architecture :

* **règle de génération** (`generation_prompts`, branche « contexte documentaire ») : chaque
  affirmation factuelle se termine par sa page d'origine au format `(p. N)` reprise de l'en-tête
  `[fichier — p. N]`, **aucune page dont le modèle ne reprend pas un élément** n'est référencée, et
  une énumération (tableau, liste de certifications, barème) est reprise **entièrement, y compris
  les lignes « en cours » ou « planifié »** — c'est la règle qui vise l'omission de DORA, sans
  qu'aucun fait n'ait été codé en dur dans le prompt ;
* **filtre d'affichage** (`orchestrator.cited_sources`) : le bloc « Sources » ne conserve que les
  pages réellement affirmées. Trois garde-fou sont testés, parce que supprimer de la provenance
  serait pire que la sur-afficher : réponse **sans** référence de page → les 8 étiquettes restent ;
  page affirmée **absente** des passages retenus → aucune étiquette retirée **et** anomalie
  journalisée ; ordre d'origine conservé.

L'attribution est **mesurée, pas supposée** : `evaluation/context_probe.py` rejoue la question
publique capturée contre l'index local (0 appel fournisseur) et rend
`metrics/context_probe.json` — les 7 faits attendus sont **tous** dans les 8 passages présentés au
générateur, DORA au **rang 3** sur `NovaTech.pdf — p. 23` (score 0,7030). L'omission de DORA et les
citations surabondantes viennent donc du **traitement après récupération**, exactement la zone que
couvrent les deux corrections ci-dessus ; le retrieval, le scoring et l'architecture restent
inchangés, comme demandé.

Mesuré **en local, bouchon de test** (`harness.py`, 4 contrôles nouveaux, **44/44** — dont le nom
exact de l'artefact `bout en bout : 2 pages affirmees sur 8 recuperees -> 2 citations affichees`) et
`ui_gate.py` **19/19** inchangé. L'audit hors ligne est rendu sensible à cet écart : il sépare
désormais `citations_inline` — les pages que la réponse s'attribue —, `citations_affichees` — celles
que l'interface montre — et `citations_surabondantes` — l'écart des unes aux autres.

Le correctif est **servi** : GitHub `112be6a`, Space `4528118`, même arbre
`ec47c3cb678c09aae77db07cec1d42f119b31197`, build → servi en 51 s (05:58:57Z `RUNNING_APP_STARTING`,
05:59:48Z `RUNNING`), et la sonde publique sur cette révision rend « PRET » avec 2/2 voyants
opérationnels, 69 passages, générateur `openai/gpt-oss-120b`, **0 question posée et 0 appel
fournisseur** (`metrics/public_ready.json`).

**Ce qui reste à prouver en production**, à la fenêtre de quota : qu'une réponse publique réelle
(1) référence ses pages en ligne, (2) affiche des citations alignées et donc un score « pages
utiles » supérieur à 3/6, et (3) reprend la ligne DORA pour passer de complétude 7/8 à 8/8. Ces
trois chiffres ne sont **pas** acquis par le test local : le bouchon ne génère pas le texte du
modèle. La mesure est programmée (campagne 7 de l'automatisation, via `evaluation/answer_audit.py`
sur la dernière observation publique).

### Quotas gratuits mesurés (2026-12-25, appels réels)

* **100 requêtes et 200 000 tokens par modèle et par « jour »** — les compteurs sont **par
  modèle** et **glissants** : relevé à 19/100 restants sur `openai/gpt-oss-20b` avec remise à zéro
  annoncée à **+19 h 26 m**, et 32/100 sur `openai/gpt-oss-120b` avec **+16 h 19 m**. Il n'existe
  donc **aucune** réinitialisation à minuit UTC, et aucune documentation Groq ne la garantit.
* Un 429 peut citer « tokens per day (TPD) … Please try again in **4m24s** » : la fenêtre est
  glissante et **provisoire**. `core/llm.py` ne verrouille le modèle que si l'attente annoncée
  vaut l'échelle du jour (`LLM_DAY_LOCK_SECONDS=3600`) ; sinon le retry attend la durée dite.
* **Un refus de débit n'est pas une panne de crédits** (mesuré sur la Space le 2026-12-26, à la
  révision `d22ff8e`) : la phrase de limite de Groq se termine par l'URL de sa page de facturation
  — « … try again in 6m55s. Need more tokens? Upgrade to Dev Tier today at
  https://console.groq.com/settings/billing ». Le marqueur `billing` lisait donc ce creux de
  7 minutes comme « crédits payants épuisés », **permanent**, sans second appel : l'évaluation
  s'arrêtait alors qu'il restait 12 appels sur le modèle lourd, et le visiteur voyait
  « Évaluation indisponible ». La branche 429 passe désormais **avant** les lecture du texte,
  `billing` seul n'est plus un marqueur, et l'erreur porte la **fenêtre** (`TPD`, `RPD`, `TPH`,
  `RPH`, `TPM`, `RPM`) et la **portée** (`modèle` ou `compte`) que le fournisseur nomme lui-même.
* Le modèle ne réessaie plus au plafond d'attente quand le fournisseur annonce une reprise plus
  longue (`_attempt` : `retry_after > LLM_RETRY_WAIT_MAX` ⇒ on sort tout de suite) : la reprise
  existera, pas dans les 15 prochaines secondes. Faire dormir le visiteur pour rien serait
  compté comme une latence du service, alors que c'est la sienne.
* **8 000 tokens par minute et par modèle** (`x-ratelimit-limit-tokens`, relevé 2026-12-25 à
  21:35 UTC, fenêtre glissante de 615 ms) : la limite qui mord sur un pic de visiteurs simultanés
  n'est **pas** le contingent journalier. Or une question réelle consomme **2 457 à 4 206 tokens**
  (`metrics/groq_smoke.json`, trois questions générées sur Groq, dont 104-188 tokens de
  raisonnement) : la fenêtre minute bride donc le débit à quelques questions par minute, ce qui
  justifie `max_concurrent_runs=3` et le burst de trois questions simultanées dans la campagne
  publique.
* `GET /models` (la readiness) ne consomme **aucun** token et ne renvoie **aucun** en-tête de
  quota (réponses servies par le cache CDN) — la vérification du démarrage est donc gratuite, et
  le relevé de quota ne peut provenir que d'une réponse de génération.

### Garde-fous de quota appliqués

* Budget applicatif **sous** le quota lu : `LLM_DAILY_REQUEST_LIMIT=92`, `LLM_DAILY_TOKEN_LIMIT=180000`.
* Verrou **par modèle** : un modèle épuisé n'est plus réessayé, le suivant prend le relais ; le
  verrou se lève tout seul à l'heure communiquée par le fournisseur.
* **Un plafond de modèle cède au modèle alternatif, un plafond de compte arrête la chaîne.** Chez
  Groq les compteurs sont par modèle : « tokens per day » sur `gpt-oss-20b` laisse intact celui de
  `gpt-oss-120b`, qui peut encore répondre ou évaluer. Quand le refus ne nomme aucun modèle
  (« for your organization across all models »), rappeler un autre modèle du même compte ne fait
  que repayer le même 429 — la chaîne s'arrête au **premier** appel (prouvé : 1 appel HTTP, pas 2).
* **Une défaillance de l'évaluateur ne bloque jamais la réponse** : le juge est `optional=True`,
  son échec est consigné au bandeau (« Évaluation indisponible ») et la génération reste servie.
  Le correctif porte ici sur le **devoir de secours** : avant, l'évaluateur mourait d'une cause mal
  lue ; maintenant il repasse sur le modèle dont le compteur est libre.
* **Refus avant appel** sur panne définitive : le deuxième visiteur d'une journée à sec ne
  consomme plus un seul appel (prouvé en HTTP : 2 appels pour la première question, 0 pour la suivante).
* Readness sans génération : 1 liste de modèles au boot, 0 génération, et 8 sondes `/ready` +
  `/health` n'ajoutent **aucun** appel fournisseur.
* Transport borné : `LLM_MAX_ATTEMPTS=2`, attente plafonnée à `LLM_RETRY_WAIT_MAX=15 s`,
  `LLM_READ_TIMEOUT=90 s`, budget d'appels et de tokens **par question**, historical cap, graphe
  acyclique (pas de boucle d'agent).
* Une heure de reprise ne s'affiche **que** si le fournisseur l'a annoncée ; sinon le message dit
  que la reprise est automatique, sans date inventée. Quand plusieurs modèles sont verrouillés,
  c'est la **première** fenêtre libre de la chaîne qui est annoncée (`core/llm.py:next_release`),
  pas la dernière — promettre 07:00 alors qu'un modèle du rôle répond déjà à 03:40 ferait attendre
  un créneau inutilement.
* **Campagne publique coupée à la panne définitive** : `public_probe.py` s'arrête à la première
  réponse portant une cause qui ne se règle pas en réessayant, et consigne `campagne:
  "interrompue"` avec le compte des questions posées. Mesuré le 2026-12-25 sur `367489b` :
  **1 question puis arrêt** (`metrics/public_validation_cle-absente.json`), 0 appel fournisseur.
* Le code de cause exposé par `/ready` est normalisé (`quota_jour` côté releve local et
  `quota_day` côté 429 décrivent la même cause pour le visiteur). **Une clé absente n'est pas une
  clé révoquée** : `key_missing` et `auth` sont deux causes distinctes depuis la mesure publique du
  2026-12-25 (`metrics/public_provider_cause.json`), parce que le geste de l'opérateur change —
  ajouter une variable au déploiement versus refaire le secret du compte — et la bannière le dit
  dans les deux langues.
* **Recharge de secours bornée de la base vectorielle** : si une recherche échoue alors que le
  service tournait, l'index est rechargé depuis le fichier versionné (sinon reconstruit depuis le
  PDF), au plus `VECTOR_RECOVERY_MAX_ATTEMPTS=2` fois par processus et jamais à moins de
  `VECTOR_RECOVERY_COOLDOWN_S=300` s d'intervalle. Les compteurs (`search_errors`,
  `recovery_attempts`) restent lisibles dans `/ready` : une réparation silencieuse ne serait pas
  honnête envers la veille.

### Ce qui n'est pas encore mesuré sur cette base

La comparaison complète `gpt-oss-120b` contre `gpt-oss-20b` (routage, génération, évaluation), la
grille complète des décisions du routeur, la relance conversationnelle et l'isolation d'un second
visiteur **restent ouvertes à la clôture** : leurs harnais sont versionnés et prêts, mais leur
exécution consommerait le quota journalier gratuit que la démonstration doit garder pour les
visiteurs — priorité posée par le brief. Elles ne sont donc pas présentées comme validées.

Ce qui l'est, et qui fonde le verdict : les **contrôles fonctionnels** — 15/15 contrôles publics
anonymes sur la base Groq, 18/18 réponses alignées sur leurs oracles et leurs pages citées, 8/8
certifications, veille GitHub Actions 6/6, secours de modèle et dégradation silencieuse mesurés,
redémarrage réel chronométré, et une **dernière génération publique anonyme réellement obtenue sur la
révision clôturale** (`metrics/public_provider_cause.json`, observation `b55d3d3` : réponse de
1 898 caractères en 2,47 s, `p. 23` et `p. 27` citées en ligne et en pied, les trois scores du juge
rendus, 0 trace interne). **Verdict : `PRODUCTION_VALIDÉE`** pour le comportement de la démonstration
servie au visiteur anonyme — sans que rien ici ne vaille une garantie de disponibilité annuelle,
aucun des trois fournisseurs gratuits ne l'assurant.

Le **classement hybride cosine + BM25** est mesuré et **adopté** à 0,1 depuis
`evaluation/metrics/hybrid_ab.json` (tableau « qualité documentaire » plus haut) : rappel HELDOUT
0,867 → 0,933, aucune question perdue, +2,7 ms de classement, +0,4 MiB de mémoire. La sonde
préalable, hors dépôt, donnait le même gain ; la reprise à travers `vector_store.search()` l'a
confirmé et a rendu le chiffre citable comme comportement de production. `RETRIEVAL_HYBRID_ALPHA`
reste un levier : à 0 le chemin Qdrant cosine seul de la phase 1 est rejoué à l'identique.

### Surveillance sans dépense

`.github/workflows/demo-watch.yml` (cron `30 6 * * 1`, ou déclenchement manuel) exécute
`evaluation/watchdog.py` : réveil de la Space, une question FR et une question EN avec oracle
vérifié sur le PDF, contrôle des citations, détection des familles de panne (facturation, quota,
modèle retiré, clé absente, clé révoquée, réseau, backend absent) et rapport succinct dans le
résumé de run. **Aucune clé Groq côté client, aucun token Hugging Face, aucun sondage court** — la
surveillance ne doit pas servir à maintenir artificiellement la Space éveillée.

Le harnais a été **exécuté réellement** contre la Space déployée (`metrics/watchdog_2026-12-25.json`)
: 10,4 s au total, reprise de veille 0,4 s, révision `99e0ad0` confirmée sans token, bandeau public
traduit, et les deux questions **honnêtement en échec** parce qu'aucune clé n'est encore installée
dans le conteneur. Ce premier run a aussi **cassé le script** — `symptom_of` itérait sur des
`(regex, drapeaux)` comme s'ils étaient compilés (`AttributeError: 'tuple' object has no attribute
'search'`), ce qui aurait tué la planification du lundi avant l'écriture du rapport. Réparé, re-joué
sur `9bfd493` : 8,5 s, **4/6**, et la panne est désormais classée `cle_absente` (et non plus
`cle_invalide`) dans les deux langues — la veille nomme la cause vraie.

Le workflow lui-même a été **exécuté sur GitHub Actions** (run `51850554584`, déclenchement manuel
du 2026-12-25) : `actions/checkout` + Python 3.12 + deux dépendances, sonde anonyme depuis les
runners GitHub, 6,4 s, révision `9bfd493` lue **sans aucun token**, mêmes 2 KO, artifact
`watchdog-*.json` conservé, job rouge. Ce job rouge n'est pas une régression : l'horodatage du
secret le prouve. `GROQ_API_KEY` n'a été enregistré dans les **Secrets Hugging Face** du Space que
le **2026-12-26T00:05:02Z**
(liste des secrets, noms seuls lus — `ANTHROPIC_API_KEY` y figure depuis le 2026-06-26 mais n'est
jamais lu : `ENABLE_PAID_FALLBACK=false`, 0 appel `api.anthropic.com` mesuré dans les journaux du
conteneur) ; le run du 2026-12-25 à 21:28:02Z précède donc la clé de **2 h 37 min** et sa couleur
rouge est exactement le comportement attendu avant installation — c'est la preuve que le circuit de
veille fonctionne **sans secret côté client et sans dépense**, y compris quand il tombe sur une
panne réelle.

Reste à faire, et elle est datée : rejouer `demo-watch.yml` **après** rétablissement de la
génération, ce qui ne peut pas arriver avant la remise à zéro des fenêtres quotidiennes Groq
mesurées le 2026-12-26 (`openai/gpt-oss-20b` : 4 requêtes restantes, reprise ~00:27Z le 27 ;
`openai/gpt-oss-120b` : 12 restantes, reprise ~21:32Z le 26). Chaque run de veille consomme
**6 requêtes gratuites** (2 questions × routeur + générateur + juge), et les brûler avant
l'heure priverait la validation publique finale de sa réserve. Le rejeu est donc porté par une
automatisation locale ancrée sur **2026-12-27T01:30Z** — la première exécution — puis toutes les
6 h jusqu'au 2026-12-29T12:00Z (10 tentatives), enchaînée aux six campagnes dans l'ordre du brief :
validation publique 15 contrôles → redémarrage → veille → secours de génération → benchmark
120b/20b → grille du routeur, plus le contrôle d'effet du correctif de citations
(`answer_audit.py` + `context_probe.py`). **Aucun budget n'est engagé d'avance** : la première
étape de chaque tentative relit les quota restants et s'arrête sans appel si la fenêtre est
insuffisante (voir §Automatisation locale).

Budget **par modèle**, calculé depuis l'usage réellement comptabilisé (`metrics/groq_smoke.json` :
3 questions = 6 requêtes / 6 897 tokens sur `openai/gpt-oss-20b`, 3 requêtes / 3 691 tokens sur
`openai/gpt-oss-120b`) :

| Campagne | req 120b | req 20b | tokens 120b | tokens 20b |
|---|---|---|---|---|
| 1. publique anonyme (9 questions : 6 cas + burst 3) | 9 | 18 | ~17 100 | ~20 700 |
| 2. redémarrage + revalidation (2 questions) | 2 | 4 | ~3 800 | ~9 200 |
| 3. watchdog GitHub Actions (2 questions) | 2 | 4 | ~3 800 | ~9 200 |
| 4. secours de génération (2 questions) | 0–1 | 4 | 0 | ~9 200 |
| 5. benchmark comparatif (78 appels : 26 routing ×2, 7 générations ×2, 4 absences ×2, 2 juges ×2) | 39 | 39 | ~60 000 | ~60 000 |
| 6. grille du routeur (23 questions, routeur seul) | 0 | 23 | 0 | ~37 300 |
| **total planifié** | **~52** | **~92** | **~85 000** | **~145 000** |

Le plafond mesuré est de 100 requêtes et 200 000 tokens **par modèle** et par jour glissant : la
campagne passe sous la fenêtre du modèle lourd, mais consomme ~92 des 100 requêtes du modèle léger.
D'où la règle de fractionnement : les campagnes 1 à 4 (30 requêtes sur 20b) priment sur 5 et 6, une
tentative qui n'a pas la place s'arrête sur `metrics/quota_gate.json` et la suivante reprend là où
l'artefact s'est arrêté — aucune mesure validée n'est refaite, aucun appel n'est brûlé en
« réessayage ».

Point tenu honnêtement **non vérifiable** ici : la réception effective de la notification. Aucun
service payant n'a été branché pour la veille ; GitHub se contente d'un e-mail natif au
propriétaire (Watch > Actions) quand un run passe rouge — le run `51850554584` a bien produit ce
déclencheur, mais seule la boîte du propriétaire peut confirmer qu'elle a reçu le message.

**Relevé du 2026-12-26 (0 appel fournisseur)** : l'API Actions rend `state: active` pour « Veille
hebdomadaire de la démonstration » (`demo-watch.yml`, `updated_at` 2026-12-25T14:44:28-06:00), le
dépôt est `public`, `archived: false`, et l'historique ne compte qu'un run — `51850554584`. Le
prochain déclenchement planifié est **2026-12-28T06:30Z** : le cron `30 6 * * 1` s'interprète en
UTC. Sur la condition de désactivation : GitHub coupe les workflows planifiés d'un dépôt public
après **60 jours sans activité** ; `pushed_at` vaut **2026-12-26T06:05:44Z**, donc ce délai court
depuis aujourd'hui et n'expirerait, sans aucun push ni PR, que vers le **2027-02-24**. Règle
**documentée et relisible** (`state`), pas encore **observée** depuis ce dépôt — et elle ne sera pas
contournée par de faux commits : si la veille s'éteint faute d'activité, ce sera écrit dans les
limites.

**Interaction assumée entre veille et campagnes** : chaque run de veille consomme **6 requêtes
gratuites** sur les mêmes fenêtres glissantes que les six campagnes (budget ~92 des 100 requêtes de
`openai/gpt-oss-20b`). Un run planifié au lendemain d'une journée pleine de campagnes peut donc
passer rouge sur `requests per day` sans que la démonstration soit cassée — le run nommera la cause
(`quota`, avec l'heure de reprise du fournisseur) et se lit comme ce qu'il est : une limite de
débit, pas une régression.

### Automatisation locale : les cinq questions, réponses mesurées (2026-12-26) — désactivée à la clôture

La chaîne différée est portée par **une automatisation Qoder locale** (pas un `schtasks` Windows,
pas un service) : la tâche `c6b72dbc-9251-4ca4-aa28-7b199844f21a`, « Campagnes Groq différées
(fenêtre de quota) », révision 6. Relevé renvoyé par l'outil de planification lui-même :

| Champ | Valeur relevée |
|---|---|
| activée | **`enabled: false`, `pauseReason: "manual"`, `nextRunAt: null` depuis la clôture** (2026-12-26, décision du brief : « désactive l'automatisation locale des campagnes différées ») ; elle était `enabled: true`, `pauseReason: null` pendant la fenêtre |
| rythme | `kind: every`, `everyMs: 21600000` (6 h), `anchorAt: 2026-12-27T01:30:00Z` |
| prochaine exécution | `nextRunAt` = **2026-12-27T01:30:00Z** avant clôture (heure UTC décodée de l'epoch), `null` après |
| fin | `expiresAt` = **2026-12-29T12:00:00Z**, soit **10 tentatives** au maximum |
| périmètre | `cwd` = le dépôt réel `Second Project Enterprise-Copilot` (scope répertoire) |
| modèle / autorisation | modèle enregistré `efficient`, `permissionMode: bypassPermissions`, `outputMode: independent`, `deleteAfterRun: false` |
| historique | `lastRunAt: null`, `lastRunStatus: null`, `consecutiveFailures: 0` — **la tâche n'a jamais été exécutée** |

**1. L'ordinateur doit-il rester allumé ?** Oui. Le planificateur est un processus de
l'application (relevé : `Qoder` PID 5636, démarré le 2026-12-25 09:18:54, 14 processus
`Qoder.exe`, session Console) ; il n'existe aucune tâche système hors de l'application. Et le poste
s'endort tout seul : plan d'alimentation « Haute performance » (`8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c`),
« Veille après » = `0x00003840` = **14 400 s = 4 h sur secteur** (`0x00001c20` = 2 h sur batterie),
« Éteindre l'affichage après » = 45 min / 30 min. Une exécution à 01:30 UTC n'a donc lieu que si le
poste n'a pas dormi depuis 4 h — poser la machine sur « veille désactivée » pendant la fenêtre, ou
lancer les campagnes à la main, reste du ressort du propriétaire.

**2. Fonctionne-t-elle Windows verrouillé ?** Oui, par conception du verrouillage : `Win+L`
protège le bureau, ne suspend pas les processus et n'exécute aucune veille (le plan ne comporte pas
de règle « veille au verrouillage », seuls `STANDBYIDLE` et `VIDEOIDLE` existent). **Cette réponse
n'est pas encore appuyée par une exécution réelle** (`lastRunAt: null`).

**3. Peut-elle réveiller un ordinateur en veille ?** **Non — et c'est une mesure, pas une
déduction.** `powercfg /a` : ne sont disponibles que « Veille (Mode faible consommation S0)
Connecté au réseau », « Mettre en veille prolongée » et « Démarrage rapide » ; S1, S2, S3 et la
veille hybride sont indisponibles. Surtout, le paramètre « Autoriser les minuteurs de sortie de
veille » (`RTCWAKE`) vaut **index `0x00000000` = « Désactiver » sur courant alternatif comme sur
courant continu** : aucune minuterie ne peut sortir la machine de veille, ce qui rend la question du
réveil sans objet tant que ce réglage n'est pas changé (je ne le change pas, il relève du
propriétaire). Deux points restent **non vérifiables sans élévation**, et je ne l'ai pas demandée :
`powercfg /waketimers` et `powercfg /requests` répondent « Cette commande nécessite des privilèges
d'administrateur » ; `powercfg /lastwake` rend « historique des sorties de veille — 1 » avec
« sources de sortie de veille — 0 », ce qui ne prouve rien.

**4. Reprend-elle automatiquement après une interruption ?** Oui, par trois mécanismes écrits dans
la tâche elle-même, pas par espérance : (a) le rythme `every` 6 h jusqu'à `expiresAt` — une fenêtre
de quota insuffisante ne consomme rien, l'étape 0 écrit `quota_gate.json` et s'arrête, la tentative
suivante reprend ; (b) la **règle d'idempotence** : une campagne est close si son artefact existe
et que son `provenance.git_sha` porte l'arbre courant, donc une exécution ne refait jamais une
mesure validée ; (c) `deleteAfterRun: false` — la définition survit à chaque run. Limite assumée :
si l'application est **fermée** à l'heure du déclenchement, la tentative est perdue (le
planificateur n'est pas un service Windows) et la suivante a lieu 6 h plus tard.

**5. Où seront enregistrés les résultats ?** Trois endroits, tous vérifiables après coup : les
artefacts versionnés `evaluation/metrics/*.json` (et `logs/`), commités puis poussés sur GitHub avec
resynchronisation de la Space ; la section correspondante du présent README, mise à jour avec les
chiffres réels ; et, pour chaque exécution, **une conversation propre** dans l'onglet Automations de
Qoder (`outputMode: independent`) — c'est là que la preuve d'exécution, et non de planification, se
lit.

Rappel du brief, tenu : **la planification n'est pas une preuve d'exécution.** À cette heure, la
seule preuve d'exécution réelle de la chaîne différée est le run manuel `51850554584` du watchdog
sur GitHub Actions, pas cette tâche.

**À la clôture (2026-12-26) :** la tâche est désactivée par décision du brief, et comme elle n'a
**jamais tourné**, aucune campagne différée n'a été portée par elle — benchmark comparatif
`120b`/`20b`, grille complète des décisions du routeur, relance conversationnelle et isolation d'un
second visiteur restent **ouvertes**, leurs harnais versionnés étant prêts (`groq_benchmark.py`,
`grader_decisions.py`, `public_followup.py`) et rejouables sur demande, sans dépendance de la
démonstration. La raison est celle posée par le brief lui-même : *la disponibilité pour les visiteurs
prime sur la consommation de quotas liée aux benchmarks*. Rien n'est supprimé, aucune donnée effacée.
**La veille hebdomadaire GitHub Actions, elle, reste active** (`.github/workflows/demo-watch.yml`,
`state: active`, relevé via l'API) : le brief demande de la conserver, et son extinction automatique
après 60 jours sans activité du dépôt ne change rien au fonctionnement de la Space.

---

## ⚠️ Limites connues (aucune masquée)

* **1 question anglaise sur 15 du jeu tenu en réserve reste non récupérable** dans le top-8 :
  « What supplier payment terms does NovaTech apply ? » — le fait n'apparaît qu'au **63ᵉ** des
  69 passages, rang 0 dans `metrics/retrieval_quality.json` (mode `hybride_cosine_lexicale`).
  L'autre échec historique, « How many employees did NovaTech have at the end of 2024 ? », est
  **récupéré** par la fusion BM25 (rang 17 → **rang 8**, donc à la limite du contexte rendu : un
  `RETRIEVAL_TOP_K` plus bas la reperdrait). Le PDF est rédigé en français ; les questions anglaises
  très factuelles restent pénalisées. Un reranker multilingue serait la correction, pas un réglage de
  seuil.
* **La réponse publique est exacte mais partielle** : sur la question des certifications, le
  tableau 10.2 du PDF compte 8 lignes, la réponse en reprend 7 — **DORA (Conformité prévue
  T3 2025)** est absent (`metrics/answer_audit.json`, mesuré sur les révisions `d22ff8e` puis
  `04bdc2d`). Rien de ce qui est affirmé n'est faux. **Attribution corrigée le 2026-12-26** :
  la ligne DORA était bien présentée au générateur — reproduction hors ligne de la recherche sur
  la question capturée, 8 passages rendus, `NovaTech.pdf — p. 23` en **rang 3** (score 0,7030)
  avec le fragment « … PCI-DSS Niveau 3 … DORA (Digital » ; **0 appel fournisseur**. L'omission est
  donc une **perte à la génération**, pas une défaillance de retrieval, et c'est ce que corrige la
  règle « reprend toutes les lignes de l'énumération, y compris « en cours » / « planifié » ».
* **3 pages citées sur 6 portent réellement un fait** : `p. 2`, `p. 6` et `p. 8` accompagnent
  `p. 23` (le tableau) sans rien lui apporter. Une liste de sources honnête mais bruitée — le
  seuil de score cosine ne sépare pas le pertinent de l'étranger (voir §Pertinence). L'écart est
  plus net depuis l'audit du 2026-12-26 : la réponse publique ne portait **aucune** référence de
  page en ligne (`citations_inline: []`) et les 6 pages affichées étaient intégralement le jeu
  récupéré ; le filtre `cited_sources` corrige l'affichage, son effet chiffré reste à mesurer sur
  une réponse réelle à la fenêtre de quota.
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
* **Un seul point de défaillance externe assumé : le compte LLM.** La base vectorielle ne
  dépend plus d'aucun service. Depuis la phase 2, ce compte est **gratuit** : Groq (modèles
  `openai/gpt-oss-120b` + `openai/gpt-oss-20b`), avec un budget applicatif calculé sous les
  quotas mesurés (100 requêtes et 200 000 tokens par modèle et par jour) — aucune carte
  bancaire, aucun rechargement, aucun service payant.
  Historique de la phase 1 : le compte Anthropic de développement et celui de la Space ont
  vu leurs crédits passer à zéro (HTTP 400 « Your credit balance is too low », logs du
  conteneur des 03:16:21, 03:29:05 et 03:51:27, `req_011CiMmHe38ezNNAi8RECo6U`) ; la
  démonstration avait affiché le bandeau de panne au lieu de générer, sans substitut branché
  automatiquement. Cette dépendance est ce que la migration vers Groq supprime.
* **Capacité quotidienne bornée par le quota gratuit** : la répartition des appels est **mesurée**
  (`metrics/groq_smoke.json`, trois questions réelles sur Groq) — 1 appel de génération sur
  `openai/gpt-oss-120b` et **2** appels (routeur + évaluateur) sur `openai/gpt-oss-20b`. Le
  modèle léger est donc le goulot : sous le verrou applicatif de 92 requêtes **par modèle**,
  l'ordre de grandeur est **~45 questions par jour** (46 par le calcul 92/2, et 30 à 40 en
  pratique dès qu'une question déclenche un retry). Chiffre **calculé** depuis les plafonds
  mesurés, pas une garantie du fournisseur : les compteurs sont glissants et partagés avec toute
  autre utilisation de la clé.
* **Trois campagnes comparatives restent ouvertes à la clôture, aucune n'est présentée comme
  validée** : le benchmark réel `gpt-oss-120b`/`gpt-oss-20b`, la grille complète des décisions du
  routeur (23 appels) et la paire relance/isolation (`public_followup.py`). Elles se partagent le
  même quota journalier que les visiteurs ; le brief pose que **la disponibilité prime sur la
  consommation liée aux benchmarks**, l'automatisation qui devait les jouer a donc été **désactivée
  sans avoir tourné**. La campagne publique anonyme complète, elle, **est close** : 15/15 sur
  `1c0f724`, 15/15 après redémarrage réel sur `9070ac5`, et une génération clôturale sur `b55d3d3`.
  Le verdict `PRODUCTION_VALIDÉE` porte sur les contrôles fonctionnels du service rendu au visiteur,
  non sur la supériorité d'un modèle.
* **Le relevé local direct des cotes Groq est, ce jour-là, impossible** : `api.groq.com` répond
  **HTTP 403 « error code: 1010 »** (blocage en bord de réseau, coté poste du propriétaire) aux deux
  appels minimaux tentés à 20:54Z, sans en-tête `x-ratelimit-*`. **Aucune restriction n'a été
  contournée** ; la capacité a donc été appréciée par la voie qui compte — une question anonyme
  réellement servie, juge inclus, à 23:52Z — et non par un compteur local.
* **Le poids d'embedding est dans l'image depuis le 2026-12-26 — la dépendance au Hub devient
  résiduelle, pas nulle.** Le frontmatter conserve `models:` (que la référence décrit comme une
  **métadonnée** d'inventaire, sans préchargement) et y ajoute `preload_from_hub:` sur les
  **10 fichiers réellement lus** du snapshot `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`, soit
  **134 411 157 octets (128,18 MiB)** dont `model.safetensors` seul à 127,3 MiB — ordre de grandeur
  déjà relevé dans le cache local (11 fichiers, 128,3 MiB) et cohérent avec le `disk_mb = 134,5` de
  `metrics/ab_models.json` comme avec `index.embed_load_s = 2,75 s`. La liste est **minimale** :
  chargement réussi hors réseau dans un cache neuf, sockets coupés, puis **`TypeError:
  Pooling.__init__() missing 1 required positional argument: 'embedding_dimension'`** quand le seul
  fichier en sous-dossier en est retiré. Sur les six démarrages consécutifs qui ont suivi la
  bascule — cinq reconstructions d'image et un redémarrage réel — le conteneur servi (`40a54e4`)
  n'affiche plus **aucune** ligne de téléchargement de poids —
  l'écart relevé jusqu'ici entre les « 86,7 Mo » des journaux du 25/12 et les 128,3 MiB du cache
  devient sans objet, la descente n'ayant plus lieu. Ce qui dépend encore du Hub à chaque démarrage,
  mesuré dans ces mêmes journaux : la résolution de la revision et les contrôles d'`etag`, plus la
  fiche `README.md` du dépôt de modèle (94,8 ko), hors liste déclarée — requêtes **sans token**, donc
  sous les limites non authentifiées de Hugging Face.
* **Bruit de logs serveur, sans effet visiteur** : `Exception ignored in
  BaseEventLoop.__del__ … ValueError: Invalid file descriptor: -1` apparaît au moment du
  lancement de Gradio (Python 3.11 du Space). Ces traceback restent dans les journaux HF,
  ne sont pas renvoyés au navigateur, et n'interrompent ni le backend ni l'interface.
* **Le fallback web** (DuckDuckGo Instant Answer) est limité et sert à démontrer un
  routage alternatif, pas à concurrencer un moteur de recherche. Sa citation est donc
  explicite : `Web (DuckDuckGo) — non vérifié dans le PDF NovaTech` (en anglais
  `not verified against the NovaTech PDF`), et le générateur a l'ordre de déclarer
  l'absence du fait dans les documents avant de le résumer. Une réponse marquée « Web »
  n'est pas une preuve de retrieval : la campagne publique (`evaluation/public_probe.py`)
  compte ce cas comme un échec de contrôle.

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
