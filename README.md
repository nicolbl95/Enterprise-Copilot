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

> **Démo publique — sans compte et sans clé API côté visiteur :**
> <https://huggingface.co/spaces/nicolbl95/enterprise-knowledge-copilot>

## 📖 Présentation

**Enterprise Knowledge Copilot** interroge une documentation d'entreprise avec une architecture
**RAG multi-agents**. La démonstration joue l'assistant de connaissance interne de
**NovaTech Industries** (entreprise fictive) à partir d'un manuel d'entreprise PDF de 28 pages.

Chaque réponse est **sourcée par page** (`NovaTech.pdf — p. 23`), le **parcours des agents** est
affiché, et une évaluation **LLM-as-judge** publie des scores de fidélité, pertinence et
complétude. L'interface est **bilingue FR / EN** : la langue choisie s'impose à la réponse, même si
le document source est en français.

Coût d'exploitation **0 €** : Space Hugging Face `cpu-basic` gratuite, générateur sur l'offre
gratuite de Groq, aucun service vectoriel externe, aucune carte bancaire, aucun renouvellement
manuel.

## ✨ Fonctionnalités

| Fonction | Ce qui est réellement servi |
| --- | --- |
| RAG multi-agents | retrieval → filtrage de pertinence → génération → auto-évaluation, orchestration LangGraph |
| Recherche hybride | score `(1−α)·cosine + α·BM25` sur le texte déjà indexé, α = 0,1 |
| Routage intelligent | le routeur décide « contexte suffisant ? » : génération documentaire ou repli web étiqueté |
| Citations documentaires | page du PDF citée en ligne **et** en pied de réponse, filtrée sur les pages réellement affirmées |
| LLM-as-judge | trois scores par réponse, jamais bloquants : un juge en panne laisse passer la réponse |
| Suivi conversationnel | historique conservé par session, visiteurs isolés, aucune mémoire partagée |
| Interface bilingue | FR / EN commutable, réponses, bandeaux d'état et messages d'erreur traduits |
| Démo publique | aucune authentification, aucune clé côté navigateur, limites de débit par adresse |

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

**Stack :** Python · LangGraph · FastAPI · Gradio · Qdrant embarqué · Sentence Transformers ·
Groq (`openai/gpt-oss-120b` / `openai/gpt-oss-20b`) · Langfuse (optionnel) · Hugging Face Spaces ·
GitHub Actions.

## 🎯 Choix techniques différenciants

| Choix | Pourquoi, et ce qui le prouve |
| --- | --- |
| **Fusion cosine + BM25** | le lexical est calculé sur le texte **déjà** stocké : aucun modèle ni service ajouté. Une question anglaise passe du rang 17 au rang 8, zéro question gagnée perdue, zéro bascule de routage sur les 32 questions de la grille (`evaluation/hybrid_ab.py`) |
| **Index vectoriel pré-calculé + reconstruction auto** | index versionné de 315 Kio (69 passages, 384 dims) signé par schéma + chunker + modèle + `sha256` du PDF ; absent, tronqué ou incompatible → rebâti depuis le PDF. Rechargement 18,2 s, reconstruction 24,4 s — nécessaire, car le disque du Space est déclaré éphémère |
| **Qdrant embarqué** | `QdrantClient(":memory:")` dans le processus : aucun service externe à payer, à surveiller ni à faire vivre. Qdrant Cloud forcé puis tué → la démo continue de répondre |
| **Abstraction fournisseur** | HTTP brut, pas de SDK : `LLM_PROVIDER` et les rôles `generate`/`router`/`evaluate` sont des variables d'environnement, donc changer de modèle ne demande aucun redéploiement de code |
| **Secours entre modèles Groq** | 120 b pour la génération, 20 b pour le routage, le juge et le secours de génération ; un 429 « tokens per day » recopié tel que reçu bascule le rôle sur l'autre modèle au lieu de faire échouer la réponse |
| **Gestion des quotas et des défaillances** | budget applicatif sous le quota gratuit mesuré, délais et tentatives bornés, panne définitive classée comme telle → readiness abaissée, questions refusées **avant** appel payant, bandeau rouge nommant la cause dans la langue du visiteur |
| **Préchargement du modèle d'embedding** | `preload_from_hub` sur les 10 fichiers réellement lus (128,18 Mio) à une revision épinglée : six démarrages consécutifs sans aucune descente de poids, `prepare.vector_store` descendu à 7,2 s |
| **Autonomie du déploiement** | rien dans le chemin de génération ne dépend du poste du propriétaire, d'un orchestrateur local ni d'un cron : une requête anonyme réveille la Space et la sert |
| **Pertinence décidée par un grader, pas par un seuil** | mesure sur 37 questions : top-1 médian 0,684 sur les questions couvertes contre 0,533 hors sujet — les bandes se recouvrent, donc **aucun seuil absolu** ne peut trancher sans faux refus. `SIMILARITY_FLOOR` reste un coupe-circuit anti-bruit et la décision appartient au routeur LLM |

## 📊 Résultats

| Indicateur | Valeur | Nature | Artefact |
| --- | --- | --- | --- |
| Recall@8 (jeu HELDOUT, 15 questions) | **0,933** (14/15) — 0,867 en cosine seule | mesuré | `retrieval_quality.json` |
| MRR | **0,722** — 0,549 en cosine seule | mesuré | `retrieval_quality.json` |
| Rappel FR / EN | FR **1,000** (MRR 0,837) · EN 0,833 (MRR 0,549) | mesuré | `retrieval_quality.json` |
| Robustesse (injection de pannes) | **44/44** | mixte : transport HTTP, processus, système de fichiers et classification réels, texte produit par un bouchon local | `test_faults.json` |
| Interface (vrais backend + frontend) | **19/19** | mesuré, panne 402 rejouée sans appel payant | `ui_gate.json` |
| Validation publique anonyme après redémarrage réel | **15/15** | mesuré en production, six réponses réellement générées | `public_validation_redemarre_9070ac5.json` |
| Alignement des citations | **18/18** (3 campagnes × 6 réponses publiques) | mesuré, re-jeu hors ligne des réponses conservées | `oracle_recheck.json` |
| Génération publique anonyme de non-régression | **1,78 s**, 2 079 caractères, `p. 23` et `p. 27` citées, juge inclus, 0 trace interne | mesuré en production | `public_provider_cause.json` |
| Latence du retrieval | médiane **31,9 ms** (top-8, encodage inclus) ; surcoût du classement fusionné **2,72 ms** | mesuré | `retrieval_quality.json`, `hybrid_ab.json` |
| Capacité quotidienne | **~45 questions/jour** (30-40 avec retries) | **calculé** depuis les plafonds mesurés du palier gratuit, pas une garantie fournisseur | `groq_smoke.json` |
| Démarrage | pipeline prêt **16,3 s**, interface **23,0 s** ; conteneur `RUNNING` à **129,8 s** après redémarrage réel | mesuré | `test_boot.json`, `restart_measured.json` |
| Empreinte | pic RAM 658 MiB (grille) / 840 MiB (avec Gradio), index 315 Kio | mesuré | `test_backend_sim.json` |

**Limites méthodologiques, dites telles quelles.** Le coefficient de fusion α = 0,1 a été choisi en
comparant le rappel du jeu HELDOUT lui-même : pour ce seul réglage, HELDOUT n'est plus un ensemble
totalement indépendant et 0,933 est un optimum vis-à-vis de ce jeu, non une estimation sans biais.
Le jeu TUNED (6 questions de réglage) sert de témoin — son MRR est **inférieur** à celui de HELDOUT,
donc les réglages ne suivent pas les questions d'exemple. Les scores LLM-as-judge sont des
**estimations de modèle**, pas des mesures objectives : une réponse factuellement juste a déjà reçu
fidélité 0,2. Les chiffres 44/44 et 19/19 sont obtenus fournisseur **bouchonné** — les cotes
fournisseur réelles sont validées séparément (`provider_gate.py`, 20/20 sur deux pannes réelles).
Enfin, les mesures locales tournent sous Python 3.14.6 alors que le Space vise 3.11 ; les mêmes
suites sont rejouées contre la Space servie pour compenser cet écart.

## 🚀 Installation locale

```bash
git clone https://github.com/nicolbl95/Enterprise-Copilot && cd Enterprise-Copilot
python -m venv .venv && source .venv/bin/activate      # Windows : .venv\Scripts\activate
pip install -r requirements.txt
export GROQ_API_KEY=…                                      # seul secret requis (palier gratuit)
python app.py                                         # backend fils + attente /ready + Gradio
```

Aucune variable n'est obligatoire pour démarrer sauf la clé du fournisseur retenu.

| Variable | Défaut | Rôle |
| --- | --- | --- |
| `LLM_PROVIDER` | `groq` | fournisseur de toute la chaîne (génération, routage, évaluation) |
| `GROQ_API_KEY` | — | **seul secret requis** en configuration par défaut |
| `GROQ_GENERATION_MODEL` / `GROQ_FALLBACK_MODEL` | `openai/gpt-oss-120b` / `openai/gpt-oss-20b` | modèle primaire et secours gratuit |
| `GROQ_ROUTER_MODEL` / `GROQ_JUDGE_MODEL` | secours gratuit | modèle visé par le routeur / le juge avant bascule |
| `ENABLE_PAID_FALLBACK` | `false` | à `true` seulement Anthropic peut servir de secours — jamais en fonctionnement normal |
| `LLM_READ_TIMEOUT` / `LLM_CONNECT_TIMEOUT` / `LLM_MAX_ATTEMPTS` | `90` / `10` / `2` | délais et tentatives HTTP bornés |
| `LLM_DAILY_REQUEST_LIMIT` / `LLM_DAILY_TOKEN_LIMIT` | `92` / `180000` | budget applicatif, sous le quota gratuit mesuré |
| `VECTOR_INDEX_PATH` / `KNOWLEDGE_SOURCE_DIR` | `knowledge/novatech_index.json` / `interface/assets` | index versionné, dossier des PDF sources |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `110` / `20` | découpage — invalident l'index si modifiés |
| `RETRIEVAL_TOP_K` / `SIMILARITY_FLOOR` | `8` / `0.20` | retrieval ; le plancher est un anti-bruit, pas un juge |
| `MAX_CONCURRENT_RUNS` / `RATE_LIMIT_REQUESTS` / `RATE_LIMIT_WINDOW_S` | `3` / `12` / `60` | concurrence et budget par visiteur |
| `QDRANT_URL` / `QDRANT_PREFER_CLOUD` | — / `false` | Qdrant distant **optionnel**, avec repli embarqué si injoignable |
| `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` | — | télémétrie **optionnelle**, jamais bloquante |
| `BOOT_DEADLINE_S` | `420` | délai maximal de démarrage avant échec annoncé |

## ☁️ Déploiement et résilience

* **Hébergement gratuit** : `sdk: gradio` 6.19.0 sur Hugging Face Spaces, `cpu-basic`
  (2 vCPU / 16 Go / 50 Go **non persistants**), un seul réplica. Pas de `Dockerfile` — le builder
  géré l'ignore ; c'est parce que le disque est éphémère que l'index est versionné dans le dépôt.
* **Préchargement à l'image** : les poids d'embedding (128,18 Mio, revision épinglée) sont écrits au
  build, donc le démarrage ne dépend plus d'une descente réseau. `HF_HUB_OFFLINE` reste
  volontairement désactivé : un préchargement raté redevient un téléchargement, jamais un
  démarrage impossible.
* **Redémarrage après veille** : une requête HTTP anonyme relance le conteneur et le sert, sans
  session ni geste du propriétaire. Les durées de démarrage ci-dessus sont mesurées ; le délai
  *d'enclenchement* après 48 h sans trafic, décidé par la plateforme, n'est **pas mesuré**.
* **Indépendance du poste** : le chemin de génération ne consulte ni le poste du propriétaire, ni un
  ordonnanceur local, ni GitHub Actions — la démonstration répondait seule à un visiteur anonyme,
  automatisation locale désactivée.
* **Aucune dépense récurrente** : `ENABLE_PAID_FALLBACK=false`, 0 appel `api.anthropic.com` dans les
  journaux du conteneur, aucun service vectoriel facturé.
* **Surveillance automatique sans dépense** : `.github/workflows/demo-watch.yml` (cron hebdomadaire,
  ou déclenchement manuel) réveille la Space, pose une question FR et une EN à oracle vérifié sur le
  PDF, classe la famille de panne et publie un rapport — sans clé cliente, sans token, sans sondage
  court. Il ne sert pas à maintenir artificiellement la Space éveillée.
* **Indisponibilités temporaires assumées** : un refus de débit est traité comme provisoire (fenêtre
  et portée lues dans l'en-tête) et la reprise est automatique ; une panne définitive ferme la
  démonstration avec une cause nommée plutôt qu'un « initialisation en cours » mensonger.

## ⚠️ Limites

* **Quotas du palier gratuit** : 100 requêtes et 200 000 tokens par modèle et par jour, fenêtres
  glissantes et partagées avec tout autre usage de la clé ; le modèle léger (routeur + juge +
  secours) est le goulot.
* **Démarrage à froid** : ~16 s avant que le pipeline réponde, plus le temps de reprise laissé à la
  plateforme. Les sessions en cours sont perdues au sommeil du conteneur : la conversation vit dans
  l'historique transmis, pas dans un stockage persistant.
* **1 question anglaise sur 15 reste hors du top-8** : le fait visé n'apparaît qu'au 63ᵉ des 69
  passages. Le document est rédigé en français ; la correction identifiée est un reranker
  multilingue, pas un réglage de seuil.
* **Réponse exacte mais parfois partielle** : sur la question des certifications, une ligne du
  tableau source est restée hors de la réponse — perte à la génération et non au retrieval, vérifiée
  hors ligne. Les scores auto-évalués restent des estimations de modèle.
* **Dépendances externes non garanties** : le retrait de modèles Groq est un fait déjà observé sur le
  catalogue, la création d'une nouvelle Space `cpu-basic` gratuite relève aujourd'hui d'une politique
  Hugging Face mouvante, et GitHub Actions désactive les planifications après 60 jours sans activité
  du dépôt. **Aucune disponibilité permanente n'est revendiquée** : rien ne remplace le maintien des
  services gratuits.
* **Trois campagnes comparatives restent ouvertes** par choix — benchmark réel 120 b / 20 b, grille
  complète des décisions du routeur, relance conversationnelle et isolation des visiteurs. Leur
  exécution consomme le quota journalier partagé avec les visiteurs, et le brief pose que la
  disponibilité du service prime. Le verdict de validation porte donc sur les contrôles fonctionnels
  du service rendu, non sur la supériorité d'un modèle.

## 📁 Preuves

`evaluation/` contient les harnais, les jeux de questions, les oracles PDF lus dans le document
source et les relevés JSON cités plus haut (`metrics/*.json`). Les campagnes y sont étiquetées ligne
par ligne entre **mesuré**, **simulé** et **estimé**.

## 👨‍💻 Auteur

Projet développé par **nicolbl95** —
GitHub : <https://github.com/nicolbl95> ·
Démo : <https://huggingface.co/spaces/nicolbl95/enterprise-knowledge-copilot>

## 📄 Licence

Projet publié à des fins d'apprentissage, de démonstration et de portfolio.
