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

> **Démo publique — sans compte et sans clé API côté visiteur :** <https://huggingface.co/spaces/nicolbl95/enterprise-knowledge-copilot>

## 📖 Le projet

Un assistant qui répond aux questions sur une **documentation d'entreprise** en citant la page source : retrouver un fait dans un manuel de 28 pages sans le parcourir. Le corpus de démonstration est le PDF d'une entreprise fictive, NovaTech Industries.

Le principe est le **RAG** (*retrieval-augmented generation*) : on recherche d'abord dans les documents, puis on génère à partir de leur contenu. Ouvrez le lien et posez une question, en français ou en anglais : la réponse arrive avec sa page. Coût d'exploitation **0 €**, hébergement et modèles sur paliers gratuits.

## ✨ Fonctionnalités différenciantes

* **Architecture multi-agents** — des agents spécialisés collaborent : rechercher, trier, générer, évaluer.
* **Recherche hybride** — un même classement combine similarité de sens et mots-clés.
* **Citations paginées** — la réponse nomme sa source (`NovaTech.pdf — p. 23`), sans citer les pages non lues.
* **Bilingue FR / EN** — la langue choisie s'impose, même si le document est français.
* **Suivi conversationnel** — l'historique appartient à chaque visiteur, sans mémoire partagée.

## 🧠 Architecture technique

```text
Navigateur
   ↓  aucune authentification
Gradio — interface bilingue, verrouillée tant que le pipeline n'est pas prêt
   ↓  HTTP interne
FastAPI — backend, processus fils surveillé par app.py
   ↓
LangGraph — le graphe orchestre quatre étapes
1. retrieve   Qdrant embarqué + embeddings BAAI/bge-small-en-v1.5
2. grade      routeur openai/gpt-oss-20b : le contexte suffit-il ? → generate | web_search
3. generate   openai/gpt-oss-120b, secours openai/gpt-oss-20b
4. evaluate   LLM-as-judge openai/gpt-oss-20b — jamais bloquant
   ↓
Réponse + page source + parcours des agents + scores
```

Un **embedding** est la représentation numérique d'un texte : deux passages de même sens ont des vecteurs proches. **Qdrant** héberge la **base vectorielle** qui les stocke. Le **routeur** (étape 2) juge les documents retrouvés suffisants ou non ; sinon, repli web étiqueté « non vérifié dans le PDF ». Le **LLM-as-judge** (étape 4) estime fidélité, pertinence, complétude — évaluation de modèle, pas mesure.

## 🎯 Choix techniques et fiabilité

| Choix | Ce qu'il apporte |
| --- | --- |
| **Fusion sens + mots-clés** (poids 0,1) | le vocabulaire exact d'un tableau — nom de certification, effectif — remonte même quand le sens reste vague ; calcul sur le texte déjà indexé, ni modèle ni service ajouté |
| **Base vectorielle embarquée** | Qdrant tourne dans le processus : rien à payer ni à faire vivre ; un Qdrant distant injoignable ne casse pas la démo |
| **Index pré-calculé, reconstruction auto** | versionné et signé (315 Kio, 69 passages) ; absent, tronqué ou périmé, il est rebâti depuis le PDF — le disque de la Space est éphémère |
| **Deux modèles Groq avec secours** | 120 B pour rédiger, 20 B pour router, juger et remplacer ; modèle plafonné ou retiré → le rôle bascule au lieu d'échouer. HTTP brut : fournisseur interchangeable |
| **Pannes et quotas nommés** | tentatives bornées, budget sous le quota, débit refusé traité comme provisoire ; panne définitive → questions coupées **avant** appel payant, cause traduite |
| **Déploiement autonome** | ni poste ni ordonnanceur dans la chaîne de réponse : une requête anonyme réveille la Space et la sert ; un workflow hebdomadaire la sonde sans token |

## 📊 Résultats

Recall@8 et MRR mesurent la **recherche documentaire** — faire remonter la bonne page — pas l'exactitude du chatbot.

| Indicateur | Résultat | Signification | Nature |
| --- | --- | --- | --- |
| Recall@8 | **93,3 %** (14/15) | la page attendue figure parmi les huit premiers résultats | mesuré hors ligne, 15 questions de réserve |
| MRR | **0,722** | rang du premier résultat pertinent, ramené entre 0 et 1 | mesuré, même jeu |
| Tests de robustesse | **44/44** | chaque défaillance injectée est traversée sans régression | mesuré en local, pannes injectées |
| Contrôles d'interface | **19/19** | bandeaux traduits, causes distinctes, verrou d'envoi | mesuré en local, backend réel |
| Validation après redémarrage | **15/15** | un visiteur anonyme passe tous les contrôles sur la Space redémarrée | mesuré en production |
| Alignement des citations | **18/18** | les pages citées correspondent aux sources affichées | mesuré, 18 réponses publiques |
| Temps de réponse | **1,68 s** | une génération publique ponctuelle — pas une moyenne | mesuré en production |

**Réglage déclaré.** Le poids de la fusion a été réglé sur ce jeu : 93,3 % y est un optimum, pas une estimation sans biais. Les scores du juge restent faillibles.

## 🚀 Installation locale

```bash
git clone https://github.com/nicolbl95/Enterprise-Copilot && cd Enterprise-Copilot
pip install -r requirements.txt
export GROQ_API_KEY=…            # seul secret requis (palier gratuit)
python app.py
```

| Variable | Défaut | Rôle |
| --- | --- | --- |
| `GROQ_API_KEY` | — | accès du fournisseur utilisé par toute la chaîne |
| `GROQ_GENERATION_MODEL` / `GROQ_FALLBACK_MODEL` | `openai/gpt-oss-120b` / `openai/gpt-oss-20b` | modèle primaire et modèle de secours |
| `LLM_DAILY_REQUEST_LIMIT` / `LLM_DAILY_TOKEN_LIMIT` | `92` / `180000` | budget applicatif, sous le quota du fournisseur |
| `MAX_CONCURRENT_RUNS` / `RATE_LIMIT_REQUESTS` | `3` / `12` | questions simultanées et budget par visiteur |

Options avancées (fournisseur, Qdrant distant, Langfuse, découpage, secours payant) : `core/llm.py`, `core/vector_store.py`, `api/routes/chat.py` ; artefacts : `evaluation/README.md`.

## ⚠️ Limites

* **Quotas gratuits** : 100 requêtes et 200 000 tokens par modèle et par jour, en fenêtres glissantes partagées avec tout autre usage de la clé ; le modèle léger — routeur, juge, secours — est le goulot : **~45 questions par jour** calculées.
* **Reprise après veille** : le premier visiteur relance le conteneur puis attend ~16 s ; le délai d'enclenchement côté plateforme n'est pas mesuré.
* **Fournisseurs externes** : modèles déjà retirés chez Groq, palier gratuit Hugging Face à politique mouvante, workflows GitHub Actions coupés après 60 jours sans activité — **aucune disponibilité permanente n'est revendiquée**.
* **Recherche documentaire** : une question sur 15 — anglaise — reste hors du top-8 ; le corpus est un PDF unique, rédigé en français.
* **Validations ouvertes** : benchmark des deux modèles, grille des décisions du routeur, relance conversationnelle publique — les jouer brûle le quota des visiteurs ; le verdict porte sur les contrôles rendus, non sur la supériorité d'un modèle.

## 👨‍💻 Auteur

**nicolbl95** — GitHub : <https://github.com/nicolbl95> · Démo : <https://huggingface.co/spaces/nicolbl95/enterprise-knowledge-copilot>

## 📄 Licence

Projet publié à des fins d'apprentissage, de démonstration et de portfolio.
