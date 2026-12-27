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

## 📖 Le projet

Enterprise Knowledge Copilot est un assistant conçu pour faciliter l'accès aux connaissances internes d'une entreprise. Il permet d'interroger une documentation en langage naturel et d'obtenir des réponses accompagnées de références aux pages sources.

Le système repose sur une architecture **RAG (Retrieval-Augmented Generation) multi-agents** : plusieurs agents spécialisés recherchent les informations pertinentes, génèrent une réponse à partir des documents et évaluent sa qualité.

La démonstration utilise la documentation de NovaTech Industries, une entreprise fictive. Elle est disponible en français et en anglais, sans frais d'exploitation aux conditions actuelles.

**🔗 Démo publique — sans compte et sans clé API côté visiteur :** [Accéder à la démonstration](https://huggingface.co/spaces/nicolbl95/enterprise-knowledge-copilot)

## ✨ Fonctionnalités principales

* **Architecture multi-agents** — plusieurs agents spécialisés collaborent pour rechercher, sélectionner, générer et évaluer les réponses.
* **Recherche hybride** — combinaison d'une recherche par similarité de sens et par mots-clés.
* **Citations documentaires** — références aux pages utilisées pour construire la réponse.
* **Interface bilingue FR/EN** — réponses dans la langue choisie, même lorsque le document est rédigé dans une autre langue.
* **Suivi conversationnel** — prise en compte des échanges précédents pour répondre aux questions de suivi.

## 🧠 Architecture technique

```text
Navigateur
   ↓  aucune authentification
Gradio — interface bilingue, verrouillée tant que le pipeline n'est pas prêt
   ↓  requête HTTP interne
FastAPI — backend, processus fils supervisé par app.py
   ↓
LangGraph — coordination de quatre agents
1. Recherche documentaire — Qdrant embarqué, modèle d'embedding BAAI/bge-small-en-v1.5
2. Sélection du contexte  — GPT-OSS 20B vérifie si les passages retrouvés suffisent
3. Génération             — GPT-OSS 120B rédige, GPT-OSS 20B en secours
4. Évaluation             — GPT-OSS 20B estime la qualité, sans bloquer l'affichage
   ↓
Réponse, pages sources, parcours des agents et scores d'évaluation
```

* **Embedding** : représentation numérique d'un texte permettant de comparer son sens avec celui d'autres textes.
* **Base vectorielle** : base de données qui stocke ces représentations pour retrouver rapidement les passages pertinents.
* **Routeur** : agent qui détermine si les documents retrouvés suffisent pour répondre. Sinon, une recherche web peut être proposée ; elle est explicitement distinguée des réponses fondées sur le PDF NovaTech et signalée « non vérifié dans le document ».
* **LLM-as-judge** : utilisation d'un modèle de langage pour estimer la fidélité, la pertinence et la complétude d'une réponse. Il s'agit d'une évaluation par modèle, pas d'une mesure objective.

## 🎯 Choix techniques et fiabilité

| Choix technique | Intérêt |
| --- | --- |
| **Recherche hybride** | Combine le sens des textes et les mots-clés pour améliorer la recherche documentaire, en réutilisant le texte déjà indexé — sans service supplémentaire. |
| **Qdrant embarqué** | Évite la dépendance à un serveur vectoriel externe ; un serveur distant injoignable laisse la démonstration fonctionnelle. |
| **Index pré-calculé** | Les 69 passages documentaires sont déjà indexés (315 Kio versionnés) ; l'index est reconstruit depuis le PDF s'il manque, est tronqué ou périmé, car le disque de la Space n'est pas persistant. |
| **Deux modèles Groq** | Répartissent les tâches et permettent de basculer vers le modèle de secours lorsqu'un modèle devient indisponible ou retiré du catalogue. |
| **Gestion des pannes et des quotas** | Limite les appels, traite un refus de débit comme temporaire, nomme la cause affichée et coupe les questions avant tout appel payant. |
| **Déploiement autonome** | Fonctionne indépendamment de l'ordinateur du développeur : une visite réveille la Space, avec reprise automatique et surveillance hebdomadaire. |

## 📊 Résultats

Le Recall@8 et le MRR évaluent la **recherche documentaire** — la capacité à faire remonter la bonne page — et non l'exactitude globale des réponses.

| Indicateur | Résultat | Signification |
| --- | --- | --- |
| Recall@8 | **93,3 % (14/15)** | La page recherchée figure parmi les huit premiers résultats pour 14 questions sur 15. |
| MRR | **0,722** | Indicateur compris entre 0 et 1, qui récompense les résultats pertinents placés en tête du classement. |
| Tests de robustesse | **44/44** | Tous les scénarios de défaillance testés localement ont réussi. |
| Tests d'interface | **19/19** | Les contrôles de l'interface et de la gestion des erreurs ont réussi. |
| Validation après redémarrage | **15/15** | Tous les contrôles de la campagne publique après redémarrage ont réussi. |
| Alignement des citations | **18/18** | Les références présentes dans les réponses correspondent aux pages affichées comme sources. |
| Temps de réponse | **1,68 s** (dernière mesure versionnée) | Durée d'une génération publique réelle, relevée sur la démonstration en ligne, et non une moyenne. |

Nature des mesures (artefacts `evaluation/metrics/`) : Recall@8, MRR, robustesse et tests d'interface viennent de **tests locaux**, avec fournisseur simulé pour les défaillances injectées ; validation après redémarrage, alignement des citations et temps de réponse sont **relevés sur la démonstration publique**.

Le réglage de la recherche hybride a été optimisé sur ces 15 questions. Les résultats décrivent donc les performances sur ce jeu d'évaluation et ne constituent pas une mesure indépendante de la capacité à répondre à de nouvelles questions. L'alignement des citations confirme que les pages citées figurent parmi les sources affichées ; il ne prouve pas l'exactitude factuelle de chaque affirmation.

## 🚀 Installation locale

```bash
git clone https://github.com/nicolbl95/Enterprise-Copilot && cd Enterprise-Copilot
pip install -r requirements.txt
export GROQ_API_KEY=…            # seul secret requis (palier gratuit)
python app.py
```

Sous Windows PowerShell, remplacez `export` par `$env:GROQ_API_KEY="…"`.

| Variable | Défaut | Rôle |
| --- | --- | --- |
| `GROQ_API_KEY` | — | accès du fournisseur utilisé par toute la chaîne |
| `GROQ_GENERATION_MODEL` / `GROQ_FALLBACK_MODEL` | `openai/gpt-oss-120b` / `openai/gpt-oss-20b` | modèle primaire et modèle de secours |
| `LLM_DAILY_REQUEST_LIMIT` / `LLM_DAILY_TOKEN_LIMIT` | `92` / `180000` | budget applicatif, sous le quota du fournisseur |
| `MAX_CONCURRENT_RUNS` / `RATE_LIMIT_REQUESTS` | `3` / `12` | questions simultanées et budget par visiteur |

## ⚠️ Limites

* **Quotas gratuits** : 100 requêtes et 200 000 tokens par modèle et par jour, en fenêtres glissantes partagées avec tout autre usage de la clé. Capacité estimée à **environ 30 à 45 questions par jour**, selon la consommation des différents agents — le modèle léger reste le goulot.
* **Démarrage à froid** : après une période d'inactivité, le premier visiteur peut devoir patienter. Un **redémarrage complet** mesuré a rendu le pipeline opérationnel en **~130 s**, la première question posée ensuite ayant répondu en **16,2 s** contre 1,2 à 1,7 s pour les suivantes. Une simple **reprise après veille** n'a pas été chronométrée séparément, et le délai que la plateforme laisse avant d'enclencher cette reprise n'est pas mesuré.
* **Dépendances externes** : la disponibilité dépend du maintien des offres gratuites de Groq et Hugging Face, et la surveillance GitHub Actions se désactive après 60 jours sans activité. **Aucune disponibilité permanente n'est garantie.**
* **Recherche documentaire** : un seul PDF, rédigé en français ; certaines questions en anglais restent plus difficiles à traiter et l'une d'elles demeure hors du top-8.
* **Évaluations complémentaires** : comparaison approfondie des deux modèles, validation complète des décisions du routeur et du suivi conversationnel public restent à réaliser.

## 👨‍💻 Auteur

**nicolbl95** — GitHub : <https://github.com/nicolbl95>

## 📄 Licence

Projet publié à des fins d'apprentissage, de démonstration et de portfolio.
