# Mesures de la démonstration

Ce dossier contient le code de mesure **et** les résultats bruts (fichiers JSON) sur
lesquels le `README.md` racine appuie ses affirmations. Rien ici n'est décoratif : chaque
chiffre cité dans la documentation provient d'un fichier de `metrics/`.

## Principes de méthode

1. **Un oracle est vérifié avant d'être utilisé.** `questions.py` extrait le texte du
   `NovaTech.pdf` et refuse toute regex qui ne tombe pas dans le document. Une question
   dont le fait n'existe pas est écartée de la mesure, pas "arrangée".
2. **Deux jeux de questions séparés.** `TUNED` = questions ayant servi à régler
   `chunk_size_words`, `overlap_words`, `top_k` et le `SIMILARITY_FLOOR` (donc biaisées).
   `HELDOUT` = 15 questions inédites, 9 françaises et 6 anglaises, jamais utilisées pour le
   réglage. Le verdict de qualité ne porte que sur `HELDOUT`.
3. **Jamais de réglage sur l'échantillon évalué.** Le contrôle de surapprentissage est
   écrit dans le code (`overfit_check`), pas dans un commentaire.
4. **Un script ne touche jamais l'index versionné.** Les mesures d'écriture utilisent une
   copie sous `metrics/_quality_index.json`, supprimée à la fin.

## Reproduire

Depuis la racine du dépôt, avec un interprète qui contient les dépendances du backend
(`qdrant_client`, `sentence-transformers`, `fastapi`, `anthropic`, et `gradio` pour
`boot.py`) :

```bash
venv/Scripts/python.exe evaluation/build_index.py        # (ré)indexe et affiche la signature
venv/Scripts/python.exe evaluation/retrieval_report.py   # recall@k, MRR, redondance, latence
venv/Scripts/python.exe evaluation/score_bands.py        # répartition des scores cosine (justifie le floor)
venv/Scripts/python.exe evaluation/grader_decisions.py   # décisions OUI/NON du routeur
venv/Scripts/python.exe evaluation/compare_encoders.py   # benchmark des modèles d'embedding
venv/Scripts/python.exe evaluation/boot.py               # vrai app.py : Gradio + backend + ready
venv/Scripts/python.exe evaluation/provider_gate.py      # verrou du pipeline sur panne fournisseur
venv/Scripts/python.exe evaluation/ui_gate.py            # callbacks de l'UI contre un vrai backend (langue, verrou, non-divulgation)
venv/Scripts/python.exe evaluation/harness.py all        # injection de pannes (phase A `inprocess`, phase B `servers`)
venv/Scripts/python.exe evaluation/backend_grid.py       # grille HTTP avec fournisseur bouchonné
venv/Scripts/python.exe evaluation/real_grid.py          # grille HTTP avec appels Claude réels
venv/Scripts/python.exe evaluation/autonomy.py           # démarrage à froid, rebuild, concurrence
venv/Scripts/python.exe evaluation/credit_probe.py       # état du compte Anthropic (sans clé en clair)
venv/Scripts/python.exe evaluation/public_probe.py after  # contrôles anonymes sur la Space déployée
```

`public_probe.py` est le seul script à viser la production : il n'utilise ni port local, ni
token, ni session — exactement ce que voit un visiteur en navigation privée. Le nom du fichier
d'artefact porte l'argument (`metrics/public_validation_<campagne>.json`), ce qui permet de
garder la trace de la campagne « avant » et de la campagne « après » sans se recouvrir.
Il commence par **prouver la révision qu'il teste** : sha lu sur `/api/spaces/…` puis marqueurs
de la correction recherchés dans `interface/gradio_app.py` tel que le Space le sert en
`raw/main`. Sans ces deux lignes, un verdict public pourrait avoir été obtenu sur un cache.

Aucun harnais n'exige le chemin du venv : il lit `TEST_PYTHON` pour l'interprète utilisé pour
**lancer** le backend, et défaut à `sys.executable`. Les ports sont alloués dynamiquement
(`netkit.free_port()`) ; `netkit.require_free()` fait échouer le test plutôt que de mesurer un
backend étranger si un port est déjà pris.

Chaque script écrit son JSON dans `metrics/` et imprime la même synthèse. `retrieval_report.py`
a besoin du modèle `BAAI/bge-small-en-v1.5` en cache (`HF_HOME`) ; il ne fait **aucun** appel
payant, seule la recherche vectorielle est mesurée.

## Contenu de `metrics/`

| Fichier | Ce qui est mesuré | Nature |
|---|---|---|
| `retrieval_quality.json` | recall@8, recall@1, MRR, justesse de la page citée, pages uniques, paires redondantes, tokens de contexte, latence de recherche, par langue, + contrôle de surapprentissage | mesuré |
| `score_bands.json` | scores cosine top-1/top-8 pour questions couvertes / hors sujet / hors document | mesuré |
| `grader_decisions.json` | décision du routeur LLM pour chaque question | mesuré |
| `ab_chunking*.json` | comparatif A/B des fenêtres de chunks | mesuré |
| `ab_models.json` | comparatif des encodeurs (recall, MRR, taille, temps de chargement) | mesuré |
| `test_backend_sim.json` | concurrence, limiteur, isolation, non-divulgation | **simulé** (fournisseur bouchonné, voir la note ci-dessous) |
| `real_grid.json` | grille fonctionnelle HTTP avec appels Claude réels (latences, tokens, RAM) | mesuré, local |
| `real_provider_partial.json` | 5 questions réellement générées par Claude (2026-12-24 17:52, latences 7,0–10,0 s, sources paginées, auto-évaluation) et 6 lignes en HTTP 500 qui ont révélé le bug de classification des erreurs enveloppées | mesuré, local, **partiel** (crédits coupés en cours de grille) |
| `public_validation_<campagne>.json` | contrôles anonymes sur la Space déployée, via Gradio (aucun token) ; `before_deploy` consigne la panne d'origine reproduite sur le sha `81a9a5cf`, `after_deploy`/`final`/`restart` le comportement corrigé (shas `21292739`, `28bd7a89`), `deployed_9f2cdf` et `restart_9f2cdf` la campagne à 14 contrôles sur la révision courante, avant puis après un redémarrage réel de la Space, et `sync_2a58eb4` la confirmation rejouée sur la révision en ligne | mesuré, **production** |
| `ui_gate.json` | callbacks de l'interface contre un vrai backend : bannière traduite **par le clic sur le bouton de langue** (et pas seulement par `status_line`), envoi verrouillé, aucune réponse inventée | mesuré sur panne **réelle** |
| `test_boot.json` | `app.py` réel : Gradio public, backend supervisé, `/ready`, relance du backend | mesuré, local |
| `test_faults.json` | injection de pannes in-processus et serveur | mixte, étiqueté ligne par ligne |
| `test_autonomy.json` | démarrage à froid, rebuild, index corrompu, double lecture, empreinte disque | mesuré, local |
| `test_provider_gate.json` | verrouillage du pipeline sur panne définitive du fournisseur | mesuré sur panne **réelle** |
| `deps_report.json` | présence/version/chargement de chaque dépendance | mesuré |

## Pourquoi certaines lignes sont « simulées »

Le compte Anthropic utilisé par l'environnement de développement a ses **crédits épuisés**
(mesuré par `credit_probe.py` : HTTP 400 `Your credit balance is too low`). Sans réponse du
fournisseur, `/ready` reste à 503 et les garanties de concurrence, de limite de fréquence ou
de tolérance Langfuse ne peuvent plus être exercées. Ces lignes-là sont donc obtenues avec
`evaluation/llm_stub.py`, un serveur HTTP local qui imite l'API Anthropic — uniquement dans les
scripts de test, jamais dans la Space.

Elles prouvent l'**orchestration** (retrieval réelle, sources réelles, HTTP réelle), pas la
**qualité du texte**. Toute affirmation de qualité factuelle vient des lignes réellement
générées par Claude, ou de la validation publique.
