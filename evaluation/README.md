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
5. **Toute mesure dit sur quel code elle a été prise.** `provenance.py` consigne la revision,
   l'**état réel de l'arbre** (`propre` / `arbre modifie` + quels fichiers pilotes diffèrent de
   `HEAD`), l'horodatage UTC, l'interpréteur et le nombre d'appels fournisseur consommés. Un
   artefact partiel ou un dry-run s'écrit dans son propre fichier : il ne peut pas effacer la
   mesure complète qu'il remplace.

## Reproduire

Depuis la racine du dépôt, avec un interprète qui contient les dépendances du backend
(`qdrant_client`, `sentence-transformers`, `fastapi`, `httpx`, et `gradio` pour
`boot.py`) :

```bash
venv/Scripts/python.exe evaluation/build_index.py        # (ré)indexe et affiche la signature
venv/Scripts/python.exe evaluation/retrieval_report.py   # recall@k, MRR, redondance, latence
venv/Scripts/python.exe evaluation/score_bands.py        # répartition des scores cosine (justifie le floor)
venv/Scripts/python.exe evaluation/grader_decisions.py --dry-run   # contexte du routeur, 0 appel → grader_decisions_dryrun.json
venv/Scripts/python.exe evaluation/grader_decisions.py             # décisions OUI/NON réelles (1 appel/question) ; course coupée → grader_decisions_partial.json
venv/Scripts/python.exe evaluation/compare_encoders.py   # benchmark des modèles d'embedding
venv/Scripts/python.exe evaluation/boot.py               # vrai app.py : Gradio + backend + ready
venv/Scripts/python.exe evaluation/provider_gate.py      # verrou du pipeline sur panne fournisseur
venv/Scripts/python.exe evaluation/ui_gate.py            # callbacks de l'UI contre un vrai backend (langue, verrou, non-divulgation)
venv/Scripts/python.exe evaluation/harness.py all        # injection de pannes (phase A `inprocess`, phase B `servers`)
venv/Scripts/python.exe evaluation/backend_grid.py       # grille HTTP avec fournisseur bouchonné
venv/Scripts/python.exe evaluation/groq_benchmark.py     # qualité réelle des deux modèles Groq gratuits
venv/Scripts/python.exe evaluation/real_grid.py          # [phase 0] grille HTTP avec appels Claude réels
venv/Scripts/python.exe evaluation/autonomy.py           # démarrage à froid, rebuild, concurrence
venv/Scripts/python.exe evaluation/deps_report.py        # dépendances réellement importables + forme des secrets
venv/Scripts/python.exe evaluation/public_cause.py       # 1 question publique anonyme : la cause affichée est-elle la cause réelle ?
venv/Scripts/python.exe evaluation/answer_audit.py       # 0 appel : la réponse publique est-elle justifiée par le PDF, ligne par ligne ?
venv/Scripts/python.exe evaluation/answer_audit.py --public evaluation/metrics/public_validation_<campagne>.json --case "certif FR"
                                                          # 0 appel : réaudit d'une réponse déjà capturée par la campagne publique
venv/Scripts/python.exe evaluation/oracle_recheck.py     # 0 appel : re-joue les oracles et l'alignement des citations sur les trois dernières campagnes
venv/Scripts/python.exe evaluation/context_probe.py      # 0 appel : le fait omis était-il présenté au générateur ? (retrieval ou génération)
venv/Scripts/python.exe evaluation/credit_probe.py       # [phase 0] état du compte Anthropic (sans clé en clair)
venv/Scripts/python.exe evaluation/public_probe.py after  # contrôles anonymes sur la Space déployée
venv/Scripts/python.exe evaluation/ready_probe.py        # 0 question posée : le voyant public, sans toucher le quota
venv/Scripts/python.exe evaluation/provider_secours.py --local
                                                          # campagne 4, hors conteneur : la même panne injectée, avec les lignes de journal que le visiteur ne voit pas
venv/Scripts/python.exe evaluation/public_followup.py suivi
                                                          # 3 questions publiques : relance sans nommer le sujet, puis second visiteur (isolation)
venv/Scripts/python.exe evaluation/provider_secours.py   # campagne 4, en production : variable du Space faux, question anonyme, restauration vérifiée
venv/Scripts/python.exe evaluation/disponibilite.py       # 0 appel : matrice des 18 situations de reprise, ancre relue dans chaque artefact
gh workflow run demo-watch.yml                           # la même veille, depuis un runner GitHub (aucun secret côté client)
```

`groq_benchmark.py` et `watchdog.py` sont les deux seuls harnais, avec `public_probe.py`, à
consommer ou à toucher le fournisseur **réel**. `ready_probe.py` aussi sonde l'espace public, mais
**sans jamais poser de question** : son artefact porte `questions posées: 0` et
`provider_calls: 0`, ce qui est la seule façon de vérifier un voyant de production sans entamer le
quota réservé à la validation finale. Le quota gratuit est de 100 requêtes par jour
et **par modèle**, avec des remises à zéro glissantes (mesuré le 2026-12-25) : une campagne de
mesure se planifie donc, et s'arrête quand le fournisseur dit non — jamais en réessayant plus
fort.

`public_probe.py` est le seul script à viser la production : il n'utilise ni port local, ni
token, ni session — exactement ce que voit un visiteur en navigation privée. Le nom du fichier
d'artefact porte l'argument (`metrics/public_validation_<campagne>.json`), ce qui permet de
garder la trace de la campagne « avant » et de la campagne « après » sans se recouvrir.
Il commence par **prouver la révision qu'il teste** : sha lu sur `/api/spaces/…` puis marqueurs
de la correction recherchés dans `interface/gradio_app.py` tel que le Space le sert en
`raw/main`. Sans ces deux lignes, un verdict public pourrait avoir été obtenu sur un cache.

Il **s'arrête** dès qu'un bandeau porte une cause qui ne se règle pas en réessayant (`cle_absente`,
`cle_invalide`, `facturation`, `quota_journalier`, `modele_absent`) : poursuivre consommerait le
quota du jour pour la même réponse bloquée. Le rapport écrit alors `"campagne": "interrompue"` avec
`questions_posees`, `causes_par_question` et la provenance, et il est réécrit **après chaque
question** pour qu'un crash ne perde pas ce qui a déjà été mesuré. Le classificateur de panne est
unique (`public_probe.SYMPTOMS`) : `watchdog.py` réutilise `probe.symptom_of`, sinon la veille et la
campagne pourraient nommer deux causes differentes pour le meme bandeau.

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
| `retrieval_quality.json` | recall@8, recall@1, MRR, justesse de la page citée, pages uniques, paires redondantes, tokens de contexte, latence de recherche, par langue, + contrôle de surapprentissage ; la version courante est émise **avec la fusion α=0,1 adoptée**, `index.retrieval` rappelle le mode mesuré | mesuré |
| `score_bands.json` | scores cosine top-1/top-8 pour questions couvertes / hors sujet / hors document, + `retrieval` (mode réellement exécuté) et provenance `provider_calls: 0` | mesuré, hors ligne — réémis 2026-12-25 **avec la fusion α=0,1** (37 questions : médianes 0,684 ON / 0,533 OFF / 0,689 ABSENT) |
| `grader_decisions.json` | décision OUI/NON réellement obtenue du routeur pour les 23 questions (12 ON / 6 OFF / 5 ABSENT) | mesuré — **routeur Claude, phase 0** ; conservé tel quel, le script n'écrit plus dans ce fichier une course incomplète ni un dry-run |
| `grader_decisions_partial.json` | trace réelle de la tentative Groq : 1 appel, HTTP 429 `tokens per day` sur `openai/gpt-oss-20b` (« Used 198 976, Requested 1 648, try again in 4m29s »), `complete: false` | mesuré, **Groq réel** — preuve du blocage, pas une grille exploitable |
| `grader_decisions_dryrun.json` | côté retrieval des 23 questions : sources retenues, `prompt_chars`, top-1, avec `dry_run: true`, `real_provider_calls: 0`, `complete: false` | mesuré, **hors ligne** — établit que le contexte n'est jamais vide (23/23 × 8 sources) et que le top-1 ne sépare pas les familles (ABSENT 0,7068 > 9 questions ON sur 12) ; **ne contient aucune décision du routeur**, la colonne `routed` n'y étant que le reflet du contexte exploitable |
| `ab_chunking*.json` | comparatif A/B des fenêtres de chunks | mesuré |
| `ab_models.json` | comparatif des encodeurs (recall, MRR, taille, temps de chargement) | mesuré |
| `hybrid_ab.json` | rang du fait attendu selon 11 valeurs d'`RETRIEVAL_HYBRID_ALPHA` + fusion RRF, **classé par `core.vector_store.search()` elle-même** (pas une implémentation parallèle), rappel TUNED/HELDOUT, questions gagnées/perdues, latence de recherche, mémoire du cache lexical (object walk + tracemalloc + relevé RAM, stabilité selon α), diff du contexte assemblé et de la route entre α=0 et α adopté sur 32 questions, provenance avec `provider_calls: 0` | mesuré, **hors ligne** (0 appel fournisseur) |
| `test_backend_sim.json` | concurrence, limiteur, isolation, non-divulgation | **simulé** (fournisseur bouchonné, voir la note ci-dessous) |
| `real_grid.json` | [phase 0] grille fonctionnelle HTTP avec appels Claude réels (latences, tokens, RAM) — conservée comme trace, plus aucune ligne de cette époque ne prouve le comportement Groq | mesuré, local, **hérité** |
| `real_provider_partial.json` | [phase 0] 5 questions réellement générées par Claude (2026-12-24 17:52, latences 7,0–10,0 s, sources paginées, auto-évaluation) et 6 lignes en HTTP 500 qui ont révélé le bug de classification des erreurs enveloppées | mesuré, local, **partiel**, hérité |
| `groq_benchmark.json` | qualité réelle des deux modèles gratuits (`openai/gpt-oss-120b` vs `20b`) : exactitude factuelle face au PDF, justesse des citations, fidélité au contexte, FR/EN, sortie structurée valide, latence, tokens consommés, aveu d'absence | **pas encore émis** — le harnais `groq_benchmark.py` est prêt (reprise `--resume`, arrêt sur 429 réel, couverture consignée) mais ~78 appels réels sont attendus après la remise à zéro glissante ; une tentative a été coupée en cours par le quota (trace `logs/groq_benchmark.log`) |
| `watchdog_<date>.json` | ce que la veille hebdomadaire GitHub Actions voit réellement : révision servie, reprise de veille, contrat Gradio public, deux questions (une par langue) avec fait vérifié, voyant public | mesuré, **production**, `provider_calls: 0` côté sonde — deux campagnes : `2026-12-25` à **4/6**, parce que la Space n'avait **pas** sa clé (refus 0,5 s, cause nommée en FR comme en EN) — c'est cette veille qui a révélé l'absence de secret ; `2026-12-26` à **6/6 en 10,1 s** depuis un runner (révision `9070ac5`, FR 3,8 s et EN 1,9 s réellement générés, faits vérifiés, 0 trace interne, voyant nominal) |
| `restart_measured.json` | redémarrage **réel** du conteneur déclenché par `POST /api/spaces/…/restart` (token lu du trousseau git, jamais affiché), puis chronométrage anonyme des trois instants distincts : `stage=RUNNING`, page HTTP 200, voyant « Pipeline opérationnel » | mesuré, **production** — 2026-12-26 sur `9070ac5` : RUNNING à **129,8 s**, voyant à **132,5 s** ; la page publique répond HTTP 200 dès 0,5 s, ce qui **ne prouve rien** (le Hub sert sa propre page « build en cours ») — seul le voyant fait foi ; 0 appel fournisseur pendant l'attente |
| `oracle_recheck.json` | re-jeu **hors ligne** des oracles de fait et de l'alignement des citations sur les réponses intégrales conservées par les trois dernières campagnes, avec la typographie normalisée | mesuré, **hors ligne** (0 appel) — **18/18 réponses : le fait attendu est présent, la page est citée en ligne, et le pied de page n'affiche aucune page surabondante**. Consigne aussi une correction de mesure : les oracles exigeaient une graphie précise (« AES-256 », « 36 mois … 28 % ») alors que le générateur écrit parfois « AES‑256 » avec un trait d'union insécable et « p. 23 » avec une espace fine (U+202F) — six réponses justes passaient pour six faits manqués |
| `quota_gate.json` | quota **relu sur les en-têtes `x-ratelimit-*` réellement renvoyés par le fournisseur** (un appel minimal par modèle), avec le conflit de mesure consigné tel quel : en-tête « reprise dans 24 h » contre phrase du corps « try again in 14 m 24 s » | mesuré, **Groq réel**, 2026-12-26 — `openai/gpt-oss-120b` 10/100 requêtes restantes, `openai/gpt-oss-20b` **0/100** : c'est ce relevé qui **reporté** les campagnes 4 à 6, le modèle de secours étant aussi le modèle du routeur et du juge. La **relecture 76 min plus tard** tranche le conflit dans le sens du report : 20b toujours à **0/100** et en-tête toujours à 24 h — la phrase « 14 m 24 s » ne prédisait donc pas la reprise, et seule une requête réussissante vaudra preuve |
| `degraded_light_model.json` | une question anonyme réellement posée **pendant** que `openai/gpt-oss-20b` est à 0 requête : délai, réponses, pages citées en ligne et affichées, symptôme de panne, fuite interne | mesuré, **production** — 2026-12-26, **2,5 s, 1 183 caractères, page 8 citée en ligne et en pied, 0 trace interne, aucun symptôme de panne** : le routeur et le juge sont en retrait silencieusement, la génération sur `openai/gpt-oss-120b` porte la réponse. Le modèle leger épuisé **ne rend pas** la démonstration muette |
| `provider_secours_production.json` | la panne injectée en production : `GROQ_GENERATION_MODEL` déclaré sur un identifiant que le fournisseur ne connait pas, **une** question anonyme, journaux du conteneur, puis suppression de la variable et re-vérification | mesuré, **production** — la première tentative est **invalide et le reste écrit** : deux bugs du harnais, pas de l'application. (1) l'attente était conditionnée à `runtime.stage`, revenu `RUNNING` en 1,7 s alors que le conteneur servi datait encore de l'ancienne configuration — la « panne » n'a donc jamais été interrogée ; (2) le nom des variables était lu comme une liste de dictionnaires alors que l'API rend une liste de chaînes, donc `[]` : la suppression artisanale a rendu HTTP 200 en **laissant la variable en place**. Depuis : appels `huggingface_hub` officiels, attente conditionnée au **voyant lu par un visiteur**, restauration revérifiée. Constat utile malgré l'invalidité : l'échec vu en ligne (131 caractères, 0,5 s) n'était pas le secours qui manque mais **l'épuisement RPD du modèle de secours** — la preuve du mécanisme a été obtenue chez le fournisseur réel (`provider_secours_local.json`, à réémettre dans la fenêtre suivante) |
| `space_sync.json` | identité GitHub ↔ Space **prouvée par les hashes des blobs** : le fichier d'arborescence rendu par l'API publique du Hub pour la révision servie est comparé à `git ls-tree main`, séparément pour les chemins qui s'exécutent (`core/`, `api/`, `agents/`, `app.py`, `requirements.txt`, `interface/`, `knowledge/`, `.github/`, `config/`) et pour le reste | mesuré, **production**, `provider_calls: 0` — 2026-12-26/27 : la poussée de synchronisation porte l'arbre exact de `main` (commit `git commit-tree`, **jamais** de force-push), **18 fichiers d'exécution identiques et 0 écart documentaire** sur la révision de clôture (`github_main` `d41b069` ↔ Space servie `40a54e4`) ; quatre transitions mesurées entre le `git push` et le voyant nominal relu par un visiteur — **83,8 s**, **84,1 s**, **217,1 s** (relevé retardé par une panne DNS locale, consignée) et **119,8 s**. Les horodatages du Hub donnent la durée côté service, indépendante de l'observateur : conteneur démarré **7 s** après la poussée, `Application startup complete` à **73 s**, voyant nominal relu à **118,9 s** — `stage=RUNNING` seul ne dirait rien |
| `disponibilite.json` | les **18 situations de reprise** du brief et les **7 dépendances exclues**, chacune rattache à l'artefact qui la prouve : `disponibilite.py` relit le fichier, retrouve **l'ancre exacte** du contrôle et son **état d'enregistrement** (passé/échoué), et remonte `lacunes` si l'ancre manque ou si le contrôle n'est pas favorable | mesuré, **hors ligne** (0 appel) — 2026-12-26 : **9 situations mesurées en production, 5 sur bouchon local, 1 en uvicorn réel, 2 raisonnées, 1 non encore émise** ; le statut est explicite parce qu'« une mesure sur bouchon prouve le mécanisme de secours, pas la disponibilité du fournisseur ». Deux lacunes y sont consignées plutôt que gommées : la veille de **48 h** n'est pas rejouée (seule la reprise courte l'est), et `agents/evaluator.py` importe encore l'SDK Anthropic — l'absence d'appel vient de ce qu'aucune route ne l'appelle, vérifié par grep et non par un test |
| `public_followup_<etiquette>.json` | deux critères du BLOC 7 que les 15 contrôles publics ne couvrent pas : une **relance qui ne nomme plus le sujet** (« Reprends uniquement celles… », la réponse doit pourtant porter les certifications) et un **second visiteur** qui demande ce qu'il vient de demander (rien de la conversation d'avant ne doit lui revenir) | **pas encore émis** — le harnais est prêt (`public_followup.py`, 3 générations), mais 120b ne comptait que 10 requêtes au dernier relevé et la validation publique finale doit garder sa réserve |
| `embed_preload.json` | le préchargement officiel des poids d'embedding (`preload_from_hub`) : liste déclarée confrontée au Hub fichier par fichier, cache neuf reconstitué chargé **sockets coupés**, cache amputé d'un fichier en sous-dossier, cache vide avec `HF_HUB_OFFLINE=1`, puis journaux du conteneur servi relus après reconstruction d'image **et** après redémarrage | mesuré, **local + production**, `provider_calls: 0` — sentence-transformers ne parle qu'au disque, la campagne ne consomme donc aucun quota. 2026-12-26 : **suffisance** — chargement par le chemin de production en 15,9 s, dimension 384, **0 tentative réseau**, 134 411 157 octets (128,18 MiB) reposés ; **minimalité** prouvée en négatif — `TypeError: Pooling.__init__() missing 1 required positional argument: 'embedding_dimension'` dès que `1_Pooling/config.json` est retiré ; **cache vide + `HF_HUB_OFFLINE=1` = `OSError`**, d'où le flag laissé **désactivé** (un préchargement raté redevient un téléchargement, pas un démarrage impossible) ; **en ligne** — `cardData.preload_from_hub` parsé et **aucune ligne `model.safetensors`** sur les six démarrages consécutifs (`7bfc5db` rebuild 20:07:47, restart réel 20:26:28, rebuilds `63f5f1f` 20:41:35, `b58d9b5` 00:07:21, `544d0ac` 00:28:47 et `40a54e4` 00:34:01), avec `Loading weights: 100%` lu sur disque — `prepare.vector_store` 15 266,8 / 13 170,8 / 11 566,2 / 11 413,3 / 8 013,1 / 7 183,3 ms, `points=69`, 2 traceback préexistants inchangés ; les six durées sont conservées dans `historique_des_demarrages`, la valeur « 11 514,8 ms » un temps citee y est **ecartee** faute de trace dans les journaux. L'ordre de lecture du flux de logs y est **établi par les horodatages** et consigné (`ordre_des_horodatages`), `direction=backward` ne garantissant rien |
| `public_validation_<campagne>.json` | contrôles anonymes sur la Space déployée, via Gradio (aucun token) ; `before_deploy` consigne la panne d'origine reproduite sur le sha `81a9a5cf`, `after_deploy`/`final`/`restart` le comportement corrigé (shas `21292739`, `28bd7a89`), `deployed_9f2cdf` et `restart_9f2cdf` la campagne à 14 contrôles sur la révision courante, avant puis après un redémarrage réel de la Space, et `sync_2a58eb4` la confirmation rejouée sur la révision en ligne ; `cle-absente` est une campagne **volontairement coupée** par la cause « clé absente » (1 question posée, 0 appel). Depuis la campagne `phase-finale2_1c0f724` (**15/15**), l'artefact conserve aussi les **réponses intégrales** (`summary.reponses_publiques`), pour que l'audit des citations soit rejouable hors ligne ; `phase-finale_1c0f724` (13/15) reste tel quel : il consignait deux verrous du **harnais**, pas de la Space — le détecteur de bouton de langue ne reconnaissait le français qu'au bandeau de panne (donc les 6 questions « FR » sont parties en anglais) et le contrôle du voyant exigeait « 🛑 », ce qui est faux dès que la démonstration fonctionne. `redemarre_9070ac5` rejoue la même campagne **après un redémarrage complet du conteneur** : **15/15**, six réponses réellement générées (médiane 9,3 s, max 16,2 s), 3 visiteurs simultanés servis, aucune trace interne, aucune question renvoyée par le repli web | mesuré, **production** |
| `public_ready.json` | le voyant public lu par un visiteur anonyme **sans poser aucune question** : révision servie, étapes conteneur/domaine, HTTP de la page, latence des deux voyants, index annoncé, modèle générateur nommé, fuite interne recherchée, `gcTimeout`, `questions posées: 0` | mesuré, **production**, `provider_calls: 0` — la seule sonde de Space qui ne consomme pas de quota |
| `context_probe.json` | attribution d'une omission : la question publique est rejouée contre l'index local et chaque fait attendu (DORA, ISO 9001/27001, SOC 2, SecNumCloud, HDS, PCI-DSS) est recherché dans les 8 passages rendus, avec rang, page, score ; rendu 2026-12-26 : **7/7 faits présents, DORA au rang 3 (`p. 23`, score 0,7030)** | mesuré, **hors ligne** (`provider_calls: 0`) — prouve que l'omission de DORA est imputable à la génération, pas au retrieval |
| `public_provider_cause.json` | bannière réellement lue par un visiteur anonyme, avec la révision servie, le délai, le nom des variables du conteneur (lecture par le nom seul, jamais la valeur), la réponse entière et ses citations de page | mesuré, **production** — trois observations : `99e0ad0` sans clé (refus 0,49 s, cause fausse), `533603e` sans clé (refus 0,64 s, cause vraie), `d22ff8e` **avec** clé (réponse générée 1,3 s, 6 pages citées, 0 fuite, mais bandeau « Évaluation indisponible » : le 429 TPD du juge était lu comme une panne de crédits) |
| `groq_smoke.json` | trois questions réellement générées bout en bout sur le compte gratuit : latence par question (1,35–1,71 s) et par appel, tokens facturés par rôle (routeur / générateur / juge), sources citées, `oracle_pattern_hit` 2/3, relevé du quota avant/après | mesuré, local, **Groq réel** (2026-12-25 15:44 UTC, état **avant** l'adoption de la fusion ; la question manquée est précisément celle que la fusion a depuis récupérée) |
| `groq_429_secours_production.json` | les 20 lignes de journal **réellement émises par le conteneur de la Space** pour la requête anonyme `4dd2b29404` : 429 reçu sur le juge `openai/gpt-oss-20b`, cause retenue (`RPD`, portée `modèle`, reprise 864 s), second appel sur `openai/gpt-oss-120b` qui rend les trois scores, bilan tokens, et bandeau réellement vu par le visiteur | mesuré, **production** (`04bdc2d`, 2026-12-26 01:06:56 UTC) — l'épreuve attendue par le rôle 3 §3 est tombée toute seule : le fournisseur a refusé le modèle leger, le secours a répondu |
| `groq_quota_cut.json` | les deux HTTP 429 réellement reçus pendant la tentative de benchmark : classe `tokens per day`, « Limit 200000, Used 198906, Requested 1706 », délai annoncé « try again in 4m24 » ; identité d'organisation non publiée | mesuré, **Groq réel** |
| `ui_gate.json` | callbacks de l'interface contre un vrai backend uvicorn : bannière traduite **par le clic sur le bouton de langue** (et pas seulement par `status_line`), envoi verrouillé, aucune réponse inventée, **clé absente et clé révoquée rendues par deux bannières distinctes** en FR et EN, chacune avec le geste opérateur qu'elle implique | mesuré, local, 19/19, panne **rejouée** par `llm_stub.py` (HTTP 402 renvoyé à l'application, 0 appel payant), provenance estampillée `snapshot()` |
| `test_boot.json` | `app.py` réel : Gradio public, backend supervisé, `/ready`, relance du backend | mesuré, local |
| `test_faults.json` | injection de pannes in-processus et serveur — dont l'heure de reprise annoncée par le fournisseur seulement, le refus avant appel pendant le verrou, la recharge bornée de la base vectorielle après panne du store en mémoire, le masquage des identifiants de compte dans les lignes journalisées, la cause `key_missing` distincte du 401, **le 429 TPD recopié tel que reçu en production** : fenêtre `TPD` nommée, portée `modèle`, évaluation rendue sur le modèle alternatif, plafond de **compte** qui stoppe la chaîne à 1 appel, et les **4 contrôles d'alignement des citations** (`cited_sources` : filtrage, inertie sans référence, garde-fou hors contexte, et `bout en bout : 2 pages affirmees sur 8 recuperees -> 2 citations affichees`) | mixte, étiqueté ligne par ligne ; **44/44** (34 in-processus + 10 serveur), fournisseur bouchonné, `git_sha` porté par l'artefact |
| `answer_audit.json` | exactitude factuelle et documentaire de la **réponse publique capturée** : fidélité champ par champ au tableau 10.2 du PDF, dates inventées, complétude des 8 lignes, affirmations hors tableau (NDA), utilité de chaque page citée, et **alignement des citations** (`citations_inline` / `citations_affichees` / `citations_surabondantes` / `citations_alignees`) ; émis par `answer_audit.py` | mesuré, **hors ligne** (0 appel) — sur la réponse antérieure à la correction : **0 citation en ligne, 6 pages affichées toutes surabondantes**, verdict « exacte mais partielle » (7/7 champs, 7/8 lignes, DORA omis). Sur la révision durcie `9070ac5` : **8/8 lignes reprises** (DORA revient), 0 date inventée, citations alignées, mais **7/8 champs** — la ligne « en cours » perd son échéance `Conformité prévue T3 2025` et la remplace par « sans date précise » ; la tolérance du motif de nom (`27001 :2022` avec espace) a dû être corrigée dans `answer_audit.py`, deux lignes présentes y étant passées à tort pour des omissions |
| `answer_audit_certif_FR.json` | même audit, rejoué **sans aucun appel** sur la réponse « certif FR » capturée pendant la campagne publique `1c0f724` (option `--public`) | mesuré, **hors ligne** (0 appel) — **citations alignées 6/6 réponses, 0 page surabondante, fidélité 7/7 champs, 0 date inventée**, mais **complétude toujours 7/8 : DORA omis** et la réponse affirmait « aucun autre certificat en cours ou planifié » — affirmation fausse au regard du PDF, d'où le durcissement de la règle de génération (`90280c0`) |
| `test_autonomy.json` | démarrage à froid, rebuild, index corrompu, double lecture, empreinte disque | mesuré, local |
| `test_provider_gate.json` | verrouillage du pipeline sur panne définitive du fournisseur, avec le **comptage des tentatives réellement parties vers le fournisseur** (`step_start service=…` dans les logs du processus) | mesuré sur deux pannes **réelles** (401 Groq / 400 Anthropic), 20/20 |
| `deps_report.json` | dépendances réellement **importées** dans l'interpréteur de l'application (version ou erreur de chargement), absence volontaire des SDK payants, forme non réversible des secrets (`<present, N caracteres>`), rôles et budget applicatif actifs ; généré par `deps_report.py` | mesuré, 0 appel fournisseur |

## Pourquoi certaines lignes sont « simulées »

Le fournisseur de production est **Groq, offres gratuites** (`openai/gpt-oss-120b` en génération,
`openai/gpt-oss-20b` en secours, routage et jugement). Le compte Anthropic de la phase 0 a ses
crédits épuisés (mesuré par `credit_probe.py` : HTTP 400 `Your credit balance is too low`) et
n'intervient plus ni dans le fonctionnement normal, ni dans la readiness, ni dans les secours
automatiques : `ENABLE_PAID_FALLBACK=false` par défaut.

Le bouchon `evaluation/llm_stub.py` reste indispensable, mais pour une autre raison que
l'absence de fournisseur : **il faut pouvoir provoquer des pannes précises et les rejouer**.
Un quota journalier, un 404 de modèle, un 429 à `Retry-After` ou une fenêtre TPD glissante ne
s'obtiennent pas à la demande chez le fournisseur — et le quota gratuit real est de 100 requêtes
par jour **et par modèle**, à remise à zéro glissante (mesuré le 2026-12-25 : 19 h 26 m et
16 h 19 m restantes). Consumer 30 appels pour observer une panne qu'on peut injecter
déterministement serait gaspiller la démonstration.

Le bouchon parle le protocole Groq (`/v1/chat/completions`, en-têtes `x-ratelimit-*`) et imite
aussi l'API Anthropic, pour que les tests hérités restent exécutables. Il n'est jamais utilisé
dans la Space.

Depuis la mesure `d22ff8e`, le leurre `tpd-window` renvoie la ligne de Groq **telle qu'elle est
reçue en production** — URL de la page de facturation comprise, parce que c'est le mot `billing`
de cette URL qui transformait un creux de 7 minutes en « crédits épuisés » sans secours. Un
fixture plus propre que le fournisseur testerait une panne qui n'existe pas. Le leurre
`account-limit` ajoute le plafond porté par le compte entier (« across all models ») : c'est la
seule panne de débit où **ne pas** rappeler un second modèle est le comportement correct.

Elles prouvent l'**orchestration** (retrieval réelle, sources réelles, HTTP réelle), pas la
**qualité du texte**. Toute affirmation de qualité factuelle vient de `groq_benchmark.json`
(appels Groq réels, locaux), de `public_validation_<campagne>.json` (Space déployée, anonymement)
ou des lignes réellement générées de l'époque Claude — ces dernières étant explicitement
marquées « phase 0 ».
