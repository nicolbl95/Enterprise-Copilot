"""Jeu de questions + oracles derives du PDF, partages par les scripts de mesure.

Aucune attente n'est ecrite a la main : chaque regex est d'abord verifiee dans le
texte extrait du NovaTech.pdf, et la page source est enregistree pour controler
l'exactitude des citations plus tard.

TUNED = questions ayant servi au reglage de chunk_size / top_k (donc biaisees).
HELDOUT = questions inédites, jamais utilisées pour régler quoi que ce soit.
"""

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
METRICS = Path(__file__).resolve().parent / "metrics"
METRICS.mkdir(parents=True, exist_ok=True)


PROJECT = REPO
PDF = PROJECT / "interface" / "assets" / "NovaTech.pdf"

# (label, question, regex du fait attendu, langue)
TUNED = [
    ["certif FR", "Quelles certifications NovaTech a-t-elle obtenues, et lesquelles sont en cours ?",
     r"SOC 2 Type II\s+En cours de certification", "fr"],
    ["certif EN", "Which certifications has NovaTech obtained, and which ones are in progress?",
     r"SOC 2 Type II\s+En cours de certification", "en"],
    ["ISO 27001", "Depuis quand NovaTech est-elle certifiee ISO 27001 et sur quel perimetre ?",
     r"ISO/IEC 27001:2022\s+Cloud\s*&\s*SaaS\s*\(tous produits\)\s*Mars 2021", "fr"],
    ["remise 36", "Quelle remise obtient-on avec un engagement de 36 mois ?",
     r"36 mois[^\n]{0,80}?28", "fr"],
    ["SLA BC", "Quel est le délai de première réponse pour le support Business Critical ?",
     r"Business Critical[^\n]{0,80}?15\s*min", "fr"],
    ["RPO RTO", "Qu'est-ce que le RPO et le RTO en plan Premium, et que se passe-t-il si le SLA n'est pas atteint ?",
     r"RPO[^\n]{0,200}?RTO", "fr"],
]

HELDOUT = [
    ["effectif", "Combien de collaborateurs NovaTech employait-elle fin 2024 ?",
     r"collaborateurs?[^\n]{0,60}?\d{3,5}|\d{3,5}[^\n]{0,40}collaborateurs?", "fr"],
    ["cooptation", "Quel est le montant de la prime de cooptation interne ?",
     r"cooptation[^\n]{0,80}?2\s?000", "fr"],
    ["offboarding", "Dans quel delai les acces d'un collaborateur partant doivent-ils etre revoques ?",
     r"Révocation des accès dans les 2h", "fr"],
    ["concentration", "Quelle part du chiffre d'affaires provient des cinq plus gros clients ?",
     r"Top 5 clients\s*<\s*22\s*%", "fr"],
    ["chiffrement", "Quel algorithme de chiffrement est utilise au repos ?", r"AES-256", "fr"],
    ["datacenters", "Ou sont hebergees les donnees des clients NovaSovereign ?",
     r"Paris et Lyon", "fr"],
    ["enquete", "Quel est l'indice de satisfaction collaborateur mesure en 2024 ?",
     r"eNPS[^\n]{0,40}54", "fr"],
    ["diversite", "Quel objectif de feminisation des postes techniques a 2026 ?",
     r"40\s*%\s*de femmes", "fr"],
    ["audit", "A quelle frequence l'audit de sécurité externe est-il realise ?",
     r"Audit de sécurité semestriel", "fr"],
    ["EN headcount", "How many employees did NovaTech have at the end of 2024?",
     r"collaborateurs?[^\n]{0,60}?\d{3,5}|\d{3,5}[^\n]{0,40}collaborateurs?", "en"],
    ["EN patching", "What is the deadline for applying critical security patches?",
     r"patchs critiques sous 48h", "en"],
    ["EN retention", "How long are security logs retained?", r"rétention 12 mois", "en"],
    ["EN renewal", "When does the ISO 9001 certification need to be renewed?",
     r"ISO 9001:2015[^\n]{0,60}?Juin 2025", "en"],
    ["EN payment", "What supplier payment terms does NovaTech apply?",
     r"30 jours date de facture", "en"],
    ["EN RPO", "What happens if the Premium SLA availability target is missed?",
     r"RPO[^\n]{0,200}?RTO", "en"],
]


def pdf_pages():
    import pypdf

    reader = pypdf.PdfReader(str(PDF))
    return {n: " ".join((p.extract_text() or "").split()) for n, p in enumerate(reader.pages, 1)}


def verified(group, pages):
    """Retourne [label, question, pattern, langue, pages_oracle] en rejetant les oracles faux."""
    out, rejected = [], []
    for label, question, pattern, lang in group:
        found = [n for n, text in pages.items() if re.search(pattern, text, re.IGNORECASE)]
        (out if found else rejected).append([label, question, pattern, lang, found])
    return out, rejected
