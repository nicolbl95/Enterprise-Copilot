"""Ports libres pour les harnais : un port squathe par un processus stale invalide la preuve.

Un test qui interroge 127.0.0.1:8178 sans verifier QUI ecoute peut parfaitement obtenir une
reponse d'un backend lance a la main des minutes plus tot, avec un autre environnement : la
mesure est alors fausse sans aucun message d'erreur. Ces helpers rendent ce cas impossible.
"""
import socket


def free_port():
    """Un port libre demande a l'OS, relibere immediatement."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def free_ports(n):
    """n ports distincts : la demande sequentielle evite que l'OS reattribue le meme numero."""
    held, ports = [], []
    for _ in range(n):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.bind(("127.0.0.1", 0))
        ports.append(s.getsockname()[1])
        held.append(s)
    for s in held:
        s.close()
    return ports


def is_free(port, host="127.0.0.1"):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(0.6)
        return probe.connect_ex((host, port)) != 0


def free_window(n, host="127.0.0.1"):
    """Base port dont les n numeros consecutifs sont libres (harnais a ports decales)."""
    import random

    for _ in range(400):
        base = random.randint(20000, 60000)
        if all(is_free(base + k, host) for k in range(n)):
            return base
    raise SystemExit(f"ABORT: aucune fenetre de {n} ports consecutifs libres trouvee.")


def require_free(*ports):
    """Refuse une mesure dont le port est deja occupe.

    Sans ce garde, un harnais interroge le backend d'une execution precedente — souvent avec
    un autre environnement — et consigne des chiffres faux sans le moindre message d'erreur.
    """
    busy = [p for p in ports if not is_free(p)]
    if busy:
        raise SystemExit(f"ABORT: port(s) deja ecoute(s) {busy} — arreter le processus stale "
                         f"ou changer les ports avant de rejouer ce test.")

