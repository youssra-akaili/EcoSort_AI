"""Suivi des classifications vérifiées depuis l'interface EcoSort AI."""
import json
from datetime import datetime
from pathlib import Path
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
FICHIER = BASE_DIR / 'storage' / 'classifications_verifiees.json'
CATEGORIES = ['cardboard', 'glass', 'metal', 'paper', 'plastic']
FR = ['Carton', 'Verre', 'Métal', 'Papier', 'Plastique']


def lire_observations():
    if not FICHIER.exists():
        return []
    with FICHIER.open('r', encoding='utf-8') as f:
        data = json.load(f)
    return data if isinstance(data, list) else []


def enregistrer_observation(image_id, categorie_reelle, categorie_predite, groupe):
    if categorie_reelle not in CATEGORIES or categorie_predite not in CATEGORIES:
        raise ValueError('Catégorie invalide')
    if groupe not in ('validation', 'test'):
        raise ValueError('Type de suivi invalide')
    observations = lire_observations()
    # Une image n'est enregistrée qu'une fois, dans un seul groupe.
    observations = [o for o in observations if o.get('image_id') != image_id]
    observations.append({
        'image_id': image_id,
        'reelle': categorie_reelle,
        'predite': categorie_predite,
        'groupe': groupe,
        'date': datetime.now().isoformat(timespec='seconds'),
    })
    FICHIER.parent.mkdir(parents=True, exist_ok=True)
    temporaire = FICHIER.with_suffix('.tmp')
    with temporaire.open('w', encoding='utf-8') as f:
        json.dump(observations, f, ensure_ascii=False, indent=2)
    temporaire.replace(FICHIER)


def calculer_suivi(resultats, groupe, observations):
    """Ajoute les observations confirmées à la matrice de référence, en mémoire seulement."""
    if resultats is None or 'matrice_confusion' not in resultats:
        return resultats, 0
    matrice = np.asarray(resultats['matrice_confusion'], dtype=int).copy()
    ajouts = 0
    for o in observations:
        if o.get('groupe') != groupe:
            continue
        if o.get('reelle') not in CATEGORIES or o.get('predite') not in CATEGORIES:
            continue
        i = CATEGORIES.index(o['reelle'])
        j = CATEGORIES.index(o['predite'])
        matrice[i, j] += 1
        ajouts += 1
    r = dict(resultats)
    r['matrice_confusion'] = matrice.tolist()
    total = int(matrice.sum())
    correct = int(np.trace(matrice))
    r['images_testees'] = total
    r['predictions_correctes'] = correct
    r['predictions_incorrectes'] = total - correct
    r['accuracy'] = round(100 * correct / total, 2) if total else 0
    r['ajouts_application'] = ajouts
    categories = []
    for i, nom in enumerate(FR):
        vp = int(matrice[i, i])
        reel = int(matrice[i, :].sum())
        predit = int(matrice[:, i].sum())
        precision = vp / predit if predit else 0.0
        rappel = vp / reel if reel else 0.0
        f1 = 2 * precision * rappel / (precision + rappel) if precision + rappel else 0.0
        categories.append({
            'categorie': nom,
            'precision': round(precision * 100, 2),
            'rappel': round(rappel * 100, 2),
            'f1_score': round(f1 * 100, 2),
            'images_testees': reel,
            'predictions_correctes': vp,
        })
    r['categories'] = categories
    return r, ajouts
