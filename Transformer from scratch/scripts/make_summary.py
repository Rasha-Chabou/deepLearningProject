"""PDF de deux pages : la liste de tous les modèles essayés et leurs résultats.

    ../.venv/bin/python scripts/make_summary.py
"""
import subprocess

import make_report as M

ROOT = M.ROOT

ROWS = [  # (n°, modèle, idée, entraîné sur, test 20 objets, test 270 objets, verdict)
    ("–", "SGP4 seul", "La référence : aucune correction", "–", "62,5", "56,2", "–"),
    ("1", "Architecture 1", "Transformer simple : 8 derniers TLE, erreur prédite en fonction de l'horizon", "20 objets", "60,9", "–", "≈ SGP4"),
    ("2", "Architecture 2", "+ échelle d'erreur propre à chaque satellite", "20 objets", "61,9", "–", "≈ SGP4"),
    ("3", "<b>Architecture 3</b>", "+ historique long : 40 TLE au lieu de 8 (moyenne de 5 modèles)", "20 objets", "<b>48,5</b>", "–", "<b>✓ −22 %</b>"),
    ("4", "Architecture 4", "+ attention entre satellites voisins", "20 objets", "60,5", "–", "≈ SGP4"),
    ("5", "Arch. 3, 1<sup>er</sup> essai", "Les mêmes réglages, sur 13 fois plus d'objets (1 modèle)", "270 objets", "51,1", "52,3", "✓ −7 %"),
    ("6", "Arch. 3, 2<sup>e</sup> essai", "Réglages réajustés : taux d'apprentissage, taille du modèle, ATLAS retiré", "270 objets", "52,4", "56,8", "✗"),
    ("7", "Arch. 3, 3<sup>e</sup> essai", "Moyenne de 5 modèles", "270 objets", "50,5", "50,0", "✓ −11 %"),
    ("8", "", "+ réglage final par horizon (1 à 7 jours)", "270 objets", "48,9", "49,1", "✓ −13 %"),
    ("9", "", "+ activité solaire (F10.7, Ap)", "270 objets", "58,2", "56,4", "✗ pire"),
    ("10", "<b>Arch. 3, 4<sup>e</sup> essai</b>", "Entraîné aussi sur les 6 semaines avant le test (5 modèles)", "270 objets + val.", "<b>43,7</b>", "<b>46,3</b>", "<b>✓ −18 %</b>"),
    ("11", "Arch. 3, 5<sup>e</sup> essai", "Plus de poids aux exemples récents", "270 objets", "–", "–", "✗ (validation)"),
    ("12", "<b>Arch. 3, 5<sup>e</sup> essai</b>", "Moyenne de 10 modèles au lieu de 5", "270 objets + val.", "<b>43,9</b>", "<b>45,9</b>", "<b>= −18 %</b>"),
    ("13", "Arch. 3, historique", "80 TLE au lieu de 40 (comme n° 7, 5 modèles)", "270 objets", "48,2", "47,1", "✓ −16 %, écarté (val.)"),
    ("14", "", "120 TLE au lieu de 40", "270 objets", "51,9", "45,6", "✓ −19 %, écarté (val.)"),
    ("15", "LSTM", "Lit les 40 TLE un par un, dans l'ordre (comme n° 7, 5 modèles)", "270 objets", "51,4", "53,3", "✓ −5 %"),
    ("16", "MLP", "Les 40 TLE collés en un seul vecteur, sans attention (5 modèles)", "270 objets", "46,6", "54,1", "✓ −4 %"),
]

HUB = [["SGP4 seul", "20,5"], ["Modèle de Hubble seul, 40 TLE (5 modèles)", "32,9 à 39,1 ✗"], ["Modèle de Hubble seul, 320 TLE", "20,8 ≈ SGP4"],
       ["Modèle commun aux 270 objets (n° 7)", "18,7 ✓"], ["<b>Meilleur modèle commun (n° 12)</b>", "<b>17,6 ✓</b>"]]

page = f"""<h1>Tous les modèles essayés</h1>
<p class="sub">Correction de l'erreur de SGP4 par deep learning. Test : 15 février – 31 mars 2025. RMSE 3D en km (plus c'est bas, mieux c'est).</p>
{M.table(["N°", "Modèle", "Ce qui change", "Entraîné sur", "Test, 20 objets d'origine", "Test, 270 objets", "Verdict"], [list(r) for r in ROWS], 12)}
<p class="cap">« Test, 20 objets d'origine » est la seule colonne commune à tous les modèles. Le verdict compare au SGP4 sur le plus grand test disponible.
Le n° 11 a été écarté sur la validation (27,3 et 28,5 km contre 26,5 km sans poids) et n'a pas été testé. Gain démontré (intervalle à 95 % au-dessus de 0) pour les n° 3, 8, 10 et 12 ; non démontré pour le n° 5 ; non calculé pour les autres.
N° 13 et 14 : choisis sur la validation, 40 TLE restait le meilleur (26,5 km, contre 27,7 et 26,7). Au test, 80 et 120 TLE font pourtant mieux : la validation ne prédit pas parfaitement le test.
N° 15 et 16 : en validation, 27,4 et 27,2 km, contre 26,3 pour le Transformer n° 7.</p>
@@PAGE@@<h3>Un modèle pour un seul satellite : Hubble (test, RMSE 3D en km)</h3>
{M.table(["Modèle", "Test, Hubble"], HUB, 4)}
<h3>Ce qui a marché</h3>
<ul><li><b>Un historique long</b> (40 TLE, environ 1 mois) : le seul changement d'architecture qui a vraiment compté (n° 2 → 3).</li>
<li><b>La moyenne de plusieurs modèles</b> : jusqu'à 2 km de mieux (n° 5 → 7). Au-delà de 5 modèles, plus rien (n° 10 → 12).</li>
<li><b>Les données les plus récentes</b> : le plus gros gain sur les 270 objets (n° 8 → 10).</li></ul>
<h3>Ce qui n'a pas marché</h3>
<ul><li><b>Plus d'objets</b> seul (n° 3 → 5), <b>d'autres réglages</b> (n° 6), <b>l'attention entre satellites</b> (n° 4) : leurs erreurs se ressemblent trop pour apporter de l'information nouvelle.</li>
<li><b>Des modèles plus simples</b> (n° 15 LSTM, n° 16 MLP) : deux fois moins de gain que le Transformer (−5 % et −4 %, contre −11 %).</li>
<li><b>Un modèle par satellite</b> (Hubble) : trop peu d'exemples, il apprend par cœur. Le modèle commun fait mieux.</li>
<li><b>L'activité solaire</b> (n° 9) : meilleure validation, mais pire test. Avec une seule année, le modèle apprend des cas propres à la période d'entraînement.</li></ul>
<div class="key"><b>Meilleur modèle : n° 12.</b> 45,9 km contre 56,2 km pour SGP4 sur les 270 objets (−18,3 %), et 43,9 contre 62,5 km sur les 20 d'origine (−29,8 %).
Réserve : le test a été consulté à chaque essai. Il faut confirmer sur une nouvelle période, à partir d'avril 2025.</div>"""

html = (f"<!doctype html><html lang=fr><meta charset=utf-8><title>Tous les modèles essayés</title><style>{M.CSS}"
        "td:nth-child(3){width:34%} td,th{font-size:9.5pt}</style>"
        + "".join(f"<section class=tight>{x}<footer>{i + 1} / 2</footer></section>" for i, x in enumerate(page.split("@@PAGE@@"))))
out = ROOT / "rapport"
src = out / "resume_modeles.html"
src.write_text(html)
subprocess.run([M.CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                f"--print-to-pdf={out / 'resume_modeles.pdf'}", src.as_uri()], check=True, capture_output=True, timeout=120)
