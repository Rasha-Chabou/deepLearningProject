"""Génère rapport/rapport_transformers.pdf (4 pages A4) à partir de results/comparison.json.

    ../.venv/bin/python scripts/make_report.py      (après src/evaluate.py)
"""
import io
import json
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "rapport"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
C = json.loads((ROOT / "results/comparison.json").read_text())
V, T = C["val"], C["test"]
BLUE, GRAY, LIGHT, INK, MUTED = "#2a66c8", "#8d949e", "#c9ced6", "#1c2430", "#5b6472"
plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": LIGHT, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "text.color": INK, "svg.fonttype": "path"})


def fr(x, n=1):
    return f"{x:.{n}f}".replace(".", ",").replace("-", "−")


def svg(fig):
    b = io.StringIO()
    fig.savefig(b, format="svg", bbox_inches="tight", transparent=True)
    plt.close(fig)
    s = b.getvalue()
    return s[s.index("<svg"):]


def seeds(arch):
    if arch == 1:
        return json.loads((ROOT / "results/kaggle/final/metrics_A.json").read_text())["test"]["per_seed"]
    f = {2: "sgp4-arch2/arch2", 3: "sgp4-arch3/arch3_L40", 4: "sgp4-arch4/arch4"}[arch]
    d = np.load(ROOT / f"results/{f}/final/pred_test.npz")
    y = pd.read_parquet(ROOT / "data/processed/pairs.parquet").iloc[d["pair_idx"]][["eR", "eT", "eN"]].values
    return [float(np.sqrt(((y - s) ** 2).sum(1).mean())) for s in d["per_seed"]]


def fig_autocorr():
    p = pd.read_parquet(ROOT / "data/processed/pairs.parquet")
    t = pd.read_parquet(ROOT / "data/processed/tles_clean.parquet")
    t = t[~t["jump"] & (t["k"] > 0)]
    t = t.assign(day=t["jd"].round(), b=np.log(t["bstar"].abs() + 1e-7))
    b = t.pivot_table(index="day", columns="norad", values="b").interpolate()
    b = b[b.index <= p.loc[p["split"] == "train", "jd_j"].max()]
    g = ((b - b.rolling(60, center=True, min_periods=20).mean()) / b.std()).mean(axis=1)
    lag = np.arange(1, 46)
    ac = [g.autocorr(int(k)) for k in lag]
    fig, ax = plt.subplots(figsize=(3.35, 1.75))
    ax.axhline(0, color=LIGHT, lw=0.8)
    ax.plot(lag, ac, color=BLUE, lw=1.8)
    for x, s in ((8, "8 TLE\n(arch. 2)"), (40, "40 TLE\n(arch. 3)")):
        ax.axvline(x, color=GRAY, lw=0.9, ls=(0, (3, 2)))
        ax.text(x + 0.7, 0.98, s, fontsize=7, color=MUTED, va="top", transform=ax.get_xaxis_transform())
    k = 22 + int(np.argmax(ac[21:33]))
    ax.plot(k, ac[k - 1], "o", color=BLUE, ms=5)
    ax.annotate(f"pic à {k} jours", (k, ac[k - 1]), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=7.5)
    ax.set(xlabel="Décalage (jours)", ylabel="Autocorrélation", xlim=(1, 47), ylim=(-0.6, 1.02))
    ax.yaxis.set_major_formatter(lambda v, _: fr(v))
    return svg(fig), k


def fig_horizon():
    fig, ax = plt.subplots(figsize=(3.35, 1.75))
    x = range(1, 8)
    for n, c, lw, lab, dy in (("SGP4", GRAY, 1.8, "SGP4 et\narch. 2", 2), ("Arch. 2", LIGHT, 1.8, "", 0), ("Arch. 3", BLUE, 2.2, "Arch. 3", 0)):
        y = [T[n]["by_dt"][str(i)] for i in x]
        ax.plot(x, y, color=c, lw=lw, marker="o", ms=3.5, ls=(0, (3, 2)) if n == "Arch. 2" else "-")
        if lab:
            ax.text(7.15, y[-1] - dy, f"{lab}", va="center", fontsize=7.5)
    ax.set(xlabel="Horizon de prédiction (jours)", ylabel="RMSE 3D, test (km)", xlim=(0.8, 8.4), ylim=(0, 140))
    ax.set_xticks(list(x))
    ax.grid(axis="y", color=LIGHT, lw=0.4)
    return svg(fig)


def fig_final():
    fig, ax = plt.subplots(figsize=(6.9, 1.75))
    names = ["SGP4", "Arch. 1", "Arch. 2", "Arch. 3", "Arch. 4"]
    v = [T[n]["rmse"] for n in names]
    ax.barh(names, v, color=[GRAY, LIGHT, LIGHT, BLUE, LIGHT], height=0.62)
    for i, (n, x) in enumerate(zip(names, v)):
        if i:
            s = seeds(i)
            ax.plot(s, [i] * 5, "o", ms=4, color=INK, mec="white", mew=0.8, zorder=3)
            x = max(x, max(s))
        t = f"{fr(v[i])} km" + (f"  (−{fr(T[n]['gain_pct'])} %)" if i else "")
        ax.text(x + 1.2, i, t, va="center", fontsize=8, fontweight="bold" if i == 3 else "normal")
    ax.invert_yaxis()
    ax.set(xlabel="RMSE 3D sur le test (km). Barre : moyenne des prédictions des 5 modèles. Points : chaque modèle seul.", xlim=(0, 80))
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    return svg(fig)


def flow(*boxes):
    h = []
    for b in boxes:
        new = b[0] == "*"
        t, _, s = b.lstrip("*").partition("|")
        h.append(f'<div class="box{" new" if new else ""}"><b>{t}</b><span>{s}</span></div>')
    return '<div class="flow">' + '<i>→</i>'.join(h) + "</div>"


def table(head, rows, best=None):
    h = "".join(f"<th>{x}</th>" for x in head)
    r = "".join(f'<tr{" class=hi" if i == best else ""}>' + "".join(f"<td>{x}</td>" for x in row) + "</tr>" for i, row in enumerate(rows))
    return f"<table><thead><tr>{h}</tr></thead><tbody>{r}</tbody></table>"


def perf(names):
    return table(["", "Validation (km)", "Test (km)", "Gain sur le test", "Intervalle à 95 %", "Rapport par satellite (test)"],
                 [[n, fr(V[n]["rmse"]), fr(T[n]["rmse"]), "–" if n == "SGP4" else f"{fr(T[n]['gain_pct'])} %",
                   "–" if n == "SGP4" else f"{fr(T[n]['gain_ci95'][0])} à {fr(T[n]['gain_ci95'][1])} %",
                   fr(T[n]["ratio_sat"], 2)] for n in names], len(names) - 1)


CSS = """
@page { size: A4; margin: 0 } * { box-sizing: border-box }
body { margin: 0; font: 9.6pt/1.42 Arial, sans-serif; color: #1c2430; -webkit-print-color-adjust: exact }
section { width: 210mm; height: 296.8mm; padding: 14mm 16mm 12mm; position: relative; page-break-after: always; overflow: hidden }
section:last-child { page-break-after: auto }
h1 { font-size: 19pt; line-height: 1.15; margin: 0 0 1.5mm } .sub { color: #5b6472; margin: 0 0 4mm }
h2 { font-size: 14.5pt; margin: 0 0 2mm; color: #2a66c8 } h3 { font-size: 10.6pt; margin: 3.4mm 0 1mm }
p { margin: 0 0 1.8mm } ul, ol { margin: 0 0 1.8mm; padding-left: 5mm } li { margin-bottom: .6mm }
.key { background: #eef3fc; padding: 3mm 4mm; border-radius: 1.5mm; margin: 0 0 3mm }
table { width: 100%; border-collapse: collapse; font-size: 8.7pt; margin: 1mm 0 2.4mm }
th { text-align: left; color: #5b6472; font-weight: 600; border-bottom: .3mm solid #8d949e; padding: 1mm 1.5mm; vertical-align: bottom }
td { border-bottom: .2mm solid #dfe3e8; padding: .95mm 1.5mm; vertical-align: top } td, th { font-variant-numeric: tabular-nums }
tr.hi td { background: #eef3fc; font-weight: 600 }
.flow { display: flex; align-items: stretch; gap: 1.2mm; margin: 1.5mm 0 2.5mm } .flow i { align-self: center; font-style: normal; color: #5b6472 }
.box { flex: 1; border: .3mm solid #c9ced6; border-radius: 1.2mm; padding: 1.6mm 2mm; font-size: 8pt; line-height: 1.3 }
.box b { display: block } .box span { color: #5b6472 } .box.new { border-color: #2a66c8; background: #eef3fc }
.two { display: grid; grid-template-columns: 1fr 1fr; gap: 6mm } .cap { font-size: 8pt; color: #5b6472; margin: 0 0 1mm }
.eq { text-align: center; font-family: 'Times New Roman', serif; font-size: 11.5pt; margin: 1.2mm 0 2mm }
.tight { padding-top: 10mm; font-size: 8.9pt; line-height: 1.35 } .tight h3 { margin: 2.3mm 0 .7mm } .tight p, .tight ul { margin-bottom: 1.2mm }
.tight table { font-size: 8.2pt; margin-bottom: 1.4mm } .tight td, .tight th { padding: .65mm 1.5mm } .tight .flow { margin: 1mm 0 1.6mm }
sup, sub { line-height: 0 }
svg { width: 100%; height: auto; display: block } footer { position: absolute; bottom: 6.5mm; right: 16mm; font-size: 8pt; color: #5b6472 }
"""


def main():
    ac, peak = fig_autocorr()
    n = {k: v for k, v in (("e", V), ("t", T))}
    g = lambda d, a, k: fr(d[a]["by_alt"][k])
    alts = ["400-500", "500-600", "600-700", "700-800"]
    l20 = json.loads((ROOT / "results/sgp4-arch3/arch3_L20/final/metrics.json").read_text())["val"]["rmse3d"]
    s3, s4 = seeds(3), seeds(4)
    wk = lambda a, w: fr(T[a]["by_week"][w])

    p1 = f"""<h1>Corriger l'erreur de SGP4 avec des Transformers</h1>
<p class="sub">Comparaison de quatre architectures pour prédire l'erreur de position de satellites à 1–7 jours</p>
<div class="key"><b>En bref.</b> Le meilleur modèle est l'architecture 3, qui lit 40 jours d'historique. Sur des dates jamais vues, il ramène
l'erreur de {fr(T['SGP4']['rmse'])} à {fr(T['Arch. 3']['rmse'])} km, soit {fr(T['Arch. 3']['gain_pct'],0)} % de moins que SGP4. Ajouter de la complexité n'a pas suffi :
l'architecture 4, plus riche, fait moins bien.</div>
<h3>Le problème</h3>
<p>SGP4 est la formule classique qui calcule la position future d'un satellite à partir d'un TLE, un petit jeu de paramètres d'orbite publié
environ une fois par jour. Elle gère mal les variations de densité de la haute atmosphère, qui freine les satellites bas. Son erreur passe donc de
{fr(T['SGP4']['by_dt']['1'],0)} km à 1 jour à {fr(T['SGP4']['by_dt']['7'],0)} km à 7 jours (test).</p>
<p>Le réseau ne remplace pas SGP4 : il prédit son <b>erreur</b>, que l'on retire ensuite. L'erreur a trois composantes : radiale (R), le long de la trajectoire (T)
et perpendiculaire à l'orbite (N). Presque tout se joue sur T.</p>
<div class="eq">position corrigée = position SGP4 − erreur prédite</div>
<h3>Les données</h3>
<p>20 objets sans manœuvre entre 400 et 780 km d'altitude : 18 étages de fusée, Hubble et ENVISAT. Chaque exemple associe un TLE de départ à un TLE plus
récent (1 à 7 jours), qui sert de vérité. Le découpage suit le temps, avec 7 jours d'écart entre les blocs.</p>
{table(["Bloc", "Dates", "Exemples", "Erreur de SGP4", "Rôle"], [["Entraînement", "27 avr. – 20 déc. 2024", "24 251", "48,2 km", "apprendre"],
["Validation", "27 déc. 2024 – 8 févr. 2025", "4 330", "36,9 km", "choisir les réglages"], ["Test", "15 févr. – 31 mars 2025", "4 698", "62,5 km", "juger le résultat final"]])}
<h3>Comment fonctionne un Transformer ici</h3>
<p>Chaque TLE passé devient un <b>jeton</b> (un vecteur de 64 nombres). Un jeton supplémentaire, la <b>requête</b>, porte la question posée : « quelle erreur dans
Δt jours ? ». Par le mécanisme d'<b>attention</b>, chaque jeton pondère les informations des autres. Après trois couches, la requête résume l'historique, et un petit réseau
en tire trois coefficients par composante :</p>
<div class="eq">erreur = c<sub>0</sub> + c<sub>1</sub> τ + c<sub>2</sub> τ<sup>2</sup> &nbsp;&nbsp; avec τ = Δt / 7</div>
<p>Cette forme intègre un fait physique : l'erreur croît à peu près comme le carré du temps. La dernière couche démarre à zéro, donc le modèle part exactement de SGP4.</p>
<h3>Comment lire les résultats</h3>
<ul><li><b>RMSE 3D (km)</b> : racine de la moyenne des distances au carré entre position corrigée et position vraie. Les grosses erreurs y pèsent très lourd.</li>
<li><b>Rapport par satellite</b> : RMSE du modèle divisée par celle de SGP4, moyennée sur les 20 objets à poids égal. Sous 1, le modèle fait mieux que SGP4.</li>
<li><b>Intervalle à 95 %</b> : calculé en rééchantillonnant des semaines entières. S'il contient 0, le gain n'est pas démontré.</li></ul>
<h3>Le protocole</h3>
<p>Chaque architecture est entraînée cinq fois avec des initialisations différentes, et on moyenne les cinq prédictions. Les réglages sont choisis sur la validation. Réglages communs :
dimension 64, 4 têtes, 3 couches, dropout 0,2, perte de Huber, AdamW (5·10<sup>−4</sup>), 60 époques au plus avec arrêt anticipé, GPU Tesla T4 de Kaggle.</p>"""

    p2 = f"""<h2>Architectures 1 et 2 : du modèle de base à l'échelle adaptée</h2>
<h3>Architecture 1 : un encodeur simple</h3>
{flow("8 derniers TLE|12 variables chacun", "Projection|64 dim. + position", "Encodeur|3 couches, 4 têtes, avec la requête (Δt)", "Tête|c<sub>0</sub>, c<sub>1</sub>, c<sub>2</sub> pour R, T, N", "Erreur prédite|en km")}
<p>C'est le point de départ : un petit encodeur de type BERT écrit de zéro, avec 160 521 paramètres. Il reste petit car les exemples viennent de 20 objets seulement et se ressemblent beaucoup.
Deux entrées ont été comparées : les 8 derniers TLE, ou une grille régulière de 7 jours. Les 8 TLE l'emportent en validation (33,0 contre 36,1 km, à trois essais).</p>
{perf(["SGP4", "Arch. 1"])}
<p><b>Analyse.</b> Le modèle gagne {fr(V['Arch. 1']['gain_pct'],0)} % en validation, mais {fr(T['Arch. 1']['gain_pct'])} % seulement sur le test, et l'intervalle contient 0 : le gain n'est pas démontré.</p>
<h3>Pourquoi passer à l'architecture 2 ?</h3>
<p>L'analyse des erreurs a montré un fort déséquilibre. Dans l'entraînement, <b>un seul objet sur 20 (ELECTRON R/B, 469 km) porte 53 % de l'erreur au carré</b>, et 1 % des exemples en portent 72 %.
Le réseau apprend donc surtout quelques cas extrêmes. Conséquence : au-dessus de 700 km, il fait <i>pire</i> que SGP4 ({g(V,'Arch. 1','700-800')} contre {g(V,'SGP4','700-800')} km en validation).</p>
<h3>Architecture 2 : une échelle propre à chaque satellite</h3>
{flow("8 derniers TLE|7 variables", "*÷ échelle s|propre au satellite", "Encodeur|3 couches, 4 têtes", "Tête|c<sub>0</sub>, c<sub>1</sub>, c<sub>2</sub>", "*× échelle s|retour en km")}
<p>L'idée : apprendre une <b>forme d'évolution commune</b> à tous les satellites, et laisser l'échelle gérer l'amplitude. Pour la composante T, l'échelle est la médiane de
|résidu| / (écart entre TLE)² sur les 20 derniers TLE, donc uniquement du passé :</p>
<div class="eq">erreur = s<sub>satellite</sub> × f(historique / s<sub>satellite</sub>, τ)</div>
<p>La requête reçoit aussi les caractéristiques de l'orbite (période, excentricité, inclinaison, traînée). Le nombre de paramètres ne change pas : 160 521. Les 341 exemples des tout premiers jours, sans historique pour calculer l'échelle, sont retirés de l'entraînement.</p>
{perf(["SGP4", "Arch. 1", "Arch. 2"])}
<p class="cap">RMSE 3D en validation, par altitude (km)</p>
{table(["Altitude"] + [a.replace('-', '–') + " km" for a in alts], [[m] + [g(V, m, a) for a in alts] for m in ("SGP4", "Arch. 1", "Arch. 2")], 2)}
<p><b>Analyse.</b> Le défaut visé est corrigé : le modèle bat SGP4 à toutes les altitudes en validation, et le rapport par satellite sur le test passe de {fr(T['Arch. 1']['ratio_sat'],2)} à {fr(T['Arch. 2']['ratio_sat'],2)}.
En revanche, la RMSE globale du test ne s'améliore pas ({fr(T['Arch. 2']['rmse'])} contre {fr(T['Arch. 1']['rmse'])} km). Elle dépend des satellites les plus bas, pour lesquels changer d'échelle ne suffit pas :
il manque une information.</p>"""

    p3 = f"""<h2>Architecture 3 : un historique de 40 jours</h2>
<h3>Pourquoi passer à l'architecture 3 ?</h3>
<p>En validation, l'architecture 2 échoue par périodes : certaines semaines, elle ne fait pas mieux que SGP4. Or la densité de l'atmosphère dépend du Soleil, qui tourne sur lui-même en
27 jours environ vu de la Terre : une région active revient donc régulièrement face à nous. Les données d'entraînement portent cette trace. Le freinage moyen des 20 objets s'inverse vers 13 jours et se ressemble
à nouveau après {peak} à 27 jours (le pic, à {peak} jours, est estimé sur environ huit cycles seulement). <b>Avec 8 TLE (environ 8 jours), le modèle ne peut pas voir ce cycle.</b></p>
<div class="two"><div><p class="cap"><b>Le freinage suit un cycle de 24 à 27 jours</b><br>Coefficient de traînée B*, moyenne des 20 objets, entraînement</p>{ac}</div>
<div><p class="cap"><b>Le gain grandit avec l'horizon</b><br>Erreur sur le test selon le nombre de jours prédits</p>{fig_horizon()}</div></div>
<h3>L'architecture</h3>
{flow("*40 derniers TLE|environ 40 jours", "÷ échelle s|propre au satellite", "Encodeur|3 couches, 4 têtes, 41 jetons", "Tête|c<sub>0</sub>, c<sub>1</sub>, c<sub>2</sub>", "× échelle s|retour en km")}
<p>Tout le reste est identique à l'architecture 2, pour isoler l'effet de l'historique. C'est l'intérêt de l'attention : la requête peut relier directement le TLE d'aujourd'hui à celui d'il y a 27 jours,
sans faire transiter l'information par tous les jours intermédiaires. Le coût est négligeable : 162 569 paramètres, soit 1 % de plus.</p>
<h3>Les résultats</h3>
{perf(["SGP4", "Arch. 2", "Arch. 3"])}
<p class="cap">RMSE 3D sur le test, par altitude (km)</p>
{table(["Altitude"] + [a.replace('-', '–') + " km" for a in alts], [[m] + [g(T, m, a) for a in alts] for m in ("SGP4", "Arch. 2", "Arch. 3")], 2)}
<h3>Analyse</h3>
<ul><li><b>Le gain est net.</b> L'erreur baisse de {fr(T['Arch. 3']['gain_pct'])} % sur le test, et l'intervalle est loin de 0. Il vient des altitudes inférieures à 600 km ; au-dessus, l'architecture 2 fait aussi bien. L'avance sur l'architecture 2 est de
{fr(T['Arch. 2']['rmse']-T['Arch. 3']['rmse'])} km (intervalle : {fr(T['Arch. 3']['vs_prev_km_ci95'][0])} à {fr(T['Arch. 3']['vs_prev_km_ci95'][1])} km).</li>
<li><b>Il est stable.</b> Pris séparément, les cinq modèles donnent de {fr(min(s3))} à {fr(max(s3))} km : tous battent SGP4. Sans l'objet dominant (ELECTRON R/B), le gain reste de 21 % (30,5 contre 38,7 km).</li>
<li><b>La durée compte.</b> Avec 20 TLE au lieu de 40, l'erreur de validation remonte à {fr(l20)} km. C'est cohérent avec un cycle de 27 jours, qu'un historique de 20 jours ne couvre pas,
mais cela ne prouve pas que le réseau utilise précisément ce cycle.</li>
<li><b>Il a un point faible : le très court terme.</b> À 1 jour, il fait un peu moins bien que SGP4 ({fr(T['Arch. 3']['by_dt']['1'])} contre {fr(T['SGP4']['by_dt']['1'])} km). À 7 jours, il gagne
{fr(T['SGP4']['by_dt']['7']-T['Arch. 3']['by_dt']['7'],0)} km ({fr(T['Arch. 3']['by_dt']['7'],0)} contre {fr(T['SGP4']['by_dt']['7'],0)} km). En pratique, on garderait SGP4 seul à 1 jour et le modèle à partir de 2 jours.</li>
<li><b>Il améliore {T['Arch. 3']['sats_better']} objets sur 20.</b> Pour les trois autres (PSLV R/B à 639 km, PEGASUS R/B à 749 km, ENVISAT), il est de 1 à 8 % moins bon que SGP4.</li></ul>"""

    p4 = f"""<h2>Architecture 4 : regarder aussi les autres satellites</h2>
<h3>Pourquoi passer à l'architecture 4 ?</h3>
<p>Tous les satellites traversent la même atmosphère au même moment, et leurs erreurs varient ensemble : leur corrélation médiane est de 0,75 en validation, et encore de 0,69
après correction par l'architecture 2. Il reste donc une information commune. L'idée : si les voisins viennent d'être freinés plus que prévu, le satellite étudié le sera sans doute aussi.</p>
<h3>L'architecture</h3>
{flow("40 derniers TLE|÷ échelle s", "Encodeur|3 couches, 4 têtes", "*Attention croisée|un jeton par autre satellite", "Tête|c<sub>0</sub>, c<sub>1</sub>, c<sub>2</sub>", "× échelle s|retour en km")}
<p>La requête, une fois l'historique lu, interroge 19 jetons, un par autre satellite. Chacun résume ses 8 derniers TLE, tous antérieurs à la date de départ. Un jeton « vide » lui permet de les ignorer.
Le modèle passe à 201 993 paramètres, soit 24 % de plus.</p>
<h3>Les résultats</h3>
{perf(["SGP4", "Arch. 3", "Arch. 4"]).replace(' class=hi', '')}
<p><b>Analyse : l'idée n'a pas fonctionné.</b> L'architecture 4 fait moins bien que la 3 en validation comme sur le test, et son gain n'est pas démontré. Elle est irrégulière : sur la 5<sup>e</sup> semaine du test,
elle atteint {wk('Arch. 4',4)} km contre {wk('SGP4',4)} pour SGP4 et {wk('Arch. 3',4)} pour l'architecture 3. Notre hypothèse est un surapprentissage : les satellites évoluant ensemble, leur état commun
identifie presque la date, et l'entraînement ne compte qu'environ 240 jours. Le réseau peut mémoriser ces jours au lieu d'apprendre une règle générale. Il faudrait plusieurs années de données pour le vérifier.</p>
<h3>Comparaison finale</h3>
{fig_final()}
{table(["Architecture", "Ce qui change", "Ce que l'on apprend"], [
["1. Encodeur simple", "8 TLE, sortie en c<sub>0</sub> + c<sub>1</sub>τ + c<sub>2</sub>τ²", "Quelques objets très bas dominent l'apprentissage"],
["2. Échelle adaptée", "Entrée et sortie à l'échelle du satellite", "Plus équitable entre objets, mais il manque de l'information"],
["3. Historique long", "40 TLE au lieu de 8", "La mémoire longue est le facteur décisif"],
["4. Attention croisée", "Lecture des 19 autres satellites", "Plus de complexité, moins de généralisation"]], 2)}
<h3>Conclusion</h3>
<p>Le modèle retenu est <b>l'architecture 3</b>. La validation la désignait déjà, elle n'a donc pas été choisie d'après le test. La leçon principale : donner au réseau la bonne information
(un historique plus long qu'une rotation du Soleil) a plus compté que de le rendre plus complexe.</p>
<h3>Limites et suites possibles</h3>
<ul><li><b>La « vérité » est un autre TLE</b>, qui a sa propre erreur. Cela pèse surtout à 1 jour.</li>
<li><b>Le test ne couvre que six semaines</b>, près du maximum solaire, avec les mêmes 20 objets qu'à l'entraînement. Rien ne garantit le même gain sur d'autres satellites ou en période calme.</li>
<li><b>Le test de l'architecture 1 a été vu avant de concevoir les suivantes.</b> Leurs choix reposent toutefois sur l'entraînement et la validation.</li>
<li><b>Suites :</b> ajouter les indices d'activité solaire (F10.7, Kp), utiliser plusieurs années de données, tester sur des satellites jamais vus.</li></ul>"""

    html = f"<!doctype html><html lang=fr><meta charset=utf-8><title>Corriger l'erreur de SGP4 avec des Transformers</title><style>{CSS}</style>" + \
        "".join(f"<section class={'tight' if i > 2 else 'std'}>{p}<footer>{i} / 4</footer></section>" for i, p in enumerate((p1, p2, p3, p4), 1))
    OUT.mkdir(exist_ok=True)
    src = OUT / "rapport_transformers.html"
    src.write_text(html)
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={OUT / 'rapport_transformers.pdf'}", src.as_uri()], check=True, capture_output=True, timeout=120)


if __name__ == "__main__":
    main()
