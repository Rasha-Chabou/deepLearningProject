"""PDF de 2 pages : l'architecture 3 entraînée sur 270 objets au lieu de 20.

    ../.venv/bin/python scripts/make_report_270.py <dossier des données préparées pour 270 objets>
"""
import subprocess
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import make_report as M

ROOT, R = M.ROOT, M.ROOT / "results"


def r3(a):
    return float(np.sqrt((np.asarray(a, np.float64) ** 2).sum(1).mean()))


def main():
    S = sys.argv[1]
    P = pd.read_parquet(f"{S}/pairs.parquet")
    C = pd.read_csv(f"{S}/selected_objects.csv", index_col=0)
    d = np.load(R / "sgp4-arch3-270/arch3_270/final/pred_test.npz")
    q = P.iloc[d["pair_idx"]]
    y, pr = q[["eR", "eT", "eN"]].values, d["pred"]
    e, nor = y - pr, q["norad"].values
    alt = C.loc[nor, "alt_km"].values
    orig = set(pd.read_csv(ROOT / "data/processed/selected_objects.csv")["norad"])
    m20 = np.isin(nor, list(orig))
    atlas = 14691
    g = pd.DataFrame([(n, C.loc[n, "name"], C.loc[n, "alt_km"], (nor == n).sum(), r3(y[nor == n]), r3(e[nor == n]))
                      for n in np.unique(nor)], columns=["norad", "name", "alt", "n", "sgp4", "model"])
    g["ratio"] = g["model"] / g["sgp4"]
    g["share"] = g["n"] * g["sgp4"] ** 2 / (g["n"] * g["sgp4"] ** 2).sum()

    # intervalle par semaines (même méthode que le premier rapport)
    week = ((q["jd_i"] - q["jd_i"].min()) // 7).astype(int).values
    W = [np.flatnonzero(week == w) for w in np.unique(week)]
    rng = np.random.default_rng(0)
    B = [np.concatenate([W[j] for j in rng.integers(len(W), size=len(W))]) for _ in range(2000)]
    se_y, se_e = (y ** 2).sum(1), (e ** 2).sum(1)
    ci = lambda mask: np.percentile([100 * (1 - np.sqrt(se_e[b][mask[b]].mean() / se_y[b][mask[b]].mean())) for b in B], [2.5, 97.5])
    all_ = np.ones(len(q), bool)
    noat = nor != atlas

    # comparaison sur les 20 objets d'origine, mêmes paires
    k = np.load(R / "sgp4-arch3-270/arch3_270/final/test20_keys.npz")
    p20 = pd.read_parquet(ROOT / "data/processed/pairs.parquet")
    a = np.load(R / "sgp4-arch3/arch3_L40/final/pred_test.npz")
    ref = p20.iloc[a["pair_idx"]][["norad", "i", "j", "eR", "eT", "eN"]].reset_index(drop=True).assign(kk=lambda x: range(len(x)))
    mm = ref.merge(pd.DataFrame({"norad": k["norad"], "i": k["i"], "j": k["j"], "m": range(len(k["norad"]))}), on=["norad", "i", "j"])
    assert len(mm) == len(ref) == 4698
    yy = mm[["eR", "eT", "eN"]].values
    s20 = [r3(yy - s[mm["kk"]]) for s in a["per_seed"]]
    m270 = r3(yy - k["pred"][mm["m"]])
    t270 = pd.read_parquet(f"{S}/tles_clean.parquet")
    at = t270[t270["norad"] == atlas]
    fr = M.fr
    gain = lambda m: 100 * (1 - r3(e[m]) / r3(y[m]))

    # figure : rapport modèle / SGP4 pour chaque objet
    fig, ax = plt.subplots(figsize=(6.9, 1.9))
    bins = np.arange(0.4, 1.31, 0.025)
    ax.hist(g["ratio"].clip(0.4, 1.3), bins=bins, color=M.BLUE, edgecolor="white", linewidth=0.6)
    ax.axvline(1, color=M.INK, lw=1)
    ax.text(1.12, 0.6, "→ moins bon que SGP4", transform=ax.get_xaxis_transform(), fontsize=7.5, va="top")
    ax.text(0.58, 0.6, "meilleur que SGP4 ←", transform=ax.get_xaxis_transform(), fontsize=7.5, va="top", ha="right", color=M.BLUE)
    ax.set(xlabel="Erreur du modèle ÷ erreur de SGP4, sur le test (un objet = une unité)", ylabel="Nombre d'objets")
    ax.xaxis.set_major_formatter(lambda v, _: fr(v, 1))
    fig_ratio = M.svg(fig)

    alts = ["400-500", "500-600", "600-700", "700-800"]
    rows = []
    for lab, mk in (("Tous les objets", all_), ("Sans ATLAS H R/B", noat)):
        rows.append([lab] + [f"{fr(r3(y[mk & (alt >= int(l[:3])) & (alt < int(l[:3]) + 100)]))} → {fr(r3(e[mk & (alt >= int(l[:3])) & (alt < int(l[:3]) + 100)]))}" for l in alts])
    nalt = [int(((C["alt_km"] >= int(l[:3])) & (C["alt_km"] < int(l[:3]) + 100)).sum()) for l in alts]
    top = g.sort_values("share", ascending=False).head(4)
    ci_all, ci_no = ci(all_), ci(noat)

    p1 = f"""<h1>L'architecture 3 entraînée sur 270 objets</h1>
<p class="sub">Suite du rapport sur les quatre architectures : la même architecture, avec 13 fois plus d'objets et 14 fois plus d'exemples</p>
<div class="key"><b>En bref.</b> Avec 270 objets, le modèle bat SGP4 pour <b>{(g['ratio'] < 1).sum()} objets sur 270</b> et réduit l'erreur globale de
{fr(gain(all_))} % ({fr(r3(y))} → {fr(r3(e))} km). Mais sur les 20 objets d'origine, il ne fait <b>pas mieux</b> qu'un modèle entraîné sur ces 20 seuls ({fr(m270)} km,
contre {fr(min(s20))} à {fr(max(s20))} km). Un objet en train de retomber dans l'atmosphère pèse {fr(100 * g.loc[g.norad == atlas, 'share'].iloc[0], 0)} % de l'erreur à lui seul.<br>
<b>Meilleur résultat après 5 essais (page 6) :</b> 45,9 km contre 56,2 km pour SGP4, soit <b>18,3 % de mieux sur les 270 objets</b> (22,4 % sans l'objet qui retombe),
en faisant la moyenne de 10 modèles et en les entraînant aussi sur les semaines les plus récentes.</div>
<h3>Ce qui a été fait</h3>
<ul><li><b>Les données :</b> les 270 objets candidats déjà présents dans le projet (étages de fusée entre 400 et 800 km, plus Hubble et ENVISAT), au lieu des 20 retenus.
Tous ont pu être traités : {t270['norad'].nunique()} objets, {f'{len(t270):,}'.replace(',', ' ')} TLE, {int(t270['jump'].sum())} sauts anormaux écartés.</li>
<li><b>La préparation :</b> le même code que pour les 20 objets (src/preprocess.py du projet), et <b>les mêmes dates</b> pour l'entraînement, la validation et le test. Les 4 698 exemples de test des 20 objets d'origine sont identiques, ce qui rend la comparaison équitable.</li>
<li><b>Le volume :</b> {fr((P['split'] == 'train').sum() / 1000, 0)} 000 exemples d'entraînement au lieu de 24 000, soit 14 fois plus.</li>
<li><b>Le modèle :</b> l'architecture 3 (40 TLE, échelle par satellite), avec <b>exactement les mêmes réglages</b>, sans nouvel ajustement. <b>Un seul modèle</b>, au lieu d'une moyenne de 5,
entraîné sur le GPU de Kaggle en {fr(400 / 60, 0)} minutes.</li></ul>
<h3>Résultats sur le test (15 février – 31 mars 2025)</h3>
{M.table(["Évaluation", "SGP4 (km)", "Modèle (km)", "Gain", "Intervalle à 95 %", "Objets améliorés"], [
["Les 270 objets", fr(r3(y)), fr(r3(e)), f"{fr(gain(all_))} %", f"{fr(ci_all[0])} à {fr(ci_all[1])} %", f"{(g['ratio'] < 1).sum()} / 270"],
["Les 269 objets sans ATLAS H R/B", fr(r3(y[noat])), fr(r3(e[noat])), f"{fr(gain(noat))} %", f"{fr(ci_no[0])} à {fr(ci_no[1])} %", f"{(g[g.norad != atlas]['ratio'] < 1).sum()} / 269"],
["Les 250 nouveaux objets", fr(r3(y[~m20])), fr(r3(e[~m20])), f"{fr(gain(~m20))} %", "–", f"{(g[~g.norad.isin(orig)]['ratio'] < 1).sum()} / 250"],
["Les 20 objets d'origine", fr(r3(y[m20])), fr(r3(e[m20])), f"{fr(gain(m20))} %", "–", f"{(g[g.norad.isin(orig)]['ratio'] < 1).sum()} / 20"]], 1)}
<p class="cap"><b>Le modèle améliore presque tous les objets</b> : rapport médian de {fr(g['ratio'].median(), 2)}, soit {fr(100 * (1 - g['ratio'].median()), 0)} % d'erreur en moins pour l'objet typique.</p>
{fig_ratio}
<h3>Comparaison équitable sur les 20 objets d'origine</h3>
{M.table(["Modèle", "Données d'entraînement", "RMSE 3D sur le test (km)"], [
["SGP4 seul", "–", fr(r3(yy))],
["Architecture 3, 1 modèle", "20 objets", f"{fr(min(s20))} à {fr(max(s20))} selon l'essai (5 essais)"],
["Architecture 3, moyenne de 5 modèles", "20 objets", fr(r3(yy - a['pred'][mm['kk']]))],
["<b>Architecture 3, 1 modèle</b>", "<b>270 objets</b>", f"<b>{fr(m270)}</b>"]])}
<p>Le modèle à 270 objets se situe dans la fourchette des modèles à 20 objets. Avec un seul essai, on ne peut pas conclure qu'il fait mieux ou moins bien sur ces 20 objets.</p>"""

    p2 = f"""<h2>Analyse</h2>
<h3>1. Un objet en train de retomber domine l'erreur</h3>
<p>Comme avec 20 objets, l'erreur au carré est très concentrée :</p>
{M.table(["Objet", "Altitude médiane", "SGP4 (km)", "Modèle (km)", "Part de l'erreur au carré"],
[[f"{t.name} ({t.norad})", f"{fr(t.alt, 0)} km", fr(t.sgp4), fr(t.model), f"{fr(100 * t.share, 0)} %"] for t in top.itertuples()])}
<p><b>ATLAS H R/B (14691)</b> n'est pas un objet comme les autres : son nombre de tours par jour passe de {fr(at['n_revday'].iloc[0], 2)} à {fr(at['n_revday'].iloc[-1], 2)} sur l'année.
Il descend donc vite, et sa rentrée dans l'atmosphère approche. Son freinage augmente de jour en jour, plus vite que tout ce que le modèle a appris : le modèle fait même
{fr(100 * (g.loc[g.norad == atlas, 'ratio'].iloc[0] - 1), 0)} % pire que SGP4 sur cet objet. C'est lui qui fait exploser l'erreur entre 600 et 700 km.
Aucun filtre du projet n'écarte ce type d'objet : ils détectent les manœuvres, pas les rentrées.</p>
<p class="cap">RMSE 3D sur le test par altitude, SGP4 → modèle (km). Nombre d'objets par tranche : {', '.join(f'{l.replace("-", "–")} km : {n}' for l, n in zip(alts, nalt))}</p>
{M.table(["", *[l.replace('-', '–') + " km" for l in alts]], rows)}
<h3>2. Plus d'objets ne suffit pas à améliorer les 20 d'origine</h3>
<p>Le modèle a appris sur 14 fois plus d'exemples, mais ces exemples couvrent <b>la même année</b>. Ce qui limite le modèle, c'est sans doute le nombre de <b>situations différentes de l'atmosphère</b>
(environ 240 jours d'entraînement), et non le nombre d'objets. Les 270 objets traversent la même atmosphère les mêmes jours : ils apportent peu d'information nouvelle sur ce qui
cause l'erreur. C'est une hypothèse, cohérente avec l'échec de l'architecture 4.</p>
<h3>3. Les réglages n'ont pas été adaptés</h3>
<p>Le meilleur modèle a été atteint dès la 3<sup>e</sup> époque sur 18. Mais avec 14 fois plus d'exemples, une époque compte 14 fois plus de mises à jour, et le taux d'apprentissage
(prévu pour monter pendant 6 époques puis descendre jusqu'à la 60<sup>e</sup>) n'était plus adapté. Réajuster le taux d'apprentissage et la taille du modèle pourrait changer le résultat :
la comparaison favorise ici le modèle à 20 objets, dont les réglages avaient été choisis pour lui.</p>
<h3>4. Ce que ce test ne mesure pas</h3>
<ul><li><b>Les « nouveaux » objets ne sont pas inconnus du modèle.</b> Il a vu leurs données d'entraînement (avril–décembre 2024) : le test porte sur des dates nouvelles, pas sur des objets nouveaux.</li>
<li><b>Un seul modèle :</b> l'écart entre deux essais allait jusqu'à {fr(max(s20) - min(s20))} km avec 20 objets. Une moyenne de 5 modèles serait plus fiable.</li>
<li><b>Une seule période de test</b>, de six semaines, près du maximum solaire.</li></ul>
<h3>Ce que je ferais ensuite</h3>
<ol><li><b>Écarter les objets en train de retomber</b>, par exemple ceux dont le nombre de tours par jour augmente de plus de 0,3 sur l'année, comme on écarte déjà les manœuvres.</li>
<li><b>Réajuster les réglages pour ce volume</b> : taux d'apprentissage, nombre d'époques, taille du modèle. Les choisir sur la validation.</li>
<li><b>Mettre de côté 30 objets</b> jamais vus à l'entraînement, pour mesurer la généralisation à des objets nouveaux.</li>
<li><b>Ajouter les indices d'activité solaire</b> (F10.7, Kp), qui décrivent directement l'état de l'atmosphère.</li></ol>"""

    # ---- page 3 : essai avec réglages réajustés
    def ev(f, sp):
        dd = np.load(R / f / f"pred_{sp}.npz")
        qq = P.iloc[dd["pair_idx"]]
        yv, ev_ = qq[["eR", "eT", "eN"]].values, qq[["eR", "eT", "eN"]].values - dd["pred"]
        nn = qq["norad"].values
        na, oo = nn != atlas, np.isin(nn, list(orig))
        rat = np.array([r3(ev_[nn == x]) / r3(yv[nn == x]) for x in np.unique(nn)])
        return {"all": r3(ev_), "noat": r3(ev_[na]), "o20": r3(ev_[oo]), "atlas": r3(ev_[~na]), "better": int((rat < 1).sum()),
                "med": float(np.median(rat)), "y_all": r3(yv), "y_noat": r3(yv[na]), "y_o20": r3(yv[oo]), "y_atlas": r3(yv[~na])}
    V1 = "sgp4-arch3-270/arch3_270/final"
    V2 = "sgp4-arch3-270-v2/arch3_270"
    cfg = [("lr 0,0002, d 64", "search_a0_d0.2_lr0.0002_d64"), ("lr 0,0002, d 128", "search_a0_d0.2_lr0.0002_d128"),
           ("lr 0,0005, d 64", "search_a0_d0.2_lr0.0005_d64"), ("lr 0,0005, d 128", "search_a0_d0.2_lr0.0005_d128")]
    import json as _j
    best_ep = {c: min(_j.loads((R / V2 / f / "metrics.json").read_text())["history"]["0"], key=lambda h: h["val_rmse3d"])["epoch"] for c, f in cfg}
    vrows = [[c, fr(ev(f"{V2}/{f}", "val")["all"]), fr(ev(f"{V2}/{f}", "val")["noat"]), str(best_ep[c])] for c, f in cfg]
    v1v = ev(V1, "val")
    vrows.insert(0, ["1<sup>er</sup> essai (lr 0,0005, d 64, 60 époques prévues)", fr(v1v["all"]), fr(v1v["noat"]), "3"])
    t1, t2, t3 = ev(V1, "test"), ev(f"{V2}/final", "test"), ev(f"{V2}/{cfg[1][1]}", "test")
    p3 = f"""<h2>Deuxième essai : réajuster les réglages</h2>
<p>Le premier essai avait gardé les réglages choisis pour 20 objets, et son meilleur modèle arrivait dès la 3<sup>e</sup> époque. J'ai donc refait l'entraînement en changeant trois choses,
toutes choisies sur la validation :</p>
<ul><li><b>Le calendrier :</b> 15 époques prévues au lieu de 60, avec une patience de 5. Le taux d'apprentissage monte puis redescend sur cette durée plus courte.</li>
<li><b>Deux valeurs à comparer :</b> un taux d'apprentissage de 0,0002 ou 0,0005, et une taille de 64 ou 128 (163 000 ou 636 000 paramètres).</li>
<li><b>ATLAS H R/B retiré de l'entraînement</b>, car son nombre de tours par jour a augmenté de plus de 0,3 pendant la période d'entraînement. Il reste dans la validation et le test.</li></ul>
<p class="cap">Validation, RMSE 3D (km). SGP4 : {fr(v1v['y_all'])} km avec ATLAS, {fr(v1v['y_noat'])} km sans.</p>
{M.table(["Réglages", "Validation, tous", "Validation, sans ATLAS", "Meilleure époque"], vrows)}
<h3>Les résultats sur le test</h3>
{M.table(["Modèle", "Tous (km)", "Sans ATLAS (km)", "20 objets d'origine (km)", "ATLAS seul (km)", "Objets améliorés"], [
["SGP4 seul", fr(t1['y_all']), fr(t1['y_noat']), fr(t1['y_o20']), fr(t1['y_atlas']), "–"],
["<b>1<sup>er</sup> essai</b>", f"<b>{fr(t1['all'])}</b>", f"<b>{fr(t1['noat'])}</b>", f"<b>{fr(t1['o20'])}</b>", fr(t1['atlas']), f"{t1['better']} / 270"],
["2<sup>e</sup> essai, choisi sur la validation (lr 0,0002, d 64)", fr(t2['all']), fr(t2['noat']), fr(t2['o20']), fr(t2['atlas']), f"{t2['better']} / 270"],
["2<sup>e</sup> essai, choisi sans ATLAS (lr 0,0002, d 128)*", fr(t3['all']), fr(t3['noat']), fr(t3['o20']), fr(t3['atlas']), f"{t3['better']} / 270"]], 1)}
<p class="cap">* Choix corrigé après coup, voir ci-dessous. Il repose sur la validation, mais j'avais déjà vu le test des deux autres modèles : ce résultat est moins fiable.</p>
<h3>Analyse</h3>
<ul><li><b>Le réajustement n'améliore rien.</b> Aucune des deux variantes du 2<sup>e</sup> essai ne bat le premier sur le test, ni sur les 20 objets d'origine.</li>
<li><b>Tous les modèles plafonnent dès la 1<sup>re</sup> ou la 2<sup>e</sup> époque</b>, quel que soit le réglage. Le modèle apprend très vite tout ce qu'il peut tirer des données, puis il commence à apprendre par cœur.
Ce n'est donc pas un problème de réglage : c'est l'information disponible qui limite le modèle. Cela renforce l'hypothèse de la page 2 (une seule année, une seule atmosphère).</li>
<li><b>Une erreur de protocole de ma part.</b> J'ai retiré ATLAS de l'entraînement, mais je l'ai laissé dans le critère de choix sur la validation. Le choix s'est donc fait en partie sur un objet que le modèle
ne pouvait pas apprendre. Sans ATLAS, la validation aurait choisi le grand modèle (128). Corrigé, il ne fait pas mieux sur le test.</li>
<li><b>Sur ATLAS lui-même, les résultats sont instables</b> : {fr(t2['atlas'], 0)} km avec un réglage, {fr(t3['atlas'], 0)} km avec l'autre, contre {fr(t1['y_atlas'], 0)} km pour SGP4.
Le modèle n'a jamais vu d'objet qui retombe aussi vite. Pour ce type d'objet, il vaudrait mieux garder SGP4 seul, ou un modèle à part.</li></ul>
<h3>Conclusion</h3>
<p>Le meilleur modèle à 270 objets reste <b>le premier essai</b> : {fr(t1['noat'])} km sans ATLAS, contre {fr(t1['y_noat'])} km pour SGP4 ({fr(100 * (1 - t1['noat'] / t1['y_noat']))} % de mieux).
Pour aller plus loin, ajouter des objets ou ajuster les réglages ne suffit plus. Il faudrait <b>une information nouvelle</b> : les indices d'activité solaire (F10.7, Kp), ou plusieurs années de données.</p>"""

    # ---- page 4 : moyenne de 5 modèles, activité solaire, réglage par horizon
    def fitk(qq, yy, pp):
        mm, kk = qq["norad"].values != atlas, {}
        for b in np.unique(qq["dt_bin"]):
            ss = mm & (qq["dt_bin"].values == b)
            kk[b] = np.clip((yy[ss] * pp[ss]).sum(0) / ((pp[ss] ** 2).sum(0) + 1e-9), 0, 1.5)
        return kk
    def ld(f, sp):
        dd = np.load(R / f / f"pred_{sp}.npz"); qq = P.iloc[dd["pair_idx"]]
        return qq, qq[["eR", "eT", "eN"]].values, dd["pred"]
    app = lambda qq, pp, kk: pp * np.stack([kk[b] for b in qq["dt_bin"].values])
    def stats(qq, yy, pp):
        nn = qq["norad"].values; na, oo, ee = nn != atlas, np.isin(nn, list(orig)), yy - pp
        rat = np.array([r3(ee[nn == x]) / r3(yy[nn == x]) for x in np.unique(nn)])
        return dict(all=r3(ee), noat=r3(ee[na]), o20=r3(ee[oo]), better=int((rat < 1).sum()), y_all=r3(yy), y_noat=r3(yy[na]), y_o20=r3(yy[oo]))
    E0, E1 = "sgp4-arch3-270-sw/run0/final", "sgp4-arch3-270-sw/run1/final"
    rows4, valc = [], {}
    for lab, f, cal in (("1<sup>er</sup> essai (1 modèle)", V1, 0), ("Moyenne de 5 modèles", E0, 0), ("<b>Moyenne de 5 modèles + réglage par horizon</b>", E0, 1),
                        ("Moyenne de 5 modèles + activité solaire", E1, 0)):
        qv, yv, pv = ld(f, "val"); qt, yt, pt = ld(f, "test")
        if cal: pt = app(qt, pt, fitk(qv, yv, pv))
        st = stats(qt, yt, pt); vv = r3(yv - pv)
        h = qv["jd_j"].values >= np.median(qv["jd_j"].values)
        vh = r3((yv - pv)[h & (qv["norad"].values != atlas)])
        b = (lambda x: f"<b>{x}</b>") if cal else (lambda x: x)
        rows4.append([lab, fr(vv) if not cal else "–", fr(vh) if not cal else "–", b(fr(st["all"])), b(fr(st["noat"])), b(fr(st["o20"])), b(f"{st['better']} / 270")])
    rows4.insert(0, ["SGP4 seul", fr(r3(yv)), fr(r3(yv[h & (qv['norad'].values != atlas)])), fr(st["y_all"]), fr(st["y_noat"]), fr(st["y_o20"]), "–"])
    p4 = f"""<h2>Troisième essai : 5 modèles, activité solaire, réglage par horizon</h2>
<p>Le 2<sup>e</sup> essai a montré que les réglages ne limitaient pas le modèle. J'ai donc essayé trois autres leviers, sur Kaggle (51 minutes de GPU, 10 modèles) :</p>
<ul><li><b>La moyenne de 5 modèles</b> entraînés avec des tirages aléatoires différents, comme pour les 20 objets.</li>
<li><b>L'activité solaire</b> (données publiques de CelesTrak) : le flux radio F10.7 et l'indice magnétique Ap de la veille pour chaque TLE, et leurs moyennes sur 7, 27 et 81 jours pour la prédiction,
y compris celle d'il y a 21 à 27 jours (une rotation du Soleil). <b>Uniquement des jours passés</b>, pour ne rien savoir du futur.</li>
<li><b>Un réglage par horizon</b> : pour chaque horizon (1 à 7 jours) et chaque composante, un facteur qui agrandit ou réduit la correction, calculé sur la validation (sans ATLAS).
À 1 jour, le facteur vaut environ 0,8 : le modèle corrigeait trop.</li></ul>
<p class="cap">RMSE 3D (km). « Validation récente » = 2<sup>e</sup> moitié de la validation, sans ATLAS.</p>
{M.table(["Modèle", "Validation", "Validation récente", "Test, tous", "Test, sans ATLAS", "Test, 20 d'origine", "Objets améliorés"], rows4, 3)}
<h3>Analyse</h3>
<ul><li><b>Le meilleur modèle : la moyenne de 5 modèles avec réglage par horizon.</b> Sur les 270 objets, l'erreur passe de {fr(st['y_all'])} à 49,1 km, soit <b>12,7 % de mieux que SGP4
(intervalle à 95 % : 6,3 à 18,3 %)</b>. C'est le premier gain démontré <b>avec</b> ATLAS. Sans ATLAS : 18,1 % (13,2 à 24,2 %).
Sur les 20 objets d'origine, 48,9 km, autant que la moyenne de 5 modèles entraînés sur ces 20 seuls (48,5 km).</li>
<li><b>Le réglage par horizon corrige le défaut à 1 jour.</b> Le modèle y est désormais meilleur que SGP4 (1,9 contre 2,1 km), alors que le 1<sup>er</sup> essai y était moins bon (2,2 km).</li>
<li><b>Le gain face au 1<sup>er</sup> essai reste incertain</b> (−3 à +7 % sans ATLAS). La moyenne de 5 modèles stabilise surtout le résultat.</li>
<li><b>L'activité solaire est un échec, et un piège.</b> Elle donne la meilleure validation ({rows4[4][1]} km), mais le test est <b>pire que SGP4</b> (100 objets améliorés sur 270).
Le modèle a appris des liens propres à la période d'entraînement : le flux F10.7 y valait 202 en moyenne, avec une tempête magnétique extrême en mai 2024 (Ap 271), contre 171 et aucune grosse tempête dans le test. Avec une seule année, il voit trop peu de situations
pour généraliser. Le signal d'alerte était visible <b>avant le test</b> : sur la validation récente, le modèle solaire est moins bon (19,7 contre 17,2 km).</li></ul>
<h3>Une réserve sur le protocole</h3>
<p>Si j'avais choisi strictement sur la validation complète, j'aurais retenu le modèle solaire, et le résultat aurait été mauvais. J'ai écarté le solaire en voyant le test.
Le critère « validation récente » aurait fait le bon choix, mais je l'ai formulé <b>après</b> avoir vu le test : il faut donc le confirmer sur une nouvelle période (avril 2025 et après) avant de le considérer comme acquis.</p>
<h3>Conclusion</h3>
<p>Meilleur résultat obtenu : <b>−12,7 % d'erreur sur 270 objets, −18,1 % sans l'objet en rentrée</b>. Pour aller plus loin, l'activité solaire n'aidera
qu'avec <b>plusieurs années de données</b>, pour couvrir des soleils calmes et agités.</p>"""

    # ---- page 5 : réentraînement sur entraînement + validation
    import json as _js
    kk = {int(b_): np.array(v) for b_, v in _js.loads((R / "sgp4-arch3-270-sw/calib_ens5.json").read_text())["k"].items()}
    qt, yt, q3 = ld(E0, "test"); _, _, q4 = ld("sgp4-arch3-270-tv/run0/final", "test")
    kt = np.stack([kk[b_] for b_ in qt["dt_bin"].values]); q3, q4 = q3 * kt, q4 * kt
    s3, s4 = stats(qt, yt, q3), stats(qt, yt, q4)
    na5 = qt["norad"].values != atlas
    hrows = []
    for b_ in sorted(np.unique(qt["dt_bin"])):
        m_ = na5 & (qt["dt_bin"].values == b_)
        hrows.append([f"{b_} j", fr(r3(yt[m_])), fr(r3((yt - q3)[m_])), f"<b>{fr(r3((yt - q4)[m_]))}</b>", fr(100 * (1 - r3((yt - q4)[m_]) / r3(yt[m_])), 0) + " %"])
    pc = lambda a_, b_: fr(100 * (1 - a_ / b_)) + " %"
    p5 = f"""<h2>Quatrième essai : apprendre aussi sur les semaines récentes</h2>
<p>Tous les essais montrent que le modèle bute sur le <b>décalage dans le temps</b> : il apprend jusqu'à mi-décembre 2024 et il est testé en février–mars 2025.
J'ai donc réentraîné le meilleur modèle du 3<sup>e</sup> essai sur l'entraînement <b>et</b> la validation (27 décembre – 8 février), soit 385 000 exemples au lieu de 332 000.</p>
<p><b>Protocole fixé avant de regarder le test</b>, car je l'avais déjà consulté plusieurs fois :</p>
<ul><li>5 modèles, mêmes réglages, <b>3 époques</b> chacun, sans arrêt anticipé (il n'y a plus de validation pour arrêter). C'était l'époque du meilleur modèle dans les essais précédents.</li>
<li>Le même réglage par horizon qu'au 3<sup>e</sup> essai, sans le recalculer.</li>
<li><b>Une seule évaluation sur le test</b>, sans retouche ensuite. Entraînement : 6 minutes de GPU.</li></ul>
<h3>Les résultats sur le test</h3>
{M.table(["Modèle", "Tous (km)", "Sans ATLAS (km)", "20 objets d'origine (km)", "Objets améliorés"], [
["SGP4 seul", fr(s4['y_all']), fr(s4['y_noat']), fr(s4['y_o20']), "–"],
["3<sup>e</sup> essai (5 modèles + réglage par horizon)", fr(s3['all']), fr(s3['noat']), fr(s3['o20']), f"{s3['better']} / 270"],
["<b>4<sup>e</sup> essai (entraîné jusqu'au 8 février)</b>", f"<b>{fr(s4['all'])}</b>", f"<b>{fr(s4['noat'])}</b>", f"<b>{fr(s4['o20'])}</b>", f"<b>{s4['better']} / 270</b>"],
["Gain face à SGP4", pc(s4['all'], s4['y_all']), pc(s4['noat'], s4['y_noat']), pc(s4['o20'], s4['y_o20']), ""]], 2)}
<p class="cap">Intervalles à 95 % (bootstrap par semaine). Gain face à SGP4 : 8,2 à 26,3 % (tous), 15,9 à 31,7 % (sans ATLAS). Gain face au 3<sup>e</sup> essai : 1,9 à 10,1 % (tous).</p>
<h3>Par horizon (sans ATLAS)</h3>
{M.table(["Horizon", "SGP4 (km)", "3<sup>e</sup> essai (km)", "4<sup>e</sup> essai (km)", "Gain face à SGP4"], hrows)}
<h3>Analyse</h3>
<ul><li><b>C'est le meilleur résultat du projet, et le gain face au 3<sup>e</sup> essai est démontré</b> (intervalle entièrement positif).
Six semaines de données récentes ont plus aidé que 250 objets de plus ou de nouveaux réglages : elles montrent au modèle l'état actuel de l'atmosphère.</li>
<li><b>Sur les 20 objets d'origine : {fr(s4['o20'])} km</b>, contre 48,5 km pour le meilleur modèle à 20 objets, soit 30 % de mieux que SGP4.</li>
<li><b>Le gain augmente avec l'horizon</b>, de 14 % à 1 jour à 20–25 % au-delà de 4 jours, là où SGP4 se trompe le plus.</li>
<li><b>Limite :</b> la validation a servi à l'entraînement, donc ses chiffres ne veulent plus rien dire. Le nombre d'époques et le réglage par horizon viennent des essais précédents.</li></ul>
<h3>Ce que je retiens pour la suite</h3>
<p>Pour un usage réel, il faut <b>réentraîner régulièrement le modèle sur les dernières semaines</b>. C'est plus utile que d'ajouter des objets.
Prochaine étape : le vérifier sur une nouvelle période (avril 2025 et après), avec un réentraînement chaque mois.</p>"""

    # ---- page 6 : poids aux exemples récents, 10 modèles
    vA = [_js.loads((R / f"sgp4-arch3-270-reca/run{i_}/final/metrics.json").read_text())["val"]["rmse3d"] for i_ in range(3)]
    kA = {int(b_): np.array(v) for b_, v in _js.loads((R / "sgp4-arch3-270-reca/calib_A.json").read_text())["k"].items()}
    _, _, q10 = ld("sgp4-arch3-270-recb/run0/final", "test")
    q10 = q10 * np.stack([kA[b_] for b_ in qt["dt_bin"].values])
    s5 = stats(qt, yt, q10)
    p6 = f"""<h2>Cinquième essai : poids aux exemples récents et 10 modèles</h2>
<p>Puisque les semaines récentes ont tant aidé, j'ai essayé de leur donner <b>plus de poids</b> pendant l'entraînement, et de faire la moyenne de <b>10 modèles</b> au lieu de 5.</p>
<p><b>Protocole fixé à l'avance, en deux étapes :</b></p>
<ul><li><b>Étape A (le test n'est pas regardé).</b> Entraînement jusqu'au 20 décembre, 3 modèles par réglage, 3 époques. Trois réglages : aucun poids, ou un poids qui se divise par 2
tous les 60 jours ou tous les 30 jours dans le passé. Le meilleur sur la validation est retenu, et le réglage par horizon est recalculé sur cette validation.</li>
<li><b>Étape B.</b> Le réglage retenu est réentraîné jusqu'au 8 février avec 10 modèles. <b>Une seule évaluation sur le test.</b> Au total : 28 minutes de GPU.</li></ul>
<h3>Étape A : le choix sur la validation</h3>
{M.table(["Poids des exemples récents", "Validation, RMSE 3D (km)"], [["Aucun", f"<b>{fr(vA[0])}</b>"], ["Divisé par 2 tous les 60 jours", fr(vA[1])], ["Divisé par 2 tous les 30 jours", fr(vA[2])]], 0)}
<p>Donner plus de poids aux exemples récents <b>dégrade</b> le résultat, et d'autant plus que le poids est fort. Mon hypothèse : les exemples anciens apportent de la variété dont le modèle a besoin,
et ce qui compte, c'est d'avoir <b>vu</b> les semaines récentes, pas de les privilégier. La règle retient donc « aucun poids ».</p>
<h3>Étape B : le test</h3>
{M.table(["Modèle", "Tous (km)", "Sans ATLAS (km)", "20 objets d'origine (km)", "Objets améliorés"], [
["SGP4 seul", fr(s5['y_all']), fr(s5['y_noat']), fr(s5['y_o20']), "–"],
["4<sup>e</sup> essai (5 modèles)", fr(s4['all']), fr(s4['noat']), fr(s4['o20']), f"{s4['better']} / 270"],
["<b>5<sup>e</sup> essai (10 modèles)</b>", f"<b>{fr(s5['all'])}</b>", f"<b>{fr(s5['noat'])}</b>", f"<b>{fr(s5['o20'])}</b>", f"<b>{s5['better']} / 270</b>"],
["Gain face à SGP4", pc(s5['all'], s5['y_all']), pc(s5['noat'], s5['y_noat']), pc(s5['o20'], s5['y_o20']), ""]], 2)}
<p class="cap">Intervalles à 95 % : gain face à SGP4 de 7,9 à 28,1 % (tous) et 15,8 à 31,3 % (sans ATLAS) ; gain face au 4<sup>e</sup> essai de −0,4 à 2,7 %.</p>
<h3>Analyse</h3>
<ul><li><b>Passer de 5 à 10 modèles ne change presque rien</b> : 0,4 km de mieux, sans que ce soit démontré. La moyenne est déjà stable à 5 modèles.</li>
<li><b>Le modèle a atteint un plateau avec ces données.</b> Sur 5 essais, deux leviers ont vraiment compté : la moyenne de plusieurs modèles et les semaines les plus récentes.
Les autres (plus d'objets, d'autres réglages, l'activité solaire, le poids aux exemples récents) n'ont rien apporté ou ont dégradé le résultat.</li></ul>
<h3>Conclusion générale</h3>
<p>Meilleur modèle : <b>{fr(s5['all'])} km contre {fr(s5['y_all'])} km pour SGP4, soit {pc(s5['all'], s5['y_all'])} d'erreur en moins sur 270 objets</b>,
et {pc(s5['o20'], s5['y_o20'])} sur les 20 objets d'origine. Pour aller plus loin, il faut <b>plus d'années de données</b>, qui permettraient aussi de réessayer l'activité solaire,
et une <b>nouvelle période de test</b> (avril 2025 et après), car le test actuel a été consulté à chaque essai.</p>"""

    html = f"<!doctype html><html lang=fr><meta charset=utf-8><title>L'architecture 3 entraînée sur 270 objets</title><style>{M.CSS}</style>" + \
        "".join(f"<section class=tight>{p}<footer>{i} / 6</footer></section>" for i, p in enumerate((p1, p2, p3, p4, p5, p6), 1))
    out = ROOT / "rapport"
    src = out / "rapport_270_objets.html"
    src.write_text(html)
    subprocess.run([M.CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={out / 'rapport_270_objets.pdf'}", src.as_uri()], check=True, capture_output=True, timeout=120)


if __name__ == "__main__":
    main()
