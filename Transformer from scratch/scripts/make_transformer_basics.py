"""PDF en français : les bases d'un Transformer, puis le parallèle avec notre modèle SGP4.

    ../.venv/bin/python scripts/make_transformer_basics.py   ->  rapport/transformer_bases.pdf
"""
import subprocess

import make_report as M

BLUE, INK, MUTED, LINE, FILL, ORANGE, SOFT = "#2a66c8", "#1c2430", "#5b6472", "#8d949e", "#eef3fc", "#d9822b", "#f4f5f7"


def box(x, y, w, h, title, sub=(), fill="#fff", stroke=LINE, size=13):
    sub = [sub] if isinstance(sub, str) and sub else list(sub)
    s = f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="7" fill="{fill}" stroke="{stroke}" stroke-width="1.4"/>'
    lines = [title] + sub
    for i, t in enumerate(lines):
        yy = y + h / 2 + (i - (len(lines) - 1) / 2) * (size + 3) + size * 0.35
        s += (f'<text x="{x + w / 2}" y="{yy}" text-anchor="middle" font-size="{size if i == 0 else size - 2}" '
              f'font-weight="{700 if i == 0 else 400}" fill="{INK if i == 0 else MUTED}">{t}</text>')
    return s


def arrow(x1, y1, x2, y2, col=LINE, w=1.6):
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{col}" stroke-width="{w}" marker-end="url(#ah)"/>'


def text(x, y, t, size=12, col=MUTED, anchor="start", weight=400):
    return f'<text x="{x}" y="{y}" font-size="{size}" fill="{col}" text-anchor="{anchor}" font-weight="{weight}">{t}</text>'


def svg(w, h, body):
    d = (f'<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
         f'<path d="M0,0 L10,5 L0,10 z" fill="{LINE}"/></marker></defs>')
    return f'<svg viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg" font-family="Arial">{d}{body}</svg>'


# ---------- Schéma 1 : un Transformer classique (encodeur) ----------
def fig_generic():
    b = ""
    words = ["Le", "chat", "dort"]
    for i, w in enumerate(words):
        x = 40 + i * 120
        b += box(x, 470, 90, 34, w, size=13)
        b += arrow(x + 45, 470, x + 45, 440)
        b += box(x, 400, 90, 40, "vecteur", "64 nombres", fill=SOFT, size=11)
        b += arrow(x + 45, 400, x + 45, 368)
    b += text(400, 492, "① les mots (jetons)", 12, INK, weight=700)
    b += text(400, 418, "② chaque mot → un vecteur", 12, INK, weight=700)
    b += text(400, 434, "+ sa position (1er, 2e, 3e)", 11)
    # bloc encodeur
    b += f'<rect x="25" y="120" width="350" height="248" rx="10" fill="{FILL}" stroke="{BLUE}" stroke-width="1.8"/>'
    b += box(45, 290, 310, 56, "Attention multi-têtes", "chaque mot regarde tous les autres", stroke=BLUE, size=13)
    b += box(45, 246, 310, 30, "Addition + normalisation", size=11)
    b += box(45, 180, 310, 52, "Feed-forward", "petit réseau, appliqué à chaque mot seul", size=13)
    b += box(45, 136, 310, 30, "Addition + normalisation", size=11)
    b += arrow(200, 290, 200, 276) + arrow(200, 246, 200, 232) + arrow(200, 180, 200, 166)
    b += text(400, 245, "③ une couche", 12, INK, weight=700)
    b += text(400, 262, "répétée N fois", 12, INK, weight=700)
    b += text(400, 280, "(empilées les unes", 11)
    b += text(400, 295, "sur les autres)", 11)
    b += text(352, 134, "× N", 15, BLUE, "end", 700)
    b += arrow(200, 120, 200, 85)
    b += box(60, 35, 280, 50, "Vecteurs « enrichis »", "chaque mot connaît maintenant son contexte", fill=SOFT, size=12)
    b += arrow(340, 60, 395, 60)
    b += box(395, 35, 150, 50, "Sortie", "ex. : la classe", fill=FILL, stroke=BLUE, size=12)
    b += text(400, 110, "④ on lit le résultat", 12, INK, weight=700)
    return svg(560, 515, b)


# ---------- Schéma 2 : l'attention sur un exemple ----------
def fig_attention():
    words = ["Le", "chat", "noir", "dort"]
    wts = [0.05, 0.70, 0.10, 0.15]
    b = ""
    for i, w in enumerate(words):
        b += box(20 + i * 105, 120, 85, 34, w, size=13, fill=FILL if w == "chat" else "#fff", stroke=BLUE if w == "chat" else LINE)
    b += box(335, 10, 85, 34, "dort", size=13, fill="#fff7ee", stroke=ORANGE)
    for i, wt in enumerate(wts):
        x = 62 + i * 105
        b += f'<line x1="377" y1="44" x2="{x}" y2="120" stroke="{ORANGE}" stroke-width="{1 + 9 * wt}" opacity="0.75"/>'
        b += text(x, 172, f"{int(wt * 100)} %", 12, INK, "middle", 700)
    b += text(450, 30, "« Qui dort ? »", 12, INK)
    b += text(450, 46, "le mot « dort » cherche", 11)
    b += text(450, 61, "les mots utiles pour lui", 11)
    b += text(20, 196, "Poids d'attention : « dort » s'intéresse surtout à « chat ». Les poids font 100 % au total.", 11.5)
    return svg(640, 205, b)


# ---------- Schéma 3 : ton Transformer ----------
def fig_mine():
    b = text(20, 22, "ENTRÉE", 13, BLUE, weight=700)
    for i, lab in enumerate(["TLE −39", "⋮", "TLE −1", "TLE aujourd'hui"]):
        y = 40 + i * 34
        if lab == "⋮":
            b += text(95, y + 22, "⋮", 18, MUTED, "middle")
            continue
        b += box(20, y, 150, 28, lab, size=11)
    b += text(95, 192, "40 jetons « historique »", 11.5, INK, "middle", 700)
    b += text(95, 207, "7 nombres chacun", 11, MUTED, "middle")
    b += box(20, 222, 150, 52, "Jeton question", ["Δt, Δt², orbite (5)", "7 nombres"], fill="#fff7ee", stroke=ORANGE, size=11)
    b += arrow(170, 110, 215, 110) + arrow(170, 248, 215, 248)
    b += box(215, 80, 145, 60, "Linéaire 7 → 64", "+ position apprise", size=11.5)
    b += box(215, 218, 145, 60, "Petit réseau", "7 → 64 → 64", size=11.5)
    b += arrow(360, 110, 405, 160) + arrow(360, 248, 405, 190)
    b += box(405, 140, 90, 70, "41 × 64", ["jetons", "(1 + 40)"], fill=SOFT, size=12)
    b += arrow(495, 175, 520, 175)
    b += f'<rect x="520" y="45" width="135" height="260" rx="9" fill="{FILL}" stroke="{BLUE}" stroke-width="1.6"/>'
    b += text(587, 67, "Encodeur × 3", 13, INK, "middle", 700)
    b += box(532, 80, 111, 70, "Attention", ["4 têtes", "chaque jeton regarde", "tous les autres"], size=11)
    b += box(532, 165, 111, 55, "Feed-forward", "64 → 256 → 64", size=11)
    b += text(587, 245, "normalisation avant", 9.5, MUTED, "middle")
    b += text(587, 259, "chaque bloc + addition", 9.5, MUTED, "middle")
    b += text(587, 287, "dropout 0,2", 9.5, MUTED, "middle")
    b += arrow(655, 175, 680, 175)
    b += text(667, 165, "jeton", 9.5, MUTED, "middle") + text(667, 197, "question", 9.5, MUTED, "middle")
    b += box(680, 135, 125, 80, "Tête", ["64 → 64 → 9", "a, b, c pour", "R, T et N"], size=11.5)
    b += text(20, 350, "SORTIE", 13, BLUE, weight=700)
    b += arrow(742, 215, 742, 365)
    b += box(560, 365, 245, 64, "erreur = a + b·τ + c·τ²", ["τ = Δt / 7 jours", "pour R, T et N"], size=12)
    b += arrow(560, 397, 520, 397)
    b += box(360, 365, 160, 64, "× échelle S", ["du satellite", "(retour en km)"], size=12)
    b += arrow(360, 397, 320, 397)
    b += box(170, 365, 150, 64, "× k(Δt)", ["réglage", "par horizon"], size=12)
    b += arrow(170, 397, 130, 397)
    b += box(10, 365, 120, 64, "R, T, N", ["erreur de SGP4", "en km"], fill=FILL, stroke=BLUE, size=12.5)
    return svg(820, 440, b)


P = []
P.append(f"""<h1>Comprendre un Transformer</h1>
<p class="sub">Partie 1 : les bases, avec l'exemple d'une phrase. Partie 2 : ton Transformer, celui qui corrige SGP4.</p>
<div class="key"><b>L'idée en une phrase.</b> Un Transformer lit une <b>suite d'éléments</b> (des mots, des TLE…). À chaque étape, chaque élément
<b>regarde tous les autres</b> et décide lesquels sont utiles pour lui. C'est le mécanisme d'<b>attention</b>. À la fin, chaque élément « connaît son contexte ».</div>
<h2>1. D'où ça vient</h2>
<ul><li>Inventé en 2017 par Google pour la traduction automatique (article « <i>Attention Is All You Need</i> »).</li>
<li>Aujourd'hui partout : ChatGPT et Claude (texte), traduction, images, séries temporelles…</li>
<li><b>Avant</b>, on utilisait surtout des réseaux récurrents (LSTM) : ils lisent la suite <b>un élément après l'autre</b>, comme on lit une phrase mot par mot.
Problème : l'information du début s'efface en route.</li>
<li><b>Le Transformer</b> regarde <b>toute la suite d'un coup</b> : le 1er élément peut parler directement au 40e.</li></ul>
<h2>2. La structure générale</h2>
<div class="two" style="grid-template-columns:1.35fr 1fr"><div>{fig_generic()}</div><div>
<p><b>① Les jetons.</b> On découpe l'entrée en morceaux : ici, des mots.</p>
<p><b>② L'embedding.</b> Un réseau ne sait lire que des nombres. Chaque mot devient donc un <b>vecteur</b> (par exemple 64 nombres).
On y ajoute sa <b>position</b> : sans elle, « le chat mange la souris » et « la souris mange le chat » seraient identiques pour le modèle.</p>
<p><b>③ Les couches.</b> Chaque couche fait deux choses :</p>
<ul><li><b>l'attention</b> : les mots échangent de l'information entre eux ;</li>
<li><b>le feed-forward</b> : chaque mot « réfléchit » seul à ce qu'il a reçu.</li></ul>
<p>On empile plusieurs couches : la 1re repère des liens simples, les suivantes des liens plus complexes.</p>
<p><b>④ La sortie.</b> On lit les vecteurs finaux pour répondre : traduire, classer, prédire…</p>
</div></div>""")

P.append(f"""<h2>3. L'attention, la pièce centrale</h2>
<p>Analogie : une <b>réunion</b>. Chaque participant (chaque mot) écoute les autres, mais pas tous autant : il écoute surtout ceux qui ont quelque chose d'utile pour lui.</p>
{fig_attention()}
<h3>Comment le modèle décide qui écouter : Question, Clé, Valeur</h3>
<p>Chaque mot fabrique trois petits vecteurs à partir du sien. Analogie de la <b>bibliothèque</b> :</p>
{M.table(["Vecteur", "Nom anglais", "Rôle", "Dans la bibliothèque"],
         [["<b>Question</b>", "Query (Q)", "ce que le mot cherche", "ta question au bibliothécaire"],
          ["<b>Clé</b>", "Key (K)", "ce que le mot propose, son « étiquette »", "le titre sur la tranche du livre"],
          ["<b>Valeur</b>", "Value (V)", "l'information qu'il transmet", "le contenu du livre"]])}
<ol><li>On compare la <b>question</b> d'un mot aux <b>clés</b> de tous les mots : plus elles se ressemblent, plus le score est haut.</li>
<li>On transforme les scores en pourcentages qui font 100 % (fonction <i>softmax</i>) : ce sont les <b>poids d'attention</b>.</li>
<li>Le mot reçoit le <b>mélange des valeurs</b>, pondéré par ces poids.</li></ol>
<p class="eq">Attention(Q, K, V) = softmax( Q·K<sup>T</sup> / √d ) · V</p>
<p class="cap">La division par √d (d = taille des vecteurs) évite que les scores deviennent trop grands. Q, K et V sont obtenus par des multiplications apprises pendant l'entraînement.</p>
<h3>Plusieurs têtes (multi-head)</h3>
<p>Au lieu d'une seule réunion, on en fait <b>plusieurs en parallèle</b>, chacune avec un point de vue différent : une tête peut suivre « qui fait l'action », une autre « quand ».
Avec 64 nombres et 4 têtes, chaque tête travaille sur 16 nombres, puis on recolle les résultats.</p>
<h2>4. Les autres pièces</h2>
{M.table(["Pièce", "Ce qu'elle fait", "Analogie"],
         [["<b>Feed-forward</b>", "petit réseau à 2 couches, appliqué à chaque jeton séparément (souvent 4× plus large : 64 → 256 → 64)", "après la réunion, chacun réfléchit seul à ce qu'il a entendu"],
          ["<b>Addition (résiduel)</b>", "on ajoute l'entrée du bloc à sa sortie", "on garde ses notes d'avant et on y ajoute les nouvelles"],
          ["<b>Normalisation</b>", "remet les nombres à une échelle stable", "tout le monde parle au même volume"],
          ["<b>Dropout</b>", "éteint au hasard une partie des neurones pendant l'entraînement", "s'entraîner avec des coéquipiers absents : on ne dépend de personne"],
          ["<b>Jeton spécial [CLS]</b>", "un jeton ajouté en tête, dont le vecteur final sert de résumé de toute la suite", "le secrétaire qui rédige le compte rendu"]])}
<h3>Encodeur et décodeur</h3>
<ul><li><b>Encodeur</b> : lit toute l'entrée et la comprend (exemple : BERT, pour classer des textes).</li>
<li><b>Décodeur</b> : génère une sortie, un élément après l'autre (exemple : ChatGPT et Claude, qui écrivent mot par mot).</li>
<li>La traduction utilise les deux. <b>Ton modèle n'utilise qu'un encodeur</b> : il doit comprendre un historique, pas écrire un texte.</li></ul>""")

P.append(f"""<h2>5. Les chiffres qui décrivent un Transformer</h2>
<p>Quand on présente un Transformer, on donne ces chiffres :</p>
{M.table(["Chiffre", "Ce que c'est", "BERT-base (2018)", "<b>Ton modèle</b>"],
         [["Nombre de couches (N)", "combien de blocs attention + feed-forward empilés", "12", "<b>3</b>"],
          ["Dimension (d<sub>model</sub>)", "taille du vecteur de chaque jeton", "768", "<b>64</b>"],
          ["Têtes d'attention", "réunions en parallèle", "12", "<b>4</b> (16 nombres chacune)"],
          ["Feed-forward", "largeur du petit réseau", "3 072", "<b>256</b>"],
          ["Longueur de séquence", "nombre de jetons lus", "jusqu'à 512", "<b>41</b>"],
          ["Paramètres", "nombre de poids appris", "110 millions", "<b>≈ 163 000</b> (675× moins)"],
          ["Position", "comment on code l'ordre", "apprise", "<b>apprise</b> + date relative"],
          ["Dropout", "", "0,1", "<b>0,2</b>"]])}
<p><b>Pourquoi le tien est si petit ?</b> Parce qu'il y a peu d'information vraiment différente dans les données (une seule année, une seule atmosphère).
Un gros modèle apprendrait par cœur. Quand on a essayé une dimension de 128 au lieu de 64, le résultat n'était pas meilleur.</p>
<h2>6. Ton Transformer, pièce par pièce</h2>
<p>C'est exactement la même structure qu'un encodeur de type BERT. Seul ce qu'on met dedans change :</p>
{M.table(["Transformer classique (texte)", "Ton Transformer (SGP4)"],
         [["Un <b>mot</b>", "Un <b>TLE passé</b> du satellite"],
          ["Une <b>phrase</b>", "L'<b>historique</b> : les 40 derniers TLE (≈ 40 jours)"],
          ["Le mot devient un vecteur (table d'embedding)", "Les <b>7 nombres</b> du TLE deviennent un vecteur de 64 (couche linéaire)"],
          ["La position du mot dans la phrase", "La position apprise + la <b>date relative</b> du TLE (1re colonne)"],
          ["Le jeton spécial <b>[CLS]</b> en tête", "Le <b>jeton question</b> : « quelle erreur dans Δt jours, pour ce satellite ? »"],
          ["L'attention : « dort » regarde « chat »", "L'attention : la question peut aller chercher directement un TLE ancien, par exemple celui d'il y a 27 jours (une rotation du Soleil)"],
          ["Sortie : la classe du texte", "Sortie : <b>9 nombres</b> (a, b, c pour R, T, N) → l'erreur de SGP4 en km"],
          ["Loss : entropie croisée", "Loss : <b>Huber</b> (robuste aux erreurs extrêmes)"]])}
<h3>Ce que contient chaque jeton (7 nombres)</h3>
<div class="two"><div>
{M.table(["Jeton historique (×40)", ""],
         [["1", "date relative (il y a combien de jours)"], ["2", "écart avec le TLE précédent"], ["3–5", "erreur passée de SGP4 en R, T, N (÷ S)"],
          ["6", "variation du freinage B*"], ["7", "saut anormal ? (0 ou 1)"]])}
</div><div>
{M.table(["Jeton question (×1)", ""],
         [["1–2", "τ et τ² : l'horizon demandé (Δt ÷ 7)"], ["3", "tours par jour (≈ altitude)"], ["4–5", "excentricité, inclinaison"],
          ["6", "taille d'erreur habituelle (log S)"], ["7", "freinage du jour (log |B*|)"]])}
</div></div>""")

P.append(f"""<h2>7. Le schéma complet de ton modèle</h2>
{fig_mine()}
<h3>Le trajet d'une prédiction, étape par étape</h3>
<ol><li><b>On prépare 41 jetons</b> : la question et les 40 derniers TLE, chacun résumé en 7 nombres.</li>
<li><b>Embedding</b> : chaque jeton devient un vecteur de 64 nombres. Les TLE reçoivent aussi leur position.</li>
<li><b>3 couches d'encodeur</b> : à chaque couche, les 41 jetons échangent de l'information par l'attention (4 têtes), puis chacun « réfléchit » seul (feed-forward).</li>
<li><b>On ne garde que le jeton question</b>, comme le [CLS] de BERT : il a rassemblé ce qui compte dans l'historique.</li>
<li><b>La tête</b> en tire 9 nombres : a, b, c pour chacune des 3 directions R, T, N.</li>
<li><b>On calcule l'erreur</b> : a + b·τ + c·τ², puis × S pour revenir en km, puis × k pour le réglage par horizon.</li>
<li><b>On corrige</b> : position corrigée = position SGP4 − erreur prédite.</li></ol>
<h3>Ce qui est propre à ton modèle (et pas dans un Transformer classique)</h3>
{M.table(["Choix", "Pourquoi"],
         [["<b>Échelle S par satellite</b> (on divise à l'entrée, on multiplie à la sortie)", "un satellite bas a des erreurs 100× plus grandes qu'un haut : le modèle apprend une « forme » commune"],
          ["<b>Sortie en a + b·τ + c·τ²</b>", "l'erreur grandit à peu près comme le temps au carré (freinage). Essai sans : même résultat"],
          ["<b>Dernière couche initialisée à zéro</b>", "au départ, le modèle prédit une erreur nulle, donc il part exactement de SGP4"],
          ["<b>Moyenne de 10 modèles</b>", "chaque modèle se trompe un peu différemment : la moyenne est plus stable"],
          ["<b>Normalisation avant chaque bloc</b> (pre-norm)", "entraînement plus stable pour un petit modèle"]])}
<div class="key"><b>À retenir.</b> Ton modèle est un <b>petit encodeur de type BERT</b> : 3 couches, 4 têtes, vecteurs de 64, environ 163 000 paramètres.
Au lieu de lire des mots, il lit les <b>40 derniers TLE</b> d'un satellite. Au lieu de classer un texte, il répond à une <b>question</b> :
« quelle sera l'erreur de SGP4 dans Δt jours ? ». Son atout, c'est l'attention : la question peut relier directement le TLE d'aujourd'hui à celui d'il y a un mois.
Résultat : 45,9 km au lieu de 56,2 km pour SGP4 (−18 %).</div>""")

html = (f"<!doctype html><html lang=fr><meta charset=utf-8><title>Comprendre un Transformer</title><style>{M.CSS}</style>"
        + "".join(f"<section class=tight>{x}<footer>{i + 1} / {len(P)}</footer></section>" for i, x in enumerate(P)))
src = M.ROOT / "rapport/transformer_bases.html"
src.write_text(html)
subprocess.run([M.CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                f"--print-to-pdf={M.ROOT / 'rapport/transformer_bases.pdf'}", src.as_uri()], check=True, capture_output=True, timeout=120)
