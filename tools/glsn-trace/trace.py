"""
GLSN — traceur de dessins au trait.

Transforme un rendu produit (photo ou image generee) en veritable dessin au
trait : la silhouette est detouree du fond, simplifiee puis arrondie, et tracee
a epaisseur constante, comme une elevation d'architecte. Le detail interieur
(coutures, cols, poches, broderies) est trace a part, en trait plus fin.

Ce n'est PAS un filtre : on ne seuille pas des pixels, on extrait des contours
et on les redessine. C'est ce qui fait la difference entre une photo contrastee
et un dessin.

Usage
-----
    from trace import trace, to_svg
    from PIL import Image

    im = Image.open("polo.png")
    dessin, contours, details = trace(im)
    dessin.save("polo-dessin.png")
    open("polo-dessin.svg", "w").write(to_svg(im.size, contours, details))

En ligne de commande :
    python3 trace.py entree.png sortie.png      # ecrit aussi sortie.svg

Reglages utiles
---------------
    trace(im, outline_w=0.0038)   epaisseur du trait exterieur (fraction de la diagonale)
    trace(im, canny_sigma=1.5)    plus bas = plus de detail interieur, plus de bruit
    trace(im, detail_min=90)      taille minimale d'un trait interieur, en pixels
    _garment_mask(rgb, tol=26)    tolerance de detourage ; monter si le fond est degrade

Cas particuliers rencontres
---------------------------
  - Fond en degrade (photo studio) : monter `tol` a ~70, sinon le degrade est
    pris pour un vetement et dessine un halo tremblotant autour du sujet.
  - Capture d'ecran de telephone : recadrer la barre d'etat avant de tracer.
  - Image peu contrastee (beige sur gris clair) : agrandir x2 et pousser le
    contraste avant d'appeler trace().
  - Photo sombre d'un vetement porte de pres, sans silhouette detachee du fond :
    ne donne rien d'exploitable. Il n'y a rien a detourer.

Dependances : numpy, pillow, scipy, scikit-image
"""

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from skimage import measure, feature, morphology, filters

PAPER = (253, 252, 249)
INK = (24, 22, 20)


def _drop_small(mask, min_px, connectivity=1):
    """Supprime les composantes de moins de `min_px` pixels.

    Ecrit a la main plutot qu'avec skimage.remove_small_objects : le sens de ses
    parametres a change entre versions, et une inversion vide l'image en silence.
    """
    struct = ndi.generate_binary_structure(2, 2 if connectivity >= 2 else 1)
    lab, n = ndi.label(mask, structure=struct)
    if n == 0:
        return mask
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    return (sizes >= min_px)[lab]


def _garment_mask(rgb, tol=None, min_frac=0.0012):
    """Tout ce qui n'est pas le fond de studio, trous bouches.

    tol : ecart de couleur en dessous duquel un pixel compte comme fond. Laisse
    None pour qu'il se mesure sur le bord de l'image, qui est du fond par
    construction : on prend l'ecart que le fond atteint reellement, plus une
    marge. Un seuil fixe efface en silence les vetements clairs sur fond clair
    (ils tombent sous le seuil et passent pour du fond), et laisse un halo
    tremblotant autour des sujets poses sur un fond en degrade.
    """
    a = np.asarray(rgb, np.float32)
    h, w, _ = a.shape
    corners = np.concatenate([
        a[:6, :6].reshape(-1, 3), a[:6, -6:].reshape(-1, 3),
        a[-6:, :6].reshape(-1, 3), a[-6:, -6:].reshape(-1, 3),
    ])
    bg_col = np.median(corners, axis=0)
    dist = np.abs(a - bg_col).max(axis=2)

    if tol is None:
        b = max(4, int(min(h, w) * 0.02))
        band = np.concatenate([
            dist[:b].ravel(), dist[-b:].ravel(),
            dist[:, :b].ravel(), dist[:, -b:].ravel(),
        ])
        tol = float(np.percentile(band, 99)) + 4.0
        tol = float(np.clip(tol, 6.0, 90.0))
    near = dist < tol

    lab, _ = ndi.label(near)
    border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])))
    border.discard(0)
    bg = np.isin(lab, list(border)) if border else near

    m = ndi.binary_fill_holes(~bg)
    m = _drop_small(m, int(h * w * min_frac))
    m = morphology.closing(m, morphology.disk(2))
    return m


def _chaikin(p, rounds=2):
    """Arrondit un polygone simplifie : le trait se lit comme dessine, pas trace."""
    for _ in range(rounds):
        if len(p) < 4:
            break
        a = p
        b = np.roll(a, -1, axis=0)
        p = np.empty((len(a) * 2, 2), a.dtype)
        p[0::2] = 0.75 * a + 0.25 * b
        p[1::2] = 0.25 * a + 0.75 * b
    return p


def _paths(mask, tol_frac=0.0022, min_len=40, smooth=2):
    diag = float(np.hypot(*mask.shape))
    out = []
    for c in measure.find_contours(mask.astype(float), 0.5):
        if len(c) < min_len:
            continue
        s = measure.approximate_polygon(c, tolerance=max(1.0, diag * tol_frac))
        if len(s) >= 4:
            out.append(_chaikin(s, smooth))
    return out


def _detail_mask(gray, inside, sigma=1.5, min_size=90, lo=0.70, hi=0.90):
    # Seuils en quantiles, pas en valeurs absolues : sur un vetement peu
    # contraste les seuils par defaut ne trouvent aucun contour interieur, le
    # gradient etant accapare par la silhouette.
    # Et on ne passe PAS `mask=` a canny : selon la version de scikit-image il
    # renvoie alors zero contour sans rien signaler. On detecte sur toute
    # l'image puis on restreint, ce qui donne le meme resultat.
    e = feature.canny(gray / 255.0, sigma=sigma, low_threshold=lo,
                      high_threshold=hi, use_quantiles=True) & inside
    e = morphology.dilation(e, morphology.disk(1))  # relie les ruptures diagonales
    e = _drop_small(e, int(min_size), connectivity=2)
    return e


def _shape(p):
    """Aire et perimetre d'une polyligne fermee."""
    y, x = p[:, 0], p[:, 1]
    a = abs(0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    d = np.hypot(np.diff(x, append=x[0]), np.diff(y, append=y[0])).sum()
    return a, d


def trace(im, supersample=2, outline_w=0.0038, detail_tol=0.0014,
          canny_sigma=1.5, detail_min=None, erode=5, mask_tol=None):
    """Rend (image_dessinee, contours_exterieurs, traits_interieurs).

    detail_min : longueur minimale d'un trait interieur, en pixels. Laisse None
    pour qu'elle suive la taille de l'image (6 % de la diagonale) : un seuil fixe
    efface tout l'interieur des petites images.
    """
    im = im.convert("RGB")
    W, H = im.size
    if detail_min is None:
        detail_min = max(24, 0.06 * np.hypot(W, H))
    gray = np.asarray(im.convert("L"), np.float32)
    gray = filters.gaussian(gray, 1.0, preserve_range=True)

    mask = _garment_mask(im, tol=mask_tol)
    if mask.sum() < 50:  # rien de detachable : on trace toute l'image
        mask = np.ones_like(mask, bool)

    inside = morphology.erosion(mask, morphology.disk(erode))
    detail = _detail_mask(gray, inside, canny_sigma, detail_min)

    out_paths = _paths(mask, 0.0022, smooth=2)
    det_paths = _paths(detail, detail_tol, min_len=22, smooth=1)

    S = supersample
    canvas = Image.new("RGB", (W * S, H * S), PAPER)
    d = ImageDraw.Draw(canvas)

    dw = max(2, int(round(np.hypot(W, H) * outline_w * 0.62 * S)))
    for p in det_paths:
        pts = [(x * S, y * S) for y, x in p]
        a, per = _shape(p)
        if per > 0 and a / per > 2.6:
            # une zone (la criniere du lion) : on en trace le bord
            d.line(pts + [pts[0]], fill=INK, width=dw, joint="curve")
        else:
            # un trait (une couture) : on remplit la boucle fine
            d.polygon(pts, fill=INK)

    lw = max(2, int(round(np.hypot(W, H) * outline_w * S)))
    for p in out_paths:
        pts = [(x * S, y * S) for y, x in p]
        d.line(pts + [pts[0]], fill=INK, width=lw, joint="curve")
        r = lw / 2.0
        for (x, y) in pts:  # adoucit les angles du trace
            d.ellipse([x - r, y - r, x + r, y + r], fill=INK)

    return canvas.resize((W, H), Image.LANCZOS), out_paths, det_paths


def to_svg(size, out_paths, det_paths, outline_w=0.0038):
    """Le meme dessin en vectoriel : agrandissable a l'infini, editable."""
    W, H = size
    lw = max(1.2, np.hypot(W, H) * outline_w)
    dw = max(1.0, np.hypot(W, H) * outline_w * 0.62)
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" '
         f'width="{W}" height="{H}">',
         f'<rect width="{W}" height="{H}" fill="rgb{PAPER}"/>']
    for p in det_paths:
        pts = " ".join(f"{x:.1f},{y:.1f}" for y, x in p)
        a, per = _shape(p)
        if per > 0 and a / per > 2.6:
            s.append(f'<polygon points="{pts}" fill="none" stroke="rgb{INK}" '
                     f'stroke-width="{dw:.2f}" stroke-linejoin="round"/>')
        else:
            s.append(f'<polygon points="{pts}" fill="rgb{INK}"/>')
    for p in out_paths:
        pts = " ".join(f"{x:.1f},{y:.1f}" for y, x in p)
        s.append(f'<polygon points="{pts}" fill="none" stroke="rgb{INK}" '
                 f'stroke-width="{lw:.2f}" stroke-linejoin="round" '
                 f'stroke-linecap="round"/>')
    s.append("</svg>")
    return "\n".join(s)


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 3:
        print("usage: python3 trace.py entree.png sortie.png")
        raise SystemExit(1)
    src, dst = sys.argv[1], sys.argv[2]
    img, o, dt = trace(Image.open(src))
    img.save(dst)
    svg = dst.rsplit(".", 1)[0] + ".svg"
    open(svg, "w").write(to_svg(Image.open(src).size, o, dt))
    print(f"{dst} ({len(o)} contours, {len(dt)} traits interieurs)")
    print(svg)
