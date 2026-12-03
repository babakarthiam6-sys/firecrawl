# GLSN — traceur de dessins au trait

Transforme un rendu produit (photo ou image générée) en véritable dessin au
trait, façon élévation d'architecte : silhouette détourée, simplifiée, arrondie,
tracée à épaisseur constante ; détail intérieur (cols, coutures, poches,
broderies) tracé à part en trait plus fin.

Ce n'est pas un filtre. On n'applique pas un seuil sur des pixels : on extrait
des contours et on les redessine. C'est la différence entre une photo
contrastée et un dessin.

## Installation

```bash
python3 -m pip install numpy pillow scipy scikit-image
```

Ces paquets sont déjà installés au démarrage des sessions Claude Code de ce
compte (script de démarrage de l'environnement).

## Usage

En ligne de commande :

```bash
python3 trace.py polo.png polo-dessin.png     # écrit aussi polo-dessin.svg
```

Depuis Python :

```python
from PIL import Image
from trace import trace, to_svg

im = Image.open("polo.png")
dessin, contours, details = trace(im)
dessin.save("polo-dessin.png")
open("polo-dessin.svg", "w").write(to_svg(im.size, contours, details))
```

Le SVG est du vrai vectoriel : agrandissable à l'infini, ouvrable dans
Illustrator ou Figma, épaisseur et couleur du trait modifiables. C'est le format
à envoyer à un atelier.

## Réglages

| Paramètre | Défaut | Effet |
|---|---|---|
| `outline_w` | `0.0038` | Épaisseur du trait extérieur, en fraction de la diagonale |
| `canny_sigma` | `1.5` | Plus bas = plus de détail intérieur, et plus de bruit |
| `detail_min` | auto | Longueur minimale d'un trait intérieur, en pixels |
| `mask_tol` | auto | Tolérance de détourage ; forcer si le fond est inhabituel |

`detail_min` et `mask_tol` se calculent sur l'image quand on les laisse à
`None`. Ne les forcer qu'en cas de rendu récalcitrant.

## Ce que l'outil sait faire tout seul

- **Vêtement clair sur fond clair.** La tolérance de détourage se mesure sur le
  bord de l'image, qui est du fond par construction. Un seuil fixe faisait
  disparaître ces vêtements en silence : ils tombaient sous le seuil et
  passaient pour du fond.
- **Fond en dégradé.** Même mécanisme : le dégradé est absorbé au lieu de
  produire un halo tremblotant autour du sujet.
- **N'importe quelle taille d'image.** Le seuil de détail suit la diagonale ;
  un seuil fixe effaçait tout l'intérieur des petites images.
- **Vêtement peu contrasté.** Les seuils de Canny sont en quantiles, pas en
  valeurs absolues : sinon la silhouette accapare tout le gradient et aucun
  contour intérieur n'est trouvé.
- **Distinguer un trait d'une zone.** Une couture est une boucle fine, qu'on
  remplit ; une crinière de lion est une surface, dont on trace le bord. Sans
  cette distinction la broderie sort en pâté noir.

## Ce qu'il ne sait pas faire

- **Photo sombre d'un vêtement porté de près, sans silhouette détachée du
  fond.** Il n'y a rien à détourer, le résultat est inexploitable. Aucun réglage
  n'y change quoi que ce soit.
- **Capture d'écran de téléphone.** Recadrer la barre d'état avant de tracer,
  sinon elle est dessinée elle aussi.

## Tests

```bash
python3 test_trace.py
```

Neuf cas : trois contrastes (clair sur clair, fort contraste, sombre sur
sombre) × trois tailles (300, 600, 1080 px). Chacun doit produire un masque
plausible, au moins un contour et au moins un trait intérieur.

## Historique

Écrit pour passer les 27 visuels de la collection GLSN en dessins au trait.
Trois pièges rencontrés sur ces images-là — fond en dégradé, beige sur gris
clair, barre d'état de téléphone — avaient dû être rattrapés à la main ; les
deux premiers sont maintenant gérés par l'outil.
