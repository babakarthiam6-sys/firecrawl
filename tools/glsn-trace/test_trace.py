"""Verifie que le traceur tient sur plusieurs contrastes et plusieurs tailles.

    python3 test_trace.py
"""
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trace import _garment_mask, to_svg, trace  # noqa: E402

CAS = [
    ("clair sur clair", (232, 232, 230), (246, 244, 240)),
    ("fort contraste", (232, 232, 230), (60, 60, 64)),
    ("sombre sur sombre", (40, 40, 42), (64, 64, 68)),
]
TAILLES = (300, 600, 1080)


def faux_rendu(fond, tissu, size=600):
    """Un faux rendu produit : vetement ombre sur fond de studio uni."""
    im = Image.new("RGB", (size, size), fond)
    d = ImageDraw.Draw(im)
    k = size / 600

    def pt(pts):
        return [(int(x * k), int(y * k)) for x, y in pts]

    d.polygon(pt([(210, 120), (390, 120), (430, 170), (400, 195),
                  (392, 440), (208, 440), (200, 195), (170, 170)]), fill=tissu)
    d.polygon(pt([(268, 120), (332, 120), (330, 150), (270, 150)]),
              fill=tuple(max(0, c - 10) for c in tissu))
    d.line(pt([(300, 150), (300, 215)]),
           fill=tuple(max(0, c - 45) for c in tissu), width=max(2, int(3 * k)))
    broderie = (60, 58, 56) if sum(tissu) > 300 else (230, 228, 224)
    d.ellipse([int(335 * k), int(170 * k), int(365 * k), int(190 * k)], fill=broderie)
    g = np.asarray(im, np.float32)
    g[:, int(330 * k):] *= 0.93  # ombre portee a droite
    return Image.fromarray(np.clip(g, 0, 255).astype(np.uint8)) \
        .filter(ImageFilter.GaussianBlur(1.2 * k))


def main():
    echecs = []
    for nom, fond, tissu in CAS:
        for size in TAILLES:
            im = faux_rendu(fond, tissu, size)
            npx = im.size[0] * im.size[1]
            part = _garment_mask(im).sum() / npx
            _, contours, details = trace(im)
            ok = part > 0.05 and len(contours) >= 1 and len(details) >= 1
            print(f"{nom:>18} {size:>5}px  masque {100 * part:5.1f}%  "
                  f"contours {len(contours):>2}  details {len(details):>3}  "
                  f"{'ok' if ok else 'ECHEC'}")
            if not ok:
                echecs.append(f"{nom} {size}px")

    svg = to_svg((600, 600), *trace(faux_rendu(*CAS[1][1:], 600))[1:])
    assert svg.startswith("<svg") and svg.rstrip().endswith("</svg>"), "svg malforme"
    print("svg: ok")

    if echecs:
        print("ECHECS:", ", ".join(echecs))
        return 1
    print("tout passe")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
