"""
fig_parches.py

Figura compacta para el articulo: varios parches (Clay v1.5 y SatMAE) lado a
lado, con una sola leyenda. Cada parche ocupa un bloque de 3 columnas con las
mismas filas que fig_token_ejemplo.py --sin-prithvi --parche:

  fila 1: T1, T2, mascara OSCD
  fila 2 (Clay) y fila 3 (SatMAE): mascara en su grilla (p), distancia coseno,
          deteccion vs. OSCD (top 5 % de distancias de la escena, ilustrativo)

Uso:
    python fig_parches.py                       # Abu Dabi + Hong Kong
    python fig_parches.py --parche abudhabi 395 660 --parche hongkong 475 382
Salida: <results-dir>/visualizacion/fig_parches_clay_satmae.png
"""

from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np

from fig_token_ejemplo import (CAT_COLORS, categories, covered_extent, draw_box,
                               pick_example_clay_satmae, raster, token_at)
from visualize import NAMES, rgb, setup_mpl

MODELS = ["clay", "satmae"]
SCENE_NAMES = {"abudhabi": "Abu Dabi", "hongkong": "Hong Kong", "cupertino": "Cupertino",
               "beirut": "Beirut", "mumbai": "Mumbai", "pisa": "Pisa"}


def patch_window(data, centro, size):
    """Ventana de `size` px centrada en `centro`, alineada a la grilla de Clay y dentro de la zona comun."""
    ext = [covered_extent(data[m]) for m in MODELS]
    r0, r1 = int(max(e[0] for e in ext)), int(min(e[1] for e in ext))
    c0, c1 = int(max(e[2] for e in ext)), int(min(e[3] for e in ext))
    cl = data["clay"]
    tok = int(cl["token_size_m"]) // 10

    def snap(center, lo, hi, phase):
        start = int(round((center - size / 2 - phase) / tok)) * tok + phase
        return int(min(max(start, lo), hi - size))

    pr = int(cl["center_row_10m"].min() - tok / 2) % tok
    pc = int(cl["center_col_10m"].min() - tok / 2) % tok
    r0, c0 = snap(centro[0], r0, r1, pr), snap(centro[1], c0, c1, pc)
    return r0, r0 + size, c0, c0 + size


def draw_patch(fig, axes, oscd, res, region, centro, size, q):
    from matplotlib.colors import ListedColormap
    from run_pipeline import load_oscd_pair

    data = {m: np.load(res / m / f"{region}.npz") for m in MODELS}
    idx = next(i for i in range(len(oscd)) if oscd.files[i]["region"] == region)
    t1, t2, mask, *_ = load_oscd_pair(oscd, idx)

    r0, r1, c0, c1 = patch_window(data, centro, size)
    ex_r, ex_c = pick_example_clay_satmae(data, (r0, r1, c0, c1))

    both = np.concatenate([t1[[3, 2, 1]][:, r0:r1, c0:c1].reshape(3, -1),
                           t2[[3, 2, 1]][:, r0:r1, c0:c1].reshape(3, -1)], axis=1)
    lo, hi = np.percentile(both, 2, axis=1), np.percentile(both, 98, axis=1)

    for ax, title, img in [(axes[0, 0], "T1", rgb(t1, lo, hi)),
                           (axes[0, 1], "T2", rgb(t2, lo, hi)),
                           (axes[0, 2], "Máscara OSCD", mask)]:
        ax.imshow(img, cmap="Greys" if img.ndim == 2 else None, interpolation="nearest")
        ax.set_title(title, loc="left", fontsize=8)
        draw_box(ax, data["clay"], ex_r, ex_c, lw=1.2)

    cat_cmap = ListedColormap([CAT_COLORS[i][0] for i in range(5)])
    for row, m in enumerate(MODELS, start=1):
        d = data[m]
        dist = d["dist"].astype(np.float64)
        detected = dist > np.percentile(dist, q)
        k = token_at(d, ex_r, ex_c)
        kr, kc = float(d["center_row_10m"][k]), float(d["center_col_10m"][k])
        panels = [
            ("Máscara (p)", raster(d, d["p"]), dict(cmap="Greys", vmin=0, vmax=1)),
            ("Distancia coseno", raster(d, dist),
             dict(cmap="magma", vmin=0, vmax=float(np.quantile(dist, 0.99)))),
            ("Detección vs. OSCD", raster(d, categories(d, detected).astype(float)),
             dict(cmap=cat_cmap, vmin=-0.5, vmax=4.5)),
        ]
        for col, (title, (grid, extent), kw) in enumerate(panels):
            ax = axes[row, col]
            ax.imshow(grid, extent=extent, interpolation="nearest", **kw)
            if col == 1:
                ax.contour(mask, levels=[0.5], colors="#3fd0ff", linewidths=0.5)
            draw_box(ax, d, kr, kc, lw=1.2)
            ax.set_title(title, loc="left", fontsize=8)

    for ax in axes.flat:
        ax.set_xlim(c0, c1); ax.set_ylim(r1, r0)
        ax.set_xticks([]); ax.set_yticks([])
        for side in ax.spines.values():
            side.set_visible(False)
    axes[0, 0].text(0, 1.22, SCENE_NAMES.get(region, region), transform=axes[0, 0].transAxes,
                    fontsize=10.5, fontweight="bold", color="#1b1b1a")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=Path, default=Path("results/comparacion_protocolo"))
    ap.add_argument("--oscd-root", type=Path, default=Path("model_assets/clay/data/oscd"))
    ap.add_argument("--parche", nargs=3, action="append", metavar=("ESCENA", "FILA", "COL"),
                    help="Escena y centro del parche (px de 10 m). Se puede repetir.")
    ap.add_argument("--size", type=int, default=256, help="Lado del parche en px de 10 m (256 = 32x32 tokens).")
    ap.add_argument("--percentil", type=float, default=95)
    args = ap.parse_args()
    parches = args.parche or [["abudhabi", "395", "660"], ["hongkong", "475", "382"]]

    from matplotlib.patches import Patch
    from torchgeo.datasets import OSCD

    plt = setup_mpl()
    oscd = OSCD(root=str(args.oscd_root), split="train", download=False)

    n = len(parches)
    fig = plt.figure(figsize=(5.3 * n, 5.9))
    outer = fig.add_gridspec(1, n, wspace=0.08)
    for j, (region, fr, fc) in enumerate(parches):
        inner = outer[0, j].subgridspec(3, 3, wspace=0.05, hspace=0.22)
        axes = np.array([[fig.add_subplot(inner[r, c]) for c in range(3)] for r in range(3)])
        draw_patch(fig, axes, oscd, args.results_dir, region, (float(fr), float(fc)),
                   args.size, args.percentil)
        if j == 0:
            for row, m in enumerate(MODELS, start=1):
                axes[row, 0].set_ylabel(NAMES[m], fontsize=9, fontweight="bold", color="#1b1b1a")

    handles = [Patch(facecolor=CAT_COLORS[i][0], edgecolor="#9a9993", label=CAT_COLORS[i][1])
               for i in range(5)]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=8, bbox_to_anchor=(0.5, 0.04))

    out = args.results_dir / "visualizacion" / "fig_parches_clay_satmae.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Figura: {out}")


if __name__ == "__main__":
    main()
