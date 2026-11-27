"""
fig_token_ejemplo.py

Figura ilustrativa para el articulo: compara, sobre la MISMA zona del terreno,
la mascara de cambio de OSCD con lo que "ve" cada modelo, y sigue un token de
ejemplo a traves de los tres modelos.

Zona: la ventana de Prithvi-EO-2.0 (672 x 672 px a 10 m), que es la zona que
cubren los tres modelos. Token de ejemplo: un token C de Clay que cae dentro
de un token C de Prithvi y que tambien es C en SatMAE.

Por modelo (una fila cada uno):
  1. Mascara llevada a su grilla: fraccion de cambio p de cada token.
  2. Distancia coseno de cada token (escala propia del modelo).
  3. Deteccion vs. OSCD: se marcan como "detectados" el 5 % de tokens con
     mayor distancia de la escena (percentil 95, sin usar etiquetas) y se
     comparan con la etiqueta de cada token: cambio detectado, falsa alarma,
     cambio no detectado, no cambio correcto y mixto (excluido). Es SOLO
     ilustrativa: el protocolo no umbraliza; AUROC y Fisher no dependen de esto.
  Ademas guarda un .csv con los valores del token de ejemplo en cada modelo.

No carga modelos: lee los .npz de la corrida principal y la escena de OSCD.

Uso:
    python fig_token_ejemplo.py                     # abudhabi
    python fig_token_ejemplo.py --region cupertino
Salida: <results-dir>/visualizacion/fig_token_ejemplo_<region>.png y .csv
"""

from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np

from metrics import LABEL_C, LABEL_NC
from visualize import MODELS, NAMES, rgb, setup_mpl

BOX = "#ffd400"
CAT_COLORS = {  # categoria -> (color, leyenda)
    0: ("#f1f0ec", "No cambio correcto"),
    1: ("#2e9e44", "Cambio detectado"),
    2: ("#d7301f", "Falsa alarma"),
    3: ("#2a78d6", "Cambio no detectado"),
    4: ("#b9b8b2", "Mixto (excluido)"),
}


def raster(d, values: np.ndarray):
    """Valores por token -> imagen a resolucion de token + extent en px de 10 m."""
    tok = int(d["token_size_m"]) // 10
    r0, c0 = d["center_row_10m"].min(), d["center_col_10m"].min()
    ri = np.rint((d["center_row_10m"] - r0) / tok).astype(int)
    ci = np.rint((d["center_col_10m"] - c0) / tok).astype(int)
    grid = np.full((ri.max() + 1, ci.max() + 1), np.nan)
    grid[ri, ci] = values
    top, left = r0 - tok / 2, c0 - tok / 2
    return grid, (left, left + grid.shape[1] * tok, top + grid.shape[0] * tok, top)


def token_at(d, row: float, col: float) -> int:
    """Indice del token cuya huella contiene el punto (row, col) en px de 10 m."""
    half = int(d["token_size_m"]) // 10 / 2
    inside = (np.abs(d["center_row_10m"] - row) <= half) & (np.abs(d["center_col_10m"] - col) <= half)
    idx = np.flatnonzero(inside)
    if idx.size == 0:
        raise ValueError(f"Ningun token de {d['model']} contiene el punto ({row}, {col})")
    return int(idx[0])


def pct_rank(dist: np.ndarray, k: int) -> float:
    return float((dist < dist[k]).mean())


def pick_example_clay_satmae(data: dict, bounds=None) -> tuple[float, float]:
    """Token C (p maximo) en Clay y en SatMAE, con la mayor distancia relativa en ambos.
    bounds = (r0, r1, c0, c1) restringe la busqueda a esa ventana (px de 10 m)."""
    cl, sa = data["clay"], data["satmae"]
    cand = cl["label"] == LABEL_C
    if bounds is not None:
        r0, r1, c0, c1 = bounds
        cand &= (cl["center_row_10m"] >= r0) & (cl["center_row_10m"] < r1) & \
                (cl["center_col_10m"] >= c0) & (cl["center_col_10m"] < c1)
    best = None
    for i in np.flatnonzero(cand):
        r, c = float(cl["center_row_10m"][i]), float(cl["center_col_10m"][i])
        try:
            k = token_at(sa, r, c)
        except ValueError:
            continue
        if sa["label"][k] != LABEL_C:
            continue
        score = (cl["p"][i] + sa["p"][k], min(pct_rank(cl["dist"], i), pct_rank(sa["dist"], k)))
        if best is None or score > best[0]:
            best = (score, (r, c))
    if best is None:
        raise ValueError("No hay un token C comun a Clay y SatMAE en esta escena")
    return best[1]


def covered_extent(d) -> tuple[float, float, float, float]:
    """(fila_min, fila_max, col_min, col_max) en px de 10 m cubiertos por los tokens."""
    half = int(d["token_size_m"]) // 10 / 2
    return (d["center_row_10m"].min() - half, d["center_row_10m"].max() + half,
            d["center_col_10m"].min() - half, d["center_col_10m"].max() + half)


def pick_example(data: dict) -> tuple[float, float]:
    """Centro de un token C de Clay, dentro de un token C de Prithvi y C tambien en SatMAE."""
    if "prithvi" not in data:
        return pick_example_clay_satmae(data)
    pr, cl, sa = data["prithvi"], data["clay"], data["satmae"]
    best = None
    for j in np.flatnonzero(pr["label"] == LABEL_C):
        half = int(pr["token_size_m"]) // 10 / 2
        inside = (np.abs(cl["center_row_10m"] - pr["center_row_10m"][j]) <= half) & \
                 (np.abs(cl["center_col_10m"] - pr["center_col_10m"][j]) <= half) & \
                 (cl["label"] == LABEL_C)
        for i in np.flatnonzero(inside):
            r, c = float(cl["center_row_10m"][i]), float(cl["center_col_10m"][i])
            try:
                k = token_at(sa, r, c)
            except ValueError:
                continue
            if sa["label"][k] != LABEL_C:
                continue
            score = (pr["p"][j], cl["p"][i] + sa["p"][k], cl["dist"][i])
            if best is None or score > best[0]:
                best = (score, (r, c))
    if best is None:
        raise ValueError("No hay un token C comun a los tres modelos en esta escena")
    return best[1]


def categories(d, detected: np.ndarray) -> np.ndarray:
    lab = d["label"]
    cat = np.full(lab.shape, 4)
    cat[(lab == LABEL_NC) & ~detected] = 0
    cat[(lab == LABEL_C) & detected] = 1
    cat[(lab == LABEL_NC) & detected] = 2
    cat[(lab == LABEL_C) & ~detected] = 3
    return cat


def draw_box(ax, d, row, col, lw=1.6, ring: float = 0):
    """Huella del token; ring > 0 agrega un circulo (radio en px) para ubicarlo en zonas grandes."""
    from matplotlib.patches import Circle, Rectangle
    tok = int(d["token_size_m"]) // 10
    ax.add_patch(Rectangle((col - tok / 2, row - tok / 2), tok, tok, fill=False,
                           edgecolor=BOX, lw=lw, zorder=5))
    if ring:
        ax.add_patch(Circle((col, row), ring, fill=False, edgecolor=BOX, lw=1.4, zorder=5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=Path, default=Path("results/comparacion_protocolo"))
    ap.add_argument("--oscd-root", type=Path, default=Path("model_assets/clay/data/oscd"))
    ap.add_argument("--region", default="abudhabi",
                    help="Par cubierto por los tres modelos con tokens C en Prithvi (abudhabi o cupertino).")
    ap.add_argument("--percentil", type=float, default=95,
                    help="Umbral ilustrativo: se marcan los tokens por encima de este percentil de distancia.")
    ap.add_argument("--sin-prithvi", action="store_true",
                    help="Solo Clay y SatMAE. La zona pasa a ser toda el area cubierta por ambos "
                         "(sirve para cualquiera de las 14 escenas).")
    ap.add_argument("--parche", type=int, default=0,
                    help="Lado (px de 10 m) de un parche centrado en el token de ejemplo, alineado a la "
                         "grilla de tokens de Clay. 0 = toda la zona comun. 256 = un chip de Clay (2.56 km).")
    ap.add_argument("--centro", type=float, nargs=2, metavar=("FILA", "COL"),
                    help="Centro del parche (px de 10 m). Por defecto, el token de ejemplo de la escena; "
                         "con --centro, el token de ejemplo se busca dentro del parche.")
    args = ap.parse_args()
    if args.centro and not args.parche:
        ap.error("--centro requiere --parche")
    models = ["clay", "satmae"] if args.sin_prithvi else MODELS

    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    from torchgeo.datasets import OSCD
    from run_pipeline import load_oscd_pair

    plt = setup_mpl()
    data = {m: np.load(args.results_dir / m / f"{args.region}.npz") for m in models}

    oscd = OSCD(root=str(args.oscd_root), split="train", download=False)
    idx = next(i for i in range(len(oscd)) if oscd.files[i]["region"] == args.region)
    t1, t2, mask, *_ = load_oscd_pair(oscd, idx)

    pr = data.get("prithvi")
    if pr is not None:
        # Zona comun = huella del chip de Prithvi
        r0, c0 = (int(v) for v in pr["chip_offsets_10m"][0])
        size = int(pr["chip_footprint_m"]) // 10
        r1, c1 = r0 + size, c0 + size
    else:
        # Zona comun = interseccion de lo cubierto por Clay y por SatMAE
        ext = [covered_extent(data[m]) for m in models]
        r0, r1 = int(max(e[0] for e in ext)), int(min(e[1] for e in ext))
        c0, c1 = int(max(e[2] for e in ext)), int(min(e[3] for e in ext))
    ex_r, ex_c = args.centro if args.centro else pick_example(data)
    if args.parche:
        # Parche centrado en el token de ejemplo, con bordes sobre la grilla de tokens de Clay
        # y sin salirse de la zona comun.
        cl, tok = data["clay"], int(data["clay"]["token_size_m"]) // 10
        def snap(center, lo_, hi_, phase):
            start = int(round((center - args.parche / 2 - phase) / tok)) * tok + phase
            return int(min(max(start, lo_), hi_ - args.parche))
        pr_r = int(cl["center_row_10m"].min() - tok / 2) % tok
        pr_c = int(cl["center_col_10m"].min() - tok / 2) % tok
        r0 = snap(ex_r, r0, r1, pr_r); c0 = snap(ex_c, c0, c1, pr_c)
        r1, c1 = r0 + args.parche, c0 + args.parche
        if args.centro:
            ex_r, ex_c = pick_example_clay_satmae(data, (r0, r1, c0, c1))
    zone = (c0, c1, r1, r0)  # xlim / ylim (eje y invertido)
    ring = 0.05 * (c1 - c0) if (pr is None and not args.parche) else 0

    win = (slice(r0, r1), slice(c0, c1))
    both = np.concatenate([t1[[3, 2, 1]][:, win[0], win[1]].reshape(3, -1),
                           t2[[3, 2, 1]][:, win[0], win[1]].reshape(3, -1)], axis=1)
    lo, hi = np.percentile(both, 2, axis=1), np.percentile(both, 98, axis=1)
    q = args.percentil

    # ---- Datos del token de ejemplo (para una tabla del articulo) ----
    rows_csv = []
    for m in models:
        d = data[m]
        dist = d["dist"].astype(np.float64)
        k = token_at(d, ex_r, ex_c)
        thr = float(np.percentile(dist, q))
        rows_csv.append({
            "modelo": NAMES[m], "tamano_token_m": int(d["token_size_m"]),
            "p": round(float(d["p"][k]), 3),
            "etiqueta": {LABEL_C: "C", LABEL_NC: "NC"}.get(int(d["label"][k]), "mixto"),
            "distancia": round(float(dist[k]), 4),
            "percentil_en_escena": round(100 * float((dist < dist[k]).mean()), 1),
            f"umbral_p{q:g}": round(thr, 4), "detectado": bool(dist[k] > thr),
        })

    aspect = (r1 - r0) / (c1 - c0)
    fig, axes = plt.subplots(1 + len(models), 3,
                             figsize=(8.6, (1 + len(models)) * 2.65 * aspect + 0.6))

    # ---- Fila 0: imagenes y mascara, con la huella del token de ejemplo ----
    kp = token_at(pr, ex_r, ex_c) if pr is not None else None
    for ax, title, img in [(axes[0, 0], "T1 (RGB)", rgb(t1, lo, hi)),
                           (axes[0, 1], "T2 (RGB)", rgb(t2, lo, hi)),
                           (axes[0, 2], "Máscara OSCD", mask)]:
        ax.imshow(img, cmap="Greys" if img.ndim == 2 else None, interpolation="nearest")
        ax.set_title(title, loc="left")
        if pr is not None:
            draw_box(ax, pr, float(pr["center_row_10m"][kp]), float(pr["center_col_10m"][kp]))
            draw_box(ax, data["clay"], ex_r, ex_c, lw=1.0)
        else:
            draw_box(ax, data["clay"], ex_r, ex_c, lw=1.2, ring=ring)

    # ---- Filas 1-3: un modelo por fila ----
    cat_cmap = ListedColormap([CAT_COLORS[i][0] for i in range(5)])
    for row, m in enumerate(models, start=1):
        d = data[m]
        dist = d["dist"].astype(np.float64)
        detected = dist > np.percentile(dist, q)
        k = token_at(d, ex_r, ex_c)
        kr, kc = float(d["center_row_10m"][k]), float(d["center_col_10m"][k])

        panels = [
            ("Máscara en su grilla (p)", raster(d, d["p"]), dict(cmap="Greys", vmin=0, vmax=1)),
            ("Distancia coseno", raster(d, dist),
             dict(cmap="magma", vmin=0, vmax=float(np.quantile(dist, 0.99)))),
            (f"Detección vs. OSCD (top {100 - q:g} %)", raster(d, categories(d, detected).astype(float)),
             dict(cmap=cat_cmap, vmin=-0.5, vmax=4.5)),
        ]
        for col, (title, (grid, extent), kw) in enumerate(panels):
            ax = axes[row, col]
            im = ax.imshow(grid, extent=extent, interpolation="nearest", **kw)
            if col == 1:
                cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
                cb.ax.tick_params(labelsize=7)
            if col == 1:
                ax.contour(mask, levels=[0.5], colors="#3fd0ff", linewidths=0.6)
            draw_box(ax, d, kr, kc, ring=ring)
            ax.set_title(title, loc="left", fontsize=8.5)
        axes[row, 0].set_ylabel(f"{NAMES[m]}\n{int(d['token_size_m'])} m por token",
                                fontsize=9.5, fontweight="bold", color="#1b1b1a")

    for ax in axes.flat:
        ax.set_xlim(zone[0], zone[1]); ax.set_ylim(zone[2], zone[3])
        ax.set_xticks([]); ax.set_yticks([])
        for side in ax.spines.values():
            side.set_visible(False)

    handles = [Patch(facecolor=CAT_COLORS[i][0], edgecolor="#9a9993", label=CAT_COLORS[i][1]) for i in range(5)]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.03))
    quien = "a los tres modelos" if pr is not None else "a Clay y SatMAE"
    titulo = f"zona común {quien}"
    if args.parche:
        n = args.parche // (int(data["clay"]["token_size_m"]) // 10)
        titulo = f"parche de {n}×{n} tokens"
    fig.suptitle(f"{args.region}: {titulo} ({(r1 - r0) / 100:.2f} km × "
                 f"{(c1 - c0) / 100:.2f} km)", x=0.01, ha="left", fontsize=11, fontweight="bold")
    caja = ("80 m en Clay y SatMAE, 480 m en Prithvi" if pr is not None
            else "80 m" if args.parche else "recuadro de 80 m, señalado con un círculo")
    fig.text(0.01, -0.06 * 4 / (1 + len(models)),
             f"Recuadro amarillo: token de ejemplo ({caja}). Contorno celeste: "
             f"cambio según OSCD.\nDetección: el {100 - q:g} % de tokens con mayor distancia en la escena "
             "(sin etiquetas); solo ilustrativa, las métricas del protocolo no usan umbral.",
             fontsize=7.5, color="#7a7974")
    fig.tight_layout(rect=(0, 0.02, 1, 1))

    out = args.results_dir / "visualizacion" / f"fig_token_ejemplo_{args.region}{'_clay_satmae' if pr is None else ''}{f'_parche{args.parche}' if args.parche else ''}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    csv_out = out.with_suffix(".csv")
    import csv
    with open(csv_out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows_csv[0].keys()))
        wr.writeheader(); wr.writerows(rows_csv)
    print(f"Token de ejemplo en (fila, col) 10 m = ({ex_r:.0f}, {ex_c:.0f}). Figura: {out}")
    for r in rows_csv:
        print(r)


if __name__ == "__main__":
    main()
