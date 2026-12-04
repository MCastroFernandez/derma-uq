"""Figure 3 (final): unrolled UCM with selected lesions, their thumbnails and icons.

Layout (as in the hand-made version of the paper):

    NEV / SK    [labels + icons + thumbnails]  |  [labels + icons + thumbnails]
                [NEV strip]                    |  [SK strip]
                [BCC strip]                    |  [MEL strip]
    BCC / MEL   [thumbnails + icons + labels]  |  [thumbnails + icons + labels]
                              legend

The lesions to show are given per class as a list of four numbers (the numbers on the
x-axis of the baseline figure), in the column order ``both, ai_only, panel_only, none``:

    fig3_highlight:
      NEV: [13, 62, 75, 118]
      ...

The column a number sits in decides its icons, so no rule for "AI correct" is needed.
Without this matrix the final figure is not drawn.
"""

import glob
import logging
import os

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import ListedColormap
from PIL import Image

from figlib.common import CLASSES, get_image_class_mapping, ucm_states
from figlib.plots_ucm import filter_entities

logger = logging.getLogger(__name__)

CATEGORIES = ["both", "ai_only", "panel_only", "none"]
ICONS_FOR = {"both": ["panel", "ai"], "ai_only": ["ai"], "panel_only": ["panel"], "none": ["none"]}
# Class code in the data -> name in the figure, and folder names to try in the image folder
DISPLAY = {"N": "NEV", "SK": "SK", "BCC": "BCC", "M": "MEL"}
FOLDERS = {"N": ["NEV", "N"], "SK": ["SK"], "BCC": ["BCC"], "M": ["MEL", "M"]}
ALIASES = {"NEV": "N", "N": "N", "SK": "SK", "BCC": "BCC", "MEL": "M", "M": "M"}
SHORT_METHOD = {"SingleModel": "SM", "Ensemble": "Ens.", "SWAG": "SWAG", "MCD": "MCD", "TTA": "TTA"}
# Keywords used to find the icon files when their names are not given in the settings
ICON_KEYWORDS = {"panel": ["panel", "expert", "people", "group", "team"],
                 "ai": ["ai", "robot", "model", "chip", "brain"],
                 "none": ["none", "cross", "x", "wrong", "incorrect"]}

UCM_CMAP = ["#1D3557", "#A8DADC", "#9A031E", "#FFCDB2"]  # codes 0 TC, 1 FU, 2 FC, 3 TU
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


# --- inputs ---------------------------------------------------------------------

def parse_highlight(highlight):
    """Settings matrix -> {class code: {category: index}}. Raises if it is incomplete."""
    if not highlight:
        raise ValueError("paper.fig3_highlight is missing: the final Figure 3 needs the matrix of "
                         "indices (rows NEV, SK, BCC, MEL; columns both, ai_only, panel_only, none).")
    out = {}
    for key, values in highlight.items():
        code = ALIASES.get(str(key).strip().upper())
        if code is None:
            raise ValueError(f"fig3_highlight: unknown class '{key}' (use NEV, SK, BCC, MEL)")
        if len(values) != 4:
            raise ValueError(f"fig3_highlight[{key}]: expected 4 numbers ({', '.join(CATEGORIES)}), got {values}")
        out[code] = dict(zip(CATEGORIES, [int(v) for v in values]))
    missing = [DISPLAY[c] for c in CLASSES if c not in out]
    if missing:
        raise ValueError(f"fig3_highlight: missing rows for {', '.join(missing)}")
    return out


def find_image(images_dir, cls, filename):
    """Path of <filename>.* inside the class folder (NEV or N, MEL or M, ...)."""
    stem = os.path.splitext(str(filename))[0]
    for folder in FOLDERS[cls]:
        d = os.path.join(images_dir, folder)
        if not os.path.isdir(d):
            continue
        for path in glob.glob(os.path.join(glob.escape(d), glob.escape(stem) + ".*")):
            if path.lower().endswith(IMG_EXT):
                return path
    tried = " or ".join(os.path.join(images_dir, f) for f in FOLDERS[cls])
    raise FileNotFoundError(f"Image {stem} not found in {tried}")


def square_thumbnail(path, size):
    """Centre crop to a square and resize to size x size pixels."""
    img = Image.open(path).convert("RGB")
    w, h = img.size
    s = min(w, h)
    img = img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    return np.asarray(img.resize((size, size), Image.LANCZOS))


def load_icons(icons_dir, icon_files=None):
    """{'panel'|'ai'|'none': RGBA array or None}. Names from the settings win; otherwise
    the files are matched by keyword. A missing icon is drawn as a simple symbol."""
    icon_files = icon_files or {}
    files = []
    if icons_dir and os.path.isdir(icons_dir):
        files = sorted(f for f in os.listdir(icons_dir) if f.lower().endswith(IMG_EXT))
    elif icons_dir:
        logger.warning(f"Icon folder not found: {icons_dir}. Using simple symbols.")
    icons = {}
    for kind, words in ICON_KEYWORDS.items():
        name = icon_files.get(kind)
        if name is None:
            stems = {f: os.path.splitext(f)[0].lower().replace("-", "_").replace(" ", "_") for f in files}
            hits = [f for f, s in stems.items() if any(w == p or (len(w) > 2 and w in s)
                                                        for w in words for p in s.split("_"))]
            name = hits[0] if hits else None
        path = os.path.join(icons_dir, name) if (icons_dir and name) else None
        if path and os.path.exists(path):
            icons[kind] = _trim_icon(Image.open(path).convert("RGBA"))
            logger.info(f"    icon '{kind}': {name}")
        else:
            icons[kind] = None
            logger.warning(f"    icon '{kind}' not found in {icons_dir}; drawing a simple symbol. "
                           f"Set paper.fig3_icons.{kind} to the file name.")
    return icons


def _trim_icon(img):
    """Cut away transparent or white margins so all icons get the same visible size."""
    arr = np.asarray(img)
    visible = (arr[..., 3] > 10) & (arr[..., :3].min(axis=2) < 245)
    if visible.any():
        ys, xs = np.where(visible)
        pad = max(2, int(0.03 * max(arr.shape[:2])))
        y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, arr.shape[0])
        x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, arr.shape[1])
        arr = arr[y0:y1, x0:x1]
    return arr


def selection_table(states, experts, picks):
    """Check the matrix against the data and return one row per selected lesion."""
    image_cols = states.columns.tolist()
    img_class = get_image_class_mapping(experts)
    names = {0: "TC", 1: "FU", 2: "FC", 3: "TU"}
    rows, problems = [], []
    for cls in CLASSES:
        for cat, idx in picks[cls].items():
            if not 1 <= idx <= len(image_cols):
                problems.append(f"{DISPLAY[cls]} {cat}: index {idx} is out of range 1-{len(image_cols)}")
                continue
            img = image_cols[idx - 1]
            true_cls = img_class.get(img, "")
            if true_cls != cls:
                problems.append(f"{DISPLAY[cls]} {cat}: index {idx} ({img}) is a "
                                f"{DISPLAY.get(true_cls, true_cls)} image, not {DISPLAY[cls]}")
                continue
            row = {"Class": DISPLAY[cls], "Category": cat, "Index": idx, "Filename": img}
            for ent in states.index:
                v = states.at[ent, img]
                row[ent] = names.get(int(v), "") if v == v else ""
            panel_correct = row["Panel"] in ("TC", "FU")
            if panel_correct != (cat in ("both", "panel_only")):
                logger.warning(f"    {DISPLAY[cls]} {cat}: index {idx} ({img}) has panel state {row['Panel']} "
                               f"(panel {'correct' if panel_correct else 'wrong'}). Check the matrix.")
            rows.append(row)
    if problems:
        raise ValueError("fig3_highlight does not match the data:\n  " + "\n  ".join(problems))
    return pd.DataFrame(rows)


# --- drawing --------------------------------------------------------------------

def _draw_icon(ax, kind, icon, x, y, h, aspect):
    """Draw one icon centred at (x, y) in axes fraction, height h (axes fraction)."""
    w = h * aspect
    if icon is not None:
        ih, iw = icon.shape[:2]
        w = h * aspect * iw / ih
        ax.imshow(icon, extent=(x - w / 2, x + w / 2, y - h / 2, y + h / 2),
                  transform=ax.transAxes, interpolation="lanczos", zorder=3, aspect="auto")
        ax.set_xlim(0, 1)  # older matplotlib rescales the axes to the image otherwise
        ax.set_ylim(0, 1)
    elif kind == "none":
        ax.plot([x - w / 2, x + w / 2], [y - h / 2, y + h / 2], color="black", lw=2, transform=ax.transAxes)
        ax.plot([x - w / 2, x + w / 2], [y + h / 2, y - h / 2], color="black", lw=2, transform=ax.transAxes)
    else:
        ax.text(x, y, "Panel" if kind == "panel" else "AI", transform=ax.transAxes, ha="center",
                va="center", fontsize=8, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="black", lw=1))
    return w


def _icon_row(ax, kinds, icons, y, h, aspect, gap):
    widths = []
    for k in kinds:
        icon = icons.get(k)
        widths.append(h * aspect * (icon.shape[1] / icon.shape[0]) if icon is not None else h * aspect)
    x = 0.5 - (sum(widths) + gap * (len(kinds) - 1)) / 2
    for k, w in zip(kinds, widths):
        _draw_icon(ax, k, icons.get(k), x + w / 2, y, h, aspect)
        x += w + gap


def _strip(ax, table, cols, global_idx, picked, fs, box_ext, show_ylabels=True):
    cmap = ListedColormap(UCM_CMAP)
    cmap.set_bad("white")
    sns.heatmap(table[cols].astype(float), ax=ax, cmap=cmap, cbar=False, vmin=0, vmax=3,
                linewidths=0.4, linecolor="white", xticklabels=False, yticklabels=True)
    ax.axhline(y=1, color="white", linewidth=2, zorder=5)
    ax.set_xticks(np.arange(0.5, len(cols), 1))
    ax.set_xticklabels([global_idx[c] for c in cols], rotation=90, fontsize=5.5 * fs)
    ax.tick_params(axis="y", labelsize=7 * fs, length=0, pad=2)
    ax.tick_params(axis="x", length=0, pad=1.5)
    ax.set_ylabel("")
    ax.set_xlabel("")
    if not show_ylabels:
        ax.set_yticks([])
    nrows = len(table)
    for c in picked:
        x = cols.index(c)
        ax.add_patch(mpatches.Rectangle((x, -0.2), 1, nrows + 0.2 + box_ext, fill=False, ec="black",
                                        lw=0.9, clip_on=False, zorder=6))


def plot_ucm_figure3(df_diff, df_corr, experts, out_path, highlight, images_dir, icons_dir=None,
                     icon_files=None, archs=None, methods=None, width=12.0, thumb_px=300,
                     dpi=600, font_scale=1.0, icon_scale=1.0):
    """Draw the final Figure 3 and return the table of selected lesions.

    ``width`` is the figure width in inches; the height follows from the content. The
    layout is compact so the figure can be scaled to the text width of an A4 page."""
    logger.info(f" -> Figure 3 (final): {out_path}")
    picks = parse_highlight(highlight)
    df_diff = filter_entities(df_diff, archs, methods)
    df_corr = filter_entities(df_corr, archs, methods)
    states = ucm_states(df_diff, df_corr)
    sel = selection_table(states, experts, picks)

    image_cols = states.columns.tolist()
    global_idx = {c: str(i + 1) for i, c in enumerate(image_cols)}
    img_class = get_image_class_mapping(experts)

    def short(name):
        if name == "Panel":
            return name
        arch, _, rest = name.partition(" (")
        meth = rest.rstrip(")")
        return f"{arch} ({SHORT_METHOD.get(meth, meth)})"

    panel = states.loc[["Panel"]]
    gap = pd.DataFrame(np.nan, index=[" "], columns=image_cols)
    table = pd.concat([panel, gap, states.drop(index="Panel")])
    table.index = [short(i) if i.strip() else i for i in table.index]
    nrows = len(table)

    icons = load_icons(icons_dir, icon_files)
    fs = font_scale

    # ---- layout in inches ----------------------------------------------------
    W = float(width)
    ylab_w = 0.085 * W            # room for the row names of the left strips
    col_gap = 0.25                # between the left and right column (divider in the middle)
    blk_w = (W - ylab_w - col_gap) / 2
    x_left, x_right = ylab_w, ylab_w + blk_w + col_gap
    ncols = max(sum(img_class.get(c) == cls for c in image_cols) for cls in CLASSES)
    cell = blk_w / ncols
    strip_h = cell * nrows        # square cells
    tick_h = 0.21 * fs            # rotated x tick numbers
    slot = blk_w / 4
    thumb = slot * 0.9
    icon_h = 0.27 * icon_scale
    lab_h = 0.21 * fs + icon_h    # image name + icons
    gap_v = 0.05
    legend_h = 0.3 * fs

    # from the top down
    heights = [lab_h, thumb, gap_v, strip_h, tick_h, gap_v * 2, strip_h, tick_h, gap_v, thumb, lab_h,
               gap_v * 2, legend_h]
    H = sum(heights)
    tops = np.cumsum([0] + heights[:-1])
    (t_lab1, t_th1, _, t_st1, _, _, t_st2, _, _, t_th2, t_lab2, _, t_leg) = tops

    fig = plt.figure(figsize=(W, H))

    def axes_in(x, top, w, h):
        return fig.add_axes([x / W, 1 - (top + h) / H, w / W, h / H])

    blocks = {"N": (x_left, "top"), "SK": (x_right, "top"), "BCC": (x_left, "bottom"), "M": (x_right, "bottom")}
    box_ext = tick_h / cell
    for cls, (x0, pos) in blocks.items():
        cols = [c for c in image_cols if img_class.get(c) == cls]
        rows = sel[sel["Class"] == DISPLAY[cls]].sort_values("Index")
        ax = axes_in(x0, t_st1 if pos == "top" else t_st2, cell * len(cols), strip_h)
        _strip(ax, table, cols, global_idx, rows["Filename"].tolist(), fs, box_ext,
               show_ylabels=(x0 == x_left))

        t_th, t_lab = (t_th1, t_lab1) if pos == "top" else (t_th2, t_lab2)
        for k, (_, r) in enumerate(rows.iterrows()):
            xc = x0 + slot * (k + 0.5)
            tax = axes_in(xc - thumb / 2, t_th, thumb, thumb)
            tax.imshow(square_thumbnail(find_image(images_dir, cls, r["Filename"]), thumb_px))
            tax.axis("off")

            lax = axes_in(xc - slot / 2, t_lab, slot, lab_h)
            lax.set_xlim(0, 1)
            lax.set_ylim(0, 1)
            lax.axis("off")
            aspect = lab_h / slot          # keeps icons square in this axes
            h = icon_h / lab_h
            label = f"{r['Index']} - {r['Filename']}"
            kinds = ICONS_FOR[r["Category"]]
            if pos == "top":
                lax.text(0.5, 0.97, label, ha="center", va="top", fontsize=7 * fs)
                _icon_row(lax, kinds, icons, 0.08 + h / 2, h, aspect, 0.03)
            else:
                _icon_row(lax, kinds, icons, 0.92 - h / 2, h, aspect, 0.03)
                lax.text(0.5, 0.03, label, ha="center", va="bottom", fontsize=7 * fs)

    # Row labels next to the first thumbnail, and the divider
    for (a, b), t_th in [(("N", "SK"), t_th1), (("BCC", "M"), t_th2)]:
        x_text = x_left + slot / 2 - thumb / 2 - 0.08
        fig.text(x_text / W, 1 - (t_th + thumb / 2) / H, f"{DISPLAY[a]} / {DISPLAY[b]}", ha="right",
                 va="center", fontsize=11 * fs, fontweight="bold", linespacing=1.3)
    x_div = (x_left + blk_w + x_right) / 2
    fig.add_artist(plt.Line2D([x_div / W] * 2, [1 - (t_lab2 + lab_h) / H, 1 - t_lab1 / H], color="black", lw=0.9))

    # Legend: UCM colours, then the icons
    leg_w = W * 0.9
    lg = axes_in((W - leg_w) / 2, t_leg, leg_w, legend_h)
    lg.set_xlim(0, 1)
    lg.set_ylim(0, 1)
    lg.set_xticks([])
    lg.set_yticks([])
    for sp in lg.spines.values():
        sp.set_linewidth(0.9)
    items = [("patch", UCM_CMAP[0], "True Certain"), ("patch", UCM_CMAP[1], "False Uncertain"),
             ("patch", UCM_CMAP[2], "False Certain"), ("patch", UCM_CMAP[3], "True Uncertain"),
             ("icon", "panel", "Panel correct"), ("icon", "ai", "AI model correct"), ("icon", "none", "None correct")]
    aspect = legend_h / leg_w
    step = 1 / len(items)
    for k, (kind, val, text) in enumerate(items):
        x = k * step + 0.015
        if kind == "patch":
            lg.add_patch(mpatches.Rectangle((x, 0.25), 0.03, 0.5, color=val, transform=lg.transAxes))
            tx = x + 0.037
        else:
            _icon_row_at(lg, val, icons, x + 0.015, 0.5, 0.7, aspect)
            tx = x + 0.037
        lg.text(tx, 0.5, text, va="center", ha="left", fontsize=8 * fs)

    plt.savefig(out_path, dpi=dpi, bbox_inches="tight", pad_inches=0.03)
    plt.close()
    return sel


def _icon_row_at(ax, kind, icons, x, y, h, aspect):
    _draw_icon(ax, kind, icons.get(kind), x, y, h, aspect)
