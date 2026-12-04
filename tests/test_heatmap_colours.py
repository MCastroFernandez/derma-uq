"""Check that the paper heatmaps draw kappa and rho in the right triangle and colour scale.

Renders a heatmap with known values, then reads back the pixel colour at the centre
of every cell and compares it with the colour each statistic should have.

    python -m pytest tests/        (or: python tests/test_heatmap_colours.py)
"""

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "paper"))

from figlib.common import COLOR_PALETTES  # noqa: E402
from figlib.plots_experts import draw_dual_heatmap  # noqa: E402


def _cell_colour(fig, ax, row, col):
    """RGB of the rendered pixel at the centre of heatmap cell (row, col)."""
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3] / 255.0
    x, y = ax.transData.transform((col + 0.5, row + 0.5))
    h = img.shape[0]
    return img[int(round(h - y)), int(round(x))]


def test_kappa_lower_rho_upper():
    names = ["A", "B", "C", "D"]
    rng = np.random.default_rng(0)
    kappa = pd.DataFrame(rng.uniform(0.45, 1.0, (4, 4)), index=names, columns=names)
    rho = pd.DataFrame(rng.uniform(0.2, 1.0, (4, 4)), index=names, columns=names)

    cmap_k = LinearSegmentedColormap.from_list("k", COLOR_PALETTES["Heatmaps (Continuous)"]["Kappa_Blue"])
    cmap_s = LinearSegmentedColormap.from_list("s", COLOR_PALETTES["Heatmaps (Continuous)"]["Spearman_Warm"])
    norm_k, norm_s = Normalize(0.43, 1.0), Normalize(0.16, 1.0)

    fig, ax = plt.subplots(figsize=(4, 4), dpi=100)
    draw_dual_heatmap(kappa, rho, ax, colorbars=True)

    # Check the colour bars as well: kappa's must use the blue scale, rho's the warm one
    titles = {a.get_title(): a for a in fig.axes if a is not ax}
    assert set(titles) == {r"$\kappa$", r"$\rho$"}

    for i in range(4):
        for j in range(4):
            got = _cell_colour(fig, ax, i, j)
            if i > j:  # lower triangle -> kappa
                want = np.array(cmap_k(norm_k(kappa.iloc[i, j]))[:3])
            elif i < j:  # upper triangle -> rho
                want = np.array(cmap_s(norm_s(rho.iloc[i, j]))[:3])
            else:  # diagonal stays empty (white)
                want = np.ones(3)
            # the annotation text could cover the exact centre pixel; sample a little off-centre if needed
            if np.abs(got - want).max() > 0.03:
                fig.canvas.draw()
                img = np.asarray(fig.canvas.buffer_rgba())[..., :3] / 255.0
                x, y = ax.transData.transform((j + 0.15, i + 0.15))
                got = img[int(round(img.shape[0] - y)), int(round(x))]
            assert np.abs(got - want).max() < 0.03, f"cell ({i},{j}): got {got}, expected {want}"

    # Colour bars: the top of each bar shows its scale's highest colour (value 1.0)
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3] / 255.0
    for title, cmap in ((r"$\kappa$", cmap_k), (r"$\rho$", cmap_s)):
        x, y = titles[title].transAxes.transform((0.5, 0.97))
        got = img[int(round(img.shape[0] - y)), int(round(x))]
        want = np.array(cmap(1.0)[:3])
        assert np.abs(got - want).max() < 0.05, f"colour bar {title}: got {got}, expected {want}"
    plt.close(fig)


if __name__ == "__main__":
    test_kappa_lower_rho_upper()
    print("OK: kappa is blue in the lower triangle, rho is warm in the upper triangle, colour bars match.")
