import matplotlib.pyplot as plt
import numpy as np
from typing import Optional


def plot_matrices(
    matrices: np.ndarray,
    vmax: float = 1.0,
    vmin: Optional[float] = None,
    cmap: str = "plasma",
    shrink: float = 0.5,
    figsize=None,
):
    fig, ax = plt.subplots(nrows=1, ncols=len(matrices), figsize=figsize)
    if len(matrices) == 1:
        ax = [ax]

    for i, a in enumerate(ax):
        im = a.imshow(
            matrices[i], cmap=cmap, vmin=-vmax if vmin is None else vmin, vmax=vmax
        )
        a.axis("off")
    fig.colorbar(im, ax=ax, orientation="horizontal", location="bottom", shrink=shrink)
    return fig


def plot_image_values(images, values, vmax=None, vmin=-0.2, labels=None, size=14, fontsize=22, 
                      fontcolor_cutoff=0.5, fontcolor=['black', 'white'], colormap='Greys', figsize=None,
                      decimal_places=0):
    # Another useful function for plotting matrices
    font_properties = {'family': 'sans-serif', 'color':  'white', 'weight': 'bold', 'size': size}
    N, W, H = images.shape
    if figsize is None:
        figsize = (N*W, H)
    if vmax is None:
        vmax = np.max(np.abs(images))
    fig, ax = plt.subplots(ncols=N, nrows=1, figsize=figsize)
    if N == 1:
        ax = [ax]
    for i in range(N):
        for j in range(W):
            for k in range(H):
                if images[i][j, k] > fontcolor_cutoff:
                    ax[i].text(k, j, f'{values[i][j, k]:.{decimal_places}f}',
                            ha='center', va='center', color=fontcolor[1], fontdict=font_properties)
                else:
                    ax[i].text(k, j, f'{values[i][j, k]:.{decimal_places}f}',
                            ha='center', va='center', color=fontcolor[0], fontdict=font_properties)
        pic = ax[i].imshow(images[i],
                vmin=vmin, vmax=vmax, cmap=colormap)
        if labels is not None:
            ax[i].set_xlabel(labels[i], fontsize=fontsize)
        else:
            ax[i].set_xticks([])
            ax[i].set_yticks([])

    return fig

