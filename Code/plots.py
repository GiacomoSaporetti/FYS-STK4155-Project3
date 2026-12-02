import os

import matplotlib.pyplot as plt
import seaborn as sns



def heatmap(piv, xlabel, ylabel, title, fname):
    os.makedirs("figures", exist_ok=True)
    sns.heatmap(piv, annot=True, fmt=".4f", cmap="viridis", vmin=piv.min().min(), cbar_kws={"label": "validation accuracy"})
    plt.xlabel(xlabel); plt.ylabel(ylabel); plt.title(title)
    plt.savefig(f"figures/{fname}.pdf", bbox_inches="tight")
    plt.show()
