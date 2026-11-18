import math
import matplotlib.pyplot as plt


def plot_ssl_curves(trainer, path: str, proj_dim: int | None = None) -> None:
    method_name = type(trainer.method).__name__ if getattr(trainer, "method", None) else ""
    n_panels = 3 if proj_dim is not None else 2
    fig, axes = plt.subplots(1, n_panels, figsize=(5 * n_panels, 4))
    axes = axes.flatten() if n_panels > 1 else [axes]

    axes[0].plot(trainer.history["loss"])
    axes[0].set(title=f"Loss {method_name}", xlabel="epoch")

    if proj_dim is not None:
        axes[1].plot(trainer.history["emb_std"], label="std des embeddings")
        axes[1].axhline(1 / math.sqrt(proj_dim), ls="--", c="gray", label="1/sqrt(d) (sain)")
        axes[1].set(title="Suivi du collapse", xlabel="epoch")
        axes[1].legend()

    if trainer.knn_history:
        epochs, acc = zip(*trainer.knn_history)
        axes[-1].plot(epochs, acc, marker="o")
    axes[-1].set(title="kNN (validation)", xlabel="epoch")

    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)