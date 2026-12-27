import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

# Load confusion matrices
cm_body_raw = np.load("cm_body_raw.npy")
cm_body_filtered = np.load("cm_body_filtered.npy")
cm_total_filtered = np.load("cm_total_filtered.npy")

matrices = [
    cm_body_raw,
    cm_body_filtered,
    cm_total_filtered
]

titles = [
    "Unfiltered Body Acceleration",
    "Filtered Body Acceleration",
    "Filtered Total Acceleration"
]

labels = [
    "Walking",
    "Upstairs",
    "Downstairs",
    "Sitting",
    "Standing",
    "Laying"
]

# Common colour scale for fair visual comparison
vmax = max(matrix.max() for matrix in matrices)

fig, axes = plt.subplots(1, 3, figsize=(19, 6),
                         layout="constrained")

for ax, matrix, title in zip(axes, matrices, titles):

    accuracy = np.trace(matrix) / np.sum(matrix)

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=labels
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        colorbar=False,
        values_format="d",
        xticks_rotation=45,
        im_kw={"vmin": 0, "vmax": vmax}
    )

    ax.set_title(f"{title}\nAccuracy: {accuracy:.2%}")
    ax.set_xlabel("Predicted Activity")
    ax.set_ylabel("Actual Activity")

fig.colorbar(display.im_, ax=axes, label="Number of Samples")

fig.suptitle(
    "Human Activity Recognition — Confusion Matrix Comparison",
    fontsize=17,
    fontweight="bold"
)

plt.savefig(
    "figures/confusion_matrices.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()