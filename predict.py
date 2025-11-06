from medmnist import PneumoniaMNIST

test_ds = PneumoniaMNIST(split="test", download=True, size=28, as_rgb=False)

import numpy as np


def to_xy(ds):
    X = ds.imgs.astype(np.float32) / 255.0  # (N, H, W)
    X = np.expand_dims(X, axis=-1)  # (N, H, W, 1)
    y = ds.labels.reshape(-1).astype(np.float32)  # (N,)
    return X, y


X_test, y_test = to_xy(test_ds)
print(X_test.shape, y_test.shape)

from tensorflow.keras.models import load_model

print("loading model...")
model = load_model("best_model.keras")
print("model loaded")
print(model.summary())

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)


def evaluate_and_plot_all(model, X_test, y_test, threshold=0.5):
    # Ensure numpy arrays and 1-D labels
    if hasattr(X_test, "numpy"):
        X_test_np = X_test.numpy()
    else:
        X_test_np = np.array(X_test)
    y_true = np.array(y_test).ravel()

    # Predictions: probabilities and hard preds
    y_prob = model.predict(X_test_np, verbose=0)
    y_prob = np.array(y_prob).ravel()  # (N,)
    y_pred = (y_prob >= threshold).astype(int)

    # Basic scalar metrics
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    print("Classification report (threshold = {:.2f}):\n".format(threshold))
    print(classification_report(y_true, y_pred, digits=4))

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    plt.figure(figsize=(5, 4))
    disp.plot(cmap="Blues", ax=plt.gca(), colorbar=False)
    plt.title("Confusion Matrix")
    plt.show()

    # ROC curve + AUC
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(5, 5))
    plt.plot(fpr, tpr, label=f"ROC AUC = {roc_auc:.4f}")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.show()

    # Precision-Recall curve + Average Precision (PR-AUC)
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    avg_prec = average_precision_score(y_true, y_prob)
    plt.figure(figsize=(5, 5))
    plt.plot(recall, precision, label=f"AP = {avg_prec:.4f}")
    # baseline
    baseline = y_true.mean()
    plt.plot(
        [0, 1],
        [baseline, baseline],
        linestyle="--",
        color="gray",
        label=f"Baseline={baseline:.3f}",
    )
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.legend(loc="lower left")
    plt.grid(alpha=0.3)
    plt.show()

    # Print scalar metrics
    print(f"Threshold = {threshold:.2f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1-score : {f1:.4f}")
    print(f"ROC AUC  : {roc_auc:.4f}")
    print(f"PR-AUC / Average Precision: {avg_prec:.4f}")

    # Optionally show top confused examples (if X_test is image-like)
    try:
        import math, itertools

        # Show up to 9 false negatives and 9 false positives
        fn_idx = np.where((y_true == 1) & (y_pred == 0))[0]
        fp_idx = np.where((y_true == 0) & (y_pred == 1))[0]
        # tn_idx = np.where((y_true == 0))

        def show_examples(indices, title, max_tiles=9):
            n = min(len(indices), max_tiles)
            if n == 0:
                print(f"No {title} examples to show.")
                return
            cols = min(3, n)
            rows = math.ceil(n / cols)
            plt.figure(figsize=(3 * cols, 3 * rows))
            for i, idx in enumerate(indices[:n]):
                ax = plt.subplot(rows, cols, i + 1)
                img = X_test_np[idx]
                # if channel-last with 1 channel, squeeze it
                if img.ndim == 3 and img.shape[-1] == 1:
                    img_show = img.squeeze(-1)
                    cmap = "gray"
                elif img.ndim == 3 and img.shape[-1] == 3:
                    img_show = img
                    cmap = None
                elif img.ndim == 2:
                    img_show = img
                    cmap = "gray"
                else:
                    img_show = img
                    cmap = "gray"
                plt.imshow(img_show, cmap=cmap)
                plt.title(f"idx:{idx}\ntrue:{y_true[idx]} p:{y_prob[idx]:.2f}")
                plt.axis("off")
            plt.suptitle(title)
            plt.tight_layout()
            plt.show()

        show_examples(fn_idx, "False Negatives (label=1, pred=0)")
        show_examples(fp_idx, "False Positives (label=0, pred=1)")
    except Exception as e:
        # if images not plottable, ignore
        print("Skipping example images display:", e)


evaluate_and_plot_all(model, X_test, y_test, threshold=0.5)
