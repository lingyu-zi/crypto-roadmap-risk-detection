import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import confusion_matrix


def plot_label_distribution(df, label_col="status_label", save_path=None):
    counts = df[label_col].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(["Higher-Risk (0)", "Lower-Risk (1)"], counts.values, color=["#e74c3c", "#2ecc71"])
    ax.set_title("Label Distribution")
    ax.set_ylabel("Count")
    for i, v in enumerate(counts.values):
        ax.text(i, v + 0.1, str(v), ha="center", fontweight="bold")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.show()


def plot_average_feature_by_label(df, feature_name, label_col="status_label", save_path=None):
    avg = df.groupby(label_col)[feature_name].mean()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(["Higher-Risk (0)", "Lower-Risk (1)"], [avg.get(0, 0), avg.get(1, 0)],
           color=["#e74c3c", "#2ecc71"])
    ax.set_title(f"Average {feature_name} by Label")
    ax.set_ylabel(f"Mean {feature_name}")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.show()


def plot_confusion_matrix_simple(y_true, y_pred, model_name="Model", save_path=None):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Pred: Higher-Risk", "Pred: Lower-Risk"],
                yticklabels=["True: Higher-Risk", "True: Lower-Risk"], ax=ax)
    ax.set_title(f"Confusion Matrix — {model_name}")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.show()


def plot_feature_importance(feature_names, importances, title="Feature Importance", save_path=None):
    sorted_idx = np.argsort(importances)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh([feature_names[i] for i in sorted_idx],
            [importances[i] for i in sorted_idx], color="#3498db")
    ax.set_title(title)
    ax.set_xlabel("Importance Score")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.show()


def plot_model_comparison(comparison_df, save_path=None):
    metrics = ["accuracy", "precision", "recall", "f1_score"]
    x = np.arange(len(comparison_df))
    width = 0.2
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, metric in enumerate(metrics):
        ax.bar(x + i * width, comparison_df[metric], width, label=metric.capitalize())
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(comparison_df["model"], rotation=10)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score")
    ax.set_title("Model Comparison")
    ax.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.show()
