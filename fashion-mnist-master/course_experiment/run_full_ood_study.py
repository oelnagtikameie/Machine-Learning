import argparse
import csv
import gzip
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import SGDClassifier
from sklearn.manifold import TSNE
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Dataset


CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]


@dataclass
class Config:
    data_dir: str
    output_dir: str
    seed: int
    train_limit: int | None
    test_limit: int | None
    epochs: int
    batch_size: int
    lr: float
    svm_iter: int
    svm_alphas: list[float]
    cnn_lrs: list[float]
    run_tsne: bool
    tsne_samples: int
    device: str


def parse_float_list(text: str) -> list[float]:
    return [float(item.strip()) for item in text.split(",") if item.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Full Fashion-MNIST OOD color generalization study"
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=str(Path(__file__).resolve().parents[1] / "data" / "fashion"),
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(Path(__file__).resolve().parent / "outputs_full"),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-limit", type=int, default=None)
    parser.add_argument("--test-limit", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--svm-iter", type=int, default=1000)
    parser.add_argument("--svm-alphas", type=parse_float_list, default=parse_float_list("1e-3,1e-4,1e-5"))
    parser.add_argument("--cnn-lrs", type=parse_float_list, default=parse_float_list("1e-3,5e-4"))
    parser.add_argument("--run-tsne", action="store_true")
    parser.add_argument("--tsne-samples", type=int, default=2000)
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        choices=["cpu", "cuda"],
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_idx(data_dir: Path, kind: str) -> tuple[np.ndarray, np.ndarray]:
    labels_path = data_dir / f"{kind}-labels-idx1-ubyte.gz"
    images_path = data_dir / f"{kind}-images-idx3-ubyte.gz"
    if not labels_path.exists() or not images_path.exists():
        raise FileNotFoundError(f"Missing Fashion-MNIST IDX gzip files in {data_dir}")

    with gzip.open(labels_path, "rb") as file:
        labels = np.frombuffer(file.read(), dtype=np.uint8, offset=8)
    with gzip.open(images_path, "rb") as file:
        images = np.frombuffer(file.read(), dtype=np.uint8, offset=16).reshape(-1, 28, 28)
    return images, labels


def limit_data(
    images: np.ndarray, labels: np.ndarray, limit: int | None
) -> tuple[np.ndarray, np.ndarray]:
    if limit is None:
        return images, labels
    return images[:limit], labels[:limit]


def sample_distinct_colors(
    rng: np.random.Generator, count: int, min_distance: float = 0.35
) -> tuple[np.ndarray, np.ndarray]:
    bg = rng.random((count, 3), dtype=np.float32)
    fg = rng.random((count, 3), dtype=np.float32)
    distance = np.linalg.norm(fg - bg, axis=1)
    for _ in range(30):
        mask = distance < min_distance
        if not np.any(mask):
            break
        fg[mask] = rng.random((int(mask.sum()), 3), dtype=np.float32)
        distance = np.linalg.norm(fg - bg, axis=1)
    mask = distance < min_distance
    fg[mask] = 1.0 - bg[mask]
    return bg, fg


def colorize(
    images: np.ndarray,
    mode: str,
    seed: int,
    bg_colors: np.ndarray | None = None,
    fg_colors: np.ndarray | None = None,
) -> np.ndarray:
    alpha = images.astype(np.float32) / 255.0
    alpha = alpha[..., None]
    count = images.shape[0]

    if mode == "bw":
        bg = np.zeros((count, 3), dtype=np.float32)
        fg = np.ones((count, 3), dtype=np.float32)
    elif mode == "random":
        if bg_colors is None or fg_colors is None:
            rng = np.random.default_rng(seed)
            bg, fg = sample_distinct_colors(rng, count)
        else:
            bg = bg_colors.astype(np.float32)
            fg = fg_colors.astype(np.float32)
    else:
        raise ValueError(f"Unknown color mode: {mode}")

    rgb = alpha * fg[:, None, None, :] + (1.0 - alpha) * bg[:, None, None, :]
    return np.transpose(rgb, (0, 3, 1, 2)).astype(np.float32)


def foreground_distance(rgb: np.ndarray) -> np.ndarray:
    x = np.transpose(rgb, (0, 2, 3, 1))
    corners = np.stack(
        [x[:, 0, 0, :], x[:, 0, -1, :], x[:, -1, 0, :], x[:, -1, -1, :]], axis=1
    )
    bg = corners.mean(axis=1)[:, None, None, :]
    distance = np.linalg.norm(x - bg, axis=3)
    scale = distance.reshape(distance.shape[0], -1).max(axis=1)
    scale = np.maximum(scale, 1e-6)[:, None, None]
    gray = distance / scale
    return gray[:, None, :, :].astype(np.float32)


def make_features(rgb: np.ndarray, feature_mode: str) -> np.ndarray:
    if feature_mode == "raw_rgb":
        return rgb.reshape(rgb.shape[0], -1)
    if feature_mode == "foreground_distance":
        return foreground_distance(rgb).reshape(rgb.shape[0], -1)
    raise ValueError(f"Unknown feature mode: {feature_mode}")


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, prefix: str) -> dict:
    macro = precision_recall_fscore_support(
        y_true, y_pred, labels=np.arange(10), average="macro", zero_division=0
    )
    weighted = precision_recall_fscore_support(
        y_true, y_pred, labels=np.arange(10), average="weighted", zero_division=0
    )
    return {
        f"{prefix}_accuracy": float(accuracy_score(y_true, y_pred)),
        f"{prefix}_macro_precision": float(macro[0]),
        f"{prefix}_macro_recall": float(macro[1]),
        f"{prefix}_macro_f1": float(macro[2]),
        f"{prefix}_weighted_f1": float(weighted[2]),
    }


def save_confusion(y_true: np.ndarray, y_pred: np.ndarray, title: str, path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(10), normalize="true")
    fig, ax = plt.subplots(figsize=(8, 7))
    display = ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES)
    display.plot(ax=ax, cmap="Blues", values_format=".2f", colorbar=False)
    ax.set_title(title)
    plt.xticks(rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_per_class_f1(y_true: np.ndarray, y_pred: np.ndarray, title: str, path: Path) -> None:
    _, _, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=np.arange(10), average=None, zero_division=0
    )
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.bar(CLASS_NAMES, f1, color="#4c78a8")
    ax.set_ylim(0, 1)
    ax.set_ylabel("F1-score")
    ax.set_title(title)
    plt.xticks(rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_reports(y_true: np.ndarray, y_pred: np.ndarray, name: str, output_dir: Path) -> None:
    report = classification_report(
        y_true,
        y_pred,
        labels=np.arange(10),
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0,
    )
    (output_dir / f"classification_report_{name}.txt").write_text(report, encoding="utf-8")
    save_confusion(y_true, y_pred, f"{name} normalized confusion matrix", output_dir / f"confusion_{name}.png")
    save_per_class_f1(y_true, y_pred, f"{name} per-class F1", output_dir / f"per_class_f1_{name}.png")


def save_sample_visuals(
    train_rgb: np.ndarray, test_rgb: np.ndarray, test_labels: np.ndarray, output_dir: Path
) -> None:
    fig, axes = plt.subplots(2, 8, figsize=(12, 4))
    for row, images in enumerate([train_rgb, test_rgb]):
        for col in range(8):
            ax = axes[row, col]
            ax.imshow(np.transpose(images[col], (1, 2, 0)))
            ax.set_title(CLASS_NAMES[int(test_labels[col])], fontsize=8)
            ax.axis("off")
    axes[0, 0].set_ylabel("train")
    axes[1, 0].set_ylabel("test")
    fig.suptitle("Train black-white images vs OOD random-color test images")
    fig.tight_layout()
    fig.savefig(output_dir / "sample_images.png", dpi=180)
    plt.close(fig)

    fg = foreground_distance(test_rgb[:8])
    fig, axes = plt.subplots(2, 8, figsize=(12, 4))
    for col in range(8):
        axes[0, col].imshow(np.transpose(test_rgb[col], (1, 2, 0)))
        axes[0, col].axis("off")
        axes[1, col].imshow(fg[col, 0], cmap="gray", vmin=0, vmax=1)
        axes[1, col].axis("off")
    axes[0, 0].set_ylabel("color")
    axes[1, 0].set_ylabel("foreground")
    fig.suptitle("Foreground-distance preprocessing examples")
    fig.tight_layout()
    fig.savefig(output_dir / "foreground_preprocess_examples.png", dpi=180)
    plt.close(fig)


def save_error_analysis(y_true: np.ndarray, y_pred: np.ndarray, name: str, output_dir: Path) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(10))
    rows = []
    for i in range(10):
        total = cm[i].sum()
        for j in range(10):
            if i != j and cm[i, j] > 0:
                rows.append(
                    {
                        "true_label": CLASS_NAMES[i],
                        "predicted_label": CLASS_NAMES[j],
                        "count": int(cm[i, j]),
                        "rate_in_true_class": float(cm[i, j] / max(total, 1)),
                    }
                )
    rows.sort(key=lambda item: item["count"], reverse=True)
    with (output_dir / f"top_confusions_{name}.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file, fieldnames=["true_label", "predicted_label", "count", "rate_in_true_class"]
        )
        writer.writeheader()
        writer.writerows(rows[:20])

    lines = [f"# {name} 错误分析", ""]
    lines.append("下表列出数量最多的错误分类对，可在报告的错误分析部分引用。")
    lines.append("")
    for item in rows[:10]:
        lines.append(
            f"- 真实类别 {item['true_label']} 被预测为 {item['predicted_label']}："
            f"{item['count']} 次，占该真实类别 {item['rate_in_true_class']:.2%}。"
        )
    lines.append("")
    lines.append("通常上衣类之间更容易混淆，例如 T-shirt/top、Pullover、Coat、Shirt，原因是轮廓和局部纹理相似。")
    (output_dir / f"error_analysis_{name}.md").write_text("\n".join(lines), encoding="utf-8")


def run_svm(
    name: str,
    group: str,
    feature_mode: str,
    alpha: float,
    train_rgb: np.ndarray,
    train_y: np.ndarray,
    test_rgb: np.ndarray,
    test_y: np.ndarray,
    args: argparse.Namespace,
    output_dir: Path,
) -> dict:
    print(f"[SVM] {name}: feature={feature_mode}, alpha={alpha}")
    x_train = make_features(train_rgb, feature_mode)
    x_test = make_features(test_rgb, feature_mode)
    model = make_pipeline(
        StandardScaler(),
        SGDClassifier(
            loss="hinge",
            alpha=alpha,
            max_iter=args.svm_iter,
            tol=1e-3,
            random_state=args.seed,
            n_jobs=-1,
        ),
    )
    started = time.time()
    model.fit(x_train, train_y)
    elapsed = time.time() - started
    train_pred = model.predict(x_train)
    test_pred = model.predict(x_test)
    save_reports(test_y, test_pred, name, output_dir)
    save_error_analysis(test_y, test_pred, name, output_dir)

    row = {
        "model": name,
        "group": group,
        "method": "linear_svm",
        "feature_mode": feature_mode,
        "alpha": alpha,
        "lr": "",
        "augmentation": "none",
        "train_seconds": float(elapsed),
    }
    row.update(compute_metrics(train_y, train_pred, "train"))
    row.update(compute_metrics(test_y, test_pred, "test"))
    return row


class ColorDataset(Dataset):
    def __init__(self, images: np.ndarray, labels: np.ndarray, mode: str, seed: int) -> None:
        self.images = torch.from_numpy(images.astype(np.float32) / 255.0)
        self.labels = torch.from_numpy(labels.astype(np.int64))
        self.mode = mode
        self.seed = seed
        if mode == "random_static":
            rng = np.random.default_rng(seed)
            bg, fg = sample_distinct_colors(rng, len(images))
            self.bg = torch.from_numpy(bg)
            self.fg = torch.from_numpy(fg)
        else:
            self.bg = None
            self.fg = None

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        alpha = self.images[index].unsqueeze(0)
        if self.mode == "bw":
            image = alpha.repeat(3, 1, 1)
        elif self.mode == "random_static":
            image = alpha * self.fg[index].view(3, 1, 1) + (1.0 - alpha) * self.bg[index].view(3, 1, 1)
        elif self.mode == "random_aug":
            bg = torch.rand(3, 1, 1)
            fg = torch.rand(3, 1, 1)
            if torch.norm(bg.flatten() - fg.flatten()) < 0.35:
                fg = 1.0 - bg
            image = alpha * fg + (1.0 - alpha) * bg
        else:
            raise ValueError(f"Unknown color dataset mode: {self.mode}")
        return image, self.labels[index]


class TensorDataset(Dataset):
    def __init__(self, images: np.ndarray, labels: np.ndarray) -> None:
        self.images = torch.from_numpy(images.astype(np.float32))
        self.labels = torch.from_numpy(labels.astype(np.int64))

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.images[index], self.labels[index]


class SmallCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Dropout(0.30),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.20),
            nn.Linear(128, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def evaluate_cnn(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    y_true = []
    y_pred = []
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            pred = model(x).argmax(dim=1)
            correct += int((pred == y).sum().item())
            total += int(y.numel())
            y_true.append(y.cpu().numpy())
            y_pred.append(pred.cpu().numpy())
    return correct / max(total, 1), np.concatenate(y_true), np.concatenate(y_pred)


def train_cnn(
    name: str,
    group: str,
    feature_mode: str,
    augmentation: str,
    train_dataset: Dataset,
    train_eval_dataset: Dataset,
    test_dataset: Dataset,
    args: argparse.Namespace,
    output_dir: Path,
    lr: float,
) -> dict:
    print(f"[CNN] {name}: feature={feature_mode}, aug={augmentation}, lr={lr}")
    device = torch.device(args.device)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    train_eval_loader = DataLoader(train_eval_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    model = SmallCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    history = []
    started = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        total = 0
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * int(y.numel())
            total += int(y.numel())
        train_acc, _, _ = evaluate_cnn(model, train_eval_loader, device)
        test_acc, _, _ = evaluate_cnn(model, test_loader, device)
        history.append(
            {
                "model": name,
                "epoch": epoch,
                "loss": total_loss / max(total, 1),
                "train_accuracy": train_acc,
                "test_accuracy": test_acc,
            }
        )
        print(
            f"[CNN] {name} epoch {epoch}/{args.epochs}: "
            f"loss={history[-1]['loss']:.4f}, train={train_acc:.4f}, test={test_acc:.4f}"
        )

    elapsed = time.time() - started
    _, train_true, train_pred = evaluate_cnn(model, train_eval_loader, device)
    _, test_true, test_pred = evaluate_cnn(model, test_loader, device)
    save_reports(test_true, test_pred, name, output_dir)
    save_error_analysis(test_true, test_pred, name, output_dir)
    torch.save(model.state_dict(), output_dir / f"{name}.pt")

    with (output_dir / f"history_{name}.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file, fieldnames=["model", "epoch", "loss", "train_accuracy", "test_accuracy"]
        )
        writer.writeheader()
        writer.writerows(history)

    row = {
        "model": name,
        "group": group,
        "method": "cnn",
        "feature_mode": feature_mode,
        "alpha": "",
        "lr": lr,
        "augmentation": augmentation,
        "train_seconds": float(elapsed),
    }
    row.update(compute_metrics(train_true, train_pred, "train"))
    row.update(compute_metrics(test_true, test_pred, "test"))
    row["history"] = history
    return row


def make_cnn_datasets(
    feature_mode: str,
    augmentation: str,
    train_images: np.ndarray,
    train_y: np.ndarray,
    test_images: np.ndarray,
    test_y: np.ndarray,
    train_rgb: np.ndarray,
    test_rgb: np.ndarray,
    seed: int,
) -> tuple[Dataset, Dataset, Dataset]:
    if feature_mode == "raw_rgb":
        train_dataset = ColorDataset(train_images, train_y, augmentation, seed)
        train_eval_dataset = ColorDataset(train_images, train_y, "bw", seed)
        test_dataset = ColorDataset(test_images, test_y, "random_static", seed + 1)
        return train_dataset, train_eval_dataset, test_dataset

    if feature_mode == "foreground_distance":
        train_fg = np.repeat(foreground_distance(train_rgb), 3, axis=1)
        test_fg = np.repeat(foreground_distance(test_rgb), 3, axis=1)
        dataset_train = TensorDataset(train_fg, train_y)
        dataset_test = TensorDataset(test_fg, test_y)
        return dataset_train, dataset_train, dataset_test

    raise ValueError(f"Unknown CNN feature mode: {feature_mode}")


def save_summary_charts(results: list[dict], output_dir: Path) -> None:
    rows = [row for row in results if "test_accuracy" in row]
    labels = [row["model"] for row in rows]
    x = np.arange(len(rows))

    fig, ax = plt.subplots(figsize=(max(9, len(rows) * 0.8), 4.8))
    ax.bar(x - 0.18, [row["train_accuracy"] for row in rows], width=0.36, label="train")
    ax.bar(x + 0.18, [row["test_accuracy"] for row in rows], width=0.36, label="test")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Accuracy")
    ax.set_title("Train/Test accuracy comparison")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "model_accuracy_comparison.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(max(9, len(rows) * 0.8), 4.8))
    ax.bar(labels, [row["test_macro_f1"] for row in rows], color="#59a14f")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Macro F1")
    ax.set_title("Test macro F1 comparison")
    plt.xticks(rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(output_dir / "model_macro_f1_comparison.png", dpi=180)
    plt.close(fig)

    histories = []
    for row in results:
        histories.extend(row.get("history", []))
    if histories:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
        for model in sorted({item["model"] for item in histories}):
            items = [item for item in histories if item["model"] == model]
            axes[0].plot([i["epoch"] for i in items], [i["loss"] for i in items], marker="o", label=model)
            axes[1].plot(
                [i["epoch"] for i in items],
                [i["test_accuracy"] for i in items],
                marker="o",
                label=f"{model} test",
            )
        axes[0].set_title("CNN loss")
        axes[0].set_xlabel("epoch")
        axes[0].set_ylabel("loss")
        axes[1].set_title("CNN test accuracy")
        axes[1].set_xlabel("epoch")
        axes[1].set_ylabel("accuracy")
        axes[0].legend(fontsize=8)
        axes[1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(output_dir / "cnn_training_curves_all.png", dpi=180)
        plt.close(fig)


def run_tsne(
    train_rgb: np.ndarray,
    train_y: np.ndarray,
    test_rgb: np.ndarray,
    test_y: np.ndarray,
    feature_mode: str,
    args: argparse.Namespace,
    output_dir: Path,
) -> None:
    print(f"[t-SNE] feature={feature_mode}")
    rng = np.random.default_rng(args.seed)
    train_count = min(args.tsne_samples // 2, len(train_y))
    test_count = min(args.tsne_samples - train_count, len(test_y))
    train_idx = rng.choice(len(train_y), train_count, replace=False)
    test_idx = rng.choice(len(test_y), test_count, replace=False)
    x_train = make_features(train_rgb[train_idx], feature_mode)
    x_test = make_features(test_rgb[test_idx], feature_mode)
    x = np.concatenate([x_train, x_test], axis=0)
    y = np.concatenate([train_y[train_idx], test_y[test_idx]], axis=0)
    split = np.array(["train"] * train_count + ["test"] * test_count)
    pca_components = min(50, x.shape[0] - 1, x.shape[1])
    x = PCA(n_components=pca_components, random_state=args.seed).fit_transform(x)
    perplexity = min(30, max(5, math.floor((x.shape[0] - 1) / 3)))
    embedding = TSNE(
        n_components=2,
        init="pca",
        learning_rate="auto",
        perplexity=perplexity,
        random_state=args.seed,
    ).fit_transform(x)

    fig, ax = plt.subplots(figsize=(7, 6))
    for split_name, marker in [("train", "o"), ("test", "^")]:
        mask = split == split_name
        ax.scatter(embedding[mask, 0], embedding[mask, 1], s=8, alpha=0.65, marker=marker, label=split_name)
    ax.set_title(f"t-SNE train/test split ({feature_mode})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / f"tsne_split_{feature_mode}.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6))
    scatter = ax.scatter(embedding[:, 0], embedding[:, 1], c=y, cmap="tab10", s=8, alpha=0.75)
    ax.set_title(f"t-SNE class labels ({feature_mode})")
    colorbar = fig.colorbar(scatter, ticks=np.arange(10), ax=ax)
    colorbar.ax.set_yticklabels(CLASS_NAMES)
    fig.tight_layout()
    fig.savefig(output_dir / f"tsne_label_{feature_mode}.png", dpi=180)
    plt.close(fig)


def write_metrics(results: list[dict], output_dir: Path) -> None:
    rows = []
    for row in results:
        rows.append({key: value for key, value in row.items() if key != "history"})
    fieldnames = [
        "model",
        "group",
        "method",
        "feature_mode",
        "alpha",
        "lr",
        "augmentation",
        "train_seconds",
        "train_accuracy",
        "train_macro_precision",
        "train_macro_recall",
        "train_macro_f1",
        "train_weighted_f1",
        "test_accuracy",
        "test_macro_precision",
        "test_macro_recall",
        "test_macro_f1",
        "test_weighted_f1",
    ]
    with (output_dir / "metrics_full.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    (output_dir / "metrics_full.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def write_report_summary(results: list[dict], output_dir: Path) -> None:
    rows = sorted(results, key=lambda item: item["test_accuracy"], reverse=True)
    lines = [
        "# 实验结果自动汇总",
        "",
        "## 模型总体表现",
        "",
        "| 模型 | 分组 | 训练准确率 | 测试准确率 | 测试 Macro-F1 |",
        "|---|---|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['model']} | {row['group']} | {row['train_accuracy']:.4f} | "
            f"{row['test_accuracy']:.4f} | {row['test_macro_f1']:.4f} |"
        )

    best = rows[0]
    lines.extend(
        [
            "",
            "## 可写入报告的结论提示",
            "",
            f"- 当前实验中测试准确率最高的模型是 `{best['model']}`，测试准确率为 {best['test_accuracy']:.4f}，测试 Macro-F1 为 {best['test_macro_f1']:.4f}。",
            "- 若 `raw_rgb` 模型训练准确率高但测试准确率低，说明颜色分布偏移会造成明显泛化下降。",
            "- 若 `foreground_distance` 模型测试性能更好，说明颜色无关预处理能削弱背景/前景随机颜色干扰，使模型更关注服饰形状。",
            "- 若随机颜色增强 CNN 优于黑白 CNN，说明让训练分布覆盖测试颜色变化有助于分布外泛化。",
            "- 混淆矩阵和错误分析文件可用于说明 Shirt、T-shirt/top、Pullover、Coat 等形状相近类别的错误来源。",
        ]
    )
    (output_dir / "report_result_summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    output_dir = Path(args.output_dir) / time.strftime("%Y%m%d_%H%M%S")
    output_dir.mkdir(parents=True, exist_ok=True)
    config = Config(
        data_dir=args.data_dir,
        output_dir=str(output_dir),
        seed=args.seed,
        train_limit=args.train_limit,
        test_limit=args.test_limit,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        svm_iter=args.svm_iter,
        svm_alphas=args.svm_alphas,
        cnn_lrs=args.cnn_lrs,
        run_tsne=args.run_tsne,
        tsne_samples=args.tsne_samples,
        device=args.device,
    )
    (output_dir / "config_full.json").write_text(
        json.dumps(asdict(config), ensure_ascii=False, indent=2), encoding="utf-8"
    )

    train_images, train_y = load_idx(Path(args.data_dir), "train")
    test_images, test_y = load_idx(Path(args.data_dir), "t10k")
    train_images, train_y = limit_data(train_images, train_y, args.train_limit)
    test_images, test_y = limit_data(test_images, test_y, args.test_limit)
    train_rgb = colorize(train_images, "bw", args.seed)
    test_rgb = colorize(test_images, "random", args.seed + 1)
    save_sample_visuals(train_rgb, test_rgb, test_y, output_dir)

    results = []

    results.append(
        run_svm(
            "svm_raw_rgb_alpha_1e-4",
            "baseline",
            "raw_rgb",
            1e-4,
            train_rgb,
            train_y,
            test_rgb,
            test_y,
            args,
            output_dir,
        )
    )
    results.append(
        run_svm(
            "svm_foreground_alpha_1e-4",
            "preprocessing",
            "foreground_distance",
            1e-4,
            train_rgb,
            train_y,
            test_rgb,
            test_y,
            args,
            output_dir,
        )
    )

    for alpha in args.svm_alphas:
        name = f"tune_svm_foreground_alpha_{alpha:g}".replace(".", "p").replace("-", "m")
        if abs(alpha - 1e-4) < 1e-12:
            continue
        results.append(
            run_svm(
                name,
                "parameter_tuning",
                "foreground_distance",
                alpha,
                train_rgb,
                train_y,
                test_rgb,
                test_y,
                args,
                output_dir,
            )
        )

    raw_train, raw_train_eval, raw_test = make_cnn_datasets(
        "raw_rgb", "bw", train_images, train_y, test_images, test_y, train_rgb, test_rgb, args.seed
    )
    results.append(
        train_cnn(
            "cnn_bw_baseline",
            "baseline",
            "raw_rgb",
            "bw",
            raw_train,
            raw_train_eval,
            raw_test,
            args,
            output_dir,
            args.lr,
        )
    )

    aug_train, aug_train_eval, aug_test = make_cnn_datasets(
        "raw_rgb", "random_aug", train_images, train_y, test_images, test_y, train_rgb, test_rgb, args.seed
    )
    results.append(
        train_cnn(
            "cnn_random_color_aug",
            "data_augmentation",
            "raw_rgb",
            "random_color",
            aug_train,
            aug_train_eval,
            aug_test,
            args,
            output_dir,
            args.lr,
        )
    )

    fg_train, fg_train_eval, fg_test = make_cnn_datasets(
        "foreground_distance",
        "none",
        train_images,
        train_y,
        test_images,
        test_y,
        train_rgb,
        test_rgb,
        args.seed,
    )
    results.append(
        train_cnn(
            "cnn_foreground_lr_default",
            "preprocessing",
            "foreground_distance",
            "none",
            fg_train,
            fg_train_eval,
            fg_test,
            args,
            output_dir,
            args.lr,
        )
    )

    for lr in args.cnn_lrs:
        if abs(lr - args.lr) < 1e-12:
            continue
        name = f"tune_cnn_foreground_lr_{lr:g}".replace(".", "p").replace("-", "m")
        train_dataset, train_eval_dataset, test_dataset = make_cnn_datasets(
            "foreground_distance",
            "none",
            train_images,
            train_y,
            test_images,
            test_y,
            train_rgb,
            test_rgb,
            args.seed,
        )
        results.append(
            train_cnn(
                name,
                "parameter_tuning",
                "foreground_distance",
                "none",
                train_dataset,
                train_eval_dataset,
                test_dataset,
                args,
                output_dir,
                lr,
            )
        )

    if args.run_tsne:
        run_tsne(train_rgb, train_y, test_rgb, test_y, "raw_rgb", args, output_dir)
        run_tsne(train_rgb, train_y, test_rgb, test_y, "foreground_distance", args, output_dir)

    save_summary_charts(results, output_dir)
    write_metrics(results, output_dir)
    write_report_summary(results, output_dir)

    print("\nFull study finished.")
    print(f"Outputs saved to: {output_dir}")
    for row in sorted(results, key=lambda item: item["test_accuracy"], reverse=True):
        print(
            f"- {row['model']}: train_acc={row['train_accuracy']:.4f}, "
            f"test_acc={row['test_accuracy']:.4f}, test_macro_f1={row['test_macro_f1']:.4f}"
        )


if __name__ == "__main__":
    main()
