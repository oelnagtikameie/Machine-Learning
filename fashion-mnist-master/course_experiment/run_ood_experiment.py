import argparse
import csv
import gzip
import json
import math
import os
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
    batch_size: int
    epochs: int
    lr: float
    svm_iter: int
    run_tsne: bool
    include_color_aug: bool
    tsne_samples: int
    device: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fashion-MNIST OOD color generalization experiment"
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=str(Path(__file__).resolve().parents[1] / "data" / "fashion"),
        help="Directory containing Fashion-MNIST gzip IDX files.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(Path(__file__).resolve().parent / "outputs"),
        help="Directory for experiment outputs.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-limit", type=int, default=None)
    parser.add_argument("--test-limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--svm-iter", type=int, default=1000)
    parser.add_argument("--run-tsne", action="store_true")
    parser.add_argument(
        "--include-color-aug",
        action="store_true",
        help="Also run a CNN trained with random color augmentation.",
    )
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


def load_idx_fashion_mnist(data_dir: Path, kind: str) -> tuple[np.ndarray, np.ndarray]:
    labels_path = data_dir / f"{kind}-labels-idx1-ubyte.gz"
    images_path = data_dir / f"{kind}-images-idx3-ubyte.gz"
    if not labels_path.exists() or not images_path.exists():
        raise FileNotFoundError(f"Missing Fashion-MNIST files in {data_dir}")

    with gzip.open(labels_path, "rb") as label_file:
        labels = np.frombuffer(label_file.read(), dtype=np.uint8, offset=8)

    with gzip.open(images_path, "rb") as image_file:
        images = np.frombuffer(image_file.read(), dtype=np.uint8, offset=16)
        images = images.reshape(len(labels), 28, 28)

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
    distances = np.linalg.norm(fg - bg, axis=1)

    tries = 0
    while np.any(distances < min_distance) and tries < 20:
        mask = distances < min_distance
        fg[mask] = rng.random((int(mask.sum()), 3), dtype=np.float32)
        distances = np.linalg.norm(fg - bg, axis=1)
        tries += 1

    hard_mask = distances < min_distance
    fg[hard_mask] = 1.0 - bg[hard_mask]
    return bg, fg


def colorize_images(
    images: np.ndarray,
    mode: str,
    seed: int = 0,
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
            bg, fg = bg_colors.astype(np.float32), fg_colors.astype(np.float32)
    else:
        raise ValueError(f"Unknown color mode: {mode}")

    colored = alpha * fg[:, None, None, :] + (1.0 - alpha) * bg[:, None, None, :]
    return np.transpose(colored, (0, 3, 1, 2)).astype(np.float32)


def foreground_distance_preprocess(rgb: np.ndarray) -> np.ndarray:
    # Estimate background color from image corners, then measure distance from it.
    x = np.transpose(rgb, (0, 2, 3, 1))
    corners = np.stack(
        [x[:, 0, 0, :], x[:, 0, -1, :], x[:, -1, 0, :], x[:, -1, -1, :]], axis=1
    )
    bg = corners.mean(axis=1)[:, None, None, :]
    distance = np.linalg.norm(x - bg, axis=3)
    max_distance = distance.reshape(distance.shape[0], -1).max(axis=1)
    max_distance = np.maximum(max_distance, 1e-6)[:, None, None]
    gray = distance / max_distance
    return gray[:, None, :, :].astype(np.float32)


def features_from_rgb(rgb: np.ndarray, mode: str) -> np.ndarray:
    if mode == "raw_rgb":
        return rgb.reshape(rgb.shape[0], -1)
    if mode == "foreground_distance":
        gray = foreground_distance_preprocess(rgb)
        return gray.reshape(gray.shape[0], -1)
    raise ValueError(f"Unknown feature mode: {mode}")


def save_sample_images(
    train_rgb: np.ndarray, test_rgb: np.ndarray, labels: np.ndarray, output_dir: Path
) -> None:
    fig, axes = plt.subplots(2, 8, figsize=(12, 4))
    for row, images in enumerate([train_rgb, test_rgb]):
        for col in range(8):
            ax = axes[row, col]
            image = np.transpose(images[col], (1, 2, 0))
            ax.imshow(np.clip(image, 0, 1))
            ax.set_title(CLASS_NAMES[int(labels[col])], fontsize=8)
            ax.axis("off")
    axes[0, 0].set_ylabel("train", fontsize=10)
    axes[1, 0].set_ylabel("test", fontsize=10)
    fig.suptitle("Modified Fashion-MNIST samples")
    fig.tight_layout()
    fig.savefig(output_dir / "sample_images.png", dpi=180)
    plt.close(fig)


def save_confusion(
    y_true: np.ndarray, y_pred: np.ndarray, title: str, output_path: Path
) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(10), normalize="true")
    fig, ax = plt.subplots(figsize=(8, 7))
    display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASS_NAMES)
    display.plot(ax=ax, cmap="Blues", values_format=".2f", colorbar=False)
    ax.set_title(title)
    plt.xticks(rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def write_classification_report(
    y_true: np.ndarray, y_pred: np.ndarray, output_path: Path
) -> None:
    report = classification_report(
        y_true,
        y_pred,
        labels=np.arange(10),
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0,
    )
    output_path.write_text(report, encoding="utf-8")


def run_svm(
    name: str,
    feature_mode: str,
    train_rgb: np.ndarray,
    train_labels: np.ndarray,
    test_rgb: np.ndarray,
    test_labels: np.ndarray,
    args: argparse.Namespace,
    output_dir: Path,
) -> dict:
    print(f"[SVM] Training {name} with feature mode: {feature_mode}")
    x_train = features_from_rgb(train_rgb, feature_mode)
    x_test = features_from_rgb(test_rgb, feature_mode)

    model = make_pipeline(
        StandardScaler(),
        SGDClassifier(
            loss="hinge",
            alpha=1e-4,
            max_iter=args.svm_iter,
            tol=1e-3,
            random_state=args.seed,
            n_jobs=-1,
        ),
    )
    started = time.time()
    model.fit(x_train, train_labels)
    elapsed = time.time() - started

    train_pred = model.predict(x_train)
    test_pred = model.predict(x_test)
    train_acc = accuracy_score(train_labels, train_pred)
    test_acc = accuracy_score(test_labels, test_pred)

    save_confusion(
        test_labels,
        test_pred,
        f"{name} normalized confusion matrix",
        output_dir / f"confusion_{name}.png",
    )
    write_classification_report(
        test_labels, test_pred, output_dir / f"classification_report_{name}.txt"
    )

    return {
        "model": name,
        "type": "traditional_ml",
        "feature_mode": feature_mode,
        "train_accuracy": float(train_acc),
        "test_accuracy": float(test_acc),
        "train_seconds": float(elapsed),
    }


class FashionColorDataset(Dataset):
    def __init__(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        mode: str,
        seed: int = 0,
    ) -> None:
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

    def _colorize_tensor(self, alpha: torch.Tensor, index: int) -> torch.Tensor:
        if self.mode == "bw":
            return alpha.repeat(3, 1, 1)

        if self.mode == "random_static":
            assert self.bg is not None and self.fg is not None
            bg = self.bg[index].view(3, 1, 1)
            fg = self.fg[index].view(3, 1, 1)
            return alpha * fg + (1.0 - alpha) * bg

        if self.mode == "random_aug":
            bg = torch.rand(3, 1, 1)
            fg = torch.rand(3, 1, 1)
            if torch.norm(fg.flatten() - bg.flatten()) < 0.35:
                fg = 1.0 - bg
            return alpha * fg + (1.0 - alpha) * bg

        raise ValueError(f"Unknown dataset mode: {self.mode}")

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        alpha = self.images[index].unsqueeze(0)
        image = self._colorize_tensor(alpha, index)
        return image, self.labels[index]


class ArrayImageDataset(Dataset):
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
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.30),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.20),
            nn.Linear(128, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def evaluate_cnn(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    correct = 0
    total = 0
    all_pred: list[np.ndarray] = []
    all_true: list[np.ndarray] = []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            pred = logits.argmax(dim=1)
            correct += int((pred == y).sum().item())
            total += int(y.numel())
            all_pred.append(pred.cpu().numpy())
            all_true.append(y.cpu().numpy())
    return correct / max(total, 1), np.concatenate(all_true), np.concatenate(all_pred)


def train_cnn_with_datasets(
    name: str,
    train_dataset: Dataset,
    train_eval_dataset: Dataset,
    test_dataset: Dataset,
    args: argparse.Namespace,
    output_dir: Path,
) -> dict:
    device = torch.device(args.device)
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0
    )
    train_eval_loader = DataLoader(
        train_eval_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0
    )
    test_loader = DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0
    )

    model = SmallCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()
    history = []
    started = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        seen = 0
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * int(y.numel())
            seen += int(y.numel())

        train_acc, _, _ = evaluate_cnn(model, train_eval_loader, device)
        test_acc, _, _ = evaluate_cnn(model, test_loader, device)
        row = {
            "epoch": epoch,
            "loss": total_loss / max(seen, 1),
            "train_accuracy": train_acc,
            "test_accuracy": test_acc,
        }
        history.append(row)
        print(
            f"[CNN] {name} epoch {epoch}/{args.epochs}: "
            f"loss={row['loss']:.4f}, train_acc={train_acc:.4f}, test_acc={test_acc:.4f}"
        )

    elapsed = time.time() - started
    train_acc, train_true, train_pred = evaluate_cnn(model, train_eval_loader, device)
    test_acc, test_true, test_pred = evaluate_cnn(model, test_loader, device)

    save_confusion(
        test_true,
        test_pred,
        f"{name} normalized confusion matrix",
        output_dir / f"confusion_{name}.png",
    )
    write_classification_report(
        test_true, test_pred, output_dir / f"classification_report_{name}.txt"
    )

    history_path = output_dir / f"history_{name}.csv"
    with history_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file, fieldnames=["epoch", "loss", "train_accuracy", "test_accuracy"]
        )
        writer.writeheader()
        writer.writerows(history)

    torch.save(model.state_dict(), output_dir / f"{name}.pt")

    return {
        "model": name,
        "type": "neural_network",
        "train_accuracy": float(train_acc),
        "test_accuracy": float(test_acc),
        "train_seconds": float(elapsed),
        "history": history,
    }


def run_cnn(
    name: str,
    train_mode: str,
    train_images: np.ndarray,
    train_labels: np.ndarray,
    test_images: np.ndarray,
    test_labels: np.ndarray,
    args: argparse.Namespace,
    output_dir: Path,
) -> dict:
    print(f"[CNN] Training {name} with train mode: {train_mode}")
    train_dataset = FashionColorDataset(train_images, train_labels, train_mode, args.seed)
    train_eval_dataset = FashionColorDataset(train_images, train_labels, "bw", args.seed)
    test_dataset = FashionColorDataset(test_images, test_labels, "random_static", args.seed + 1)
    result = train_cnn_with_datasets(
        name, train_dataset, train_eval_dataset, test_dataset, args, output_dir
    )
    result["feature_mode"] = train_mode
    return result


def run_cnn_foreground_preprocess(
    name: str,
    train_rgb: np.ndarray,
    train_labels: np.ndarray,
    test_rgb: np.ndarray,
    test_labels: np.ndarray,
    args: argparse.Namespace,
    output_dir: Path,
) -> dict:
    print(f"[CNN] Training {name} with foreground-distance preprocessing")
    train_gray = foreground_distance_preprocess(train_rgb)
    test_gray = foreground_distance_preprocess(test_rgb)
    train_three = np.repeat(train_gray, 3, axis=1)
    test_three = np.repeat(test_gray, 3, axis=1)
    train_dataset = ArrayImageDataset(train_three, train_labels)
    train_eval_dataset = ArrayImageDataset(train_three, train_labels)
    test_dataset = ArrayImageDataset(test_three, test_labels)
    result = train_cnn_with_datasets(
        name, train_dataset, train_eval_dataset, test_dataset, args, output_dir
    )
    result["feature_mode"] = "foreground_distance"
    return result


def save_training_curves(results: list[dict], output_dir: Path) -> None:
    histories = [item for item in results if item.get("history")]
    if not histories:
        return

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for item in histories:
        history = item["history"]
        epochs = [row["epoch"] for row in history]
        axes[0].plot(epochs, [row["loss"] for row in history], marker="o", label=item["model"])
        axes[1].plot(
            epochs,
            [row["test_accuracy"] for row in history],
            marker="o",
            label=f"{item['model']} test",
        )
        axes[1].plot(
            epochs,
            [row["train_accuracy"] for row in history],
            linestyle="--",
            label=f"{item['model']} train",
        )

    axes[0].set_title("CNN training loss")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[1].set_title("CNN accuracy")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("accuracy")
    axes[0].legend()
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(output_dir / "cnn_training_curves.png", dpi=180)
    plt.close(fig)


def save_metrics(results: list[dict], output_dir: Path) -> None:
    slim_results = []
    for item in results:
        slim = {key: value for key, value in item.items() if key != "history"}
        slim_results.append(slim)

    with (output_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
        fieldnames = [
            "model",
            "type",
            "feature_mode",
            "train_accuracy",
            "test_accuracy",
            "train_seconds",
        ]
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in slim_results:
            writer.writerow(row)

    (output_dir / "metrics.json").write_text(
        json.dumps(slim_results, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def run_tsne_visualization(
    train_rgb: np.ndarray,
    train_labels: np.ndarray,
    test_rgb: np.ndarray,
    test_labels: np.ndarray,
    args: argparse.Namespace,
    output_dir: Path,
) -> None:
    print("[t-SNE] Preparing visualization")
    rng = np.random.default_rng(args.seed)
    train_count = min(args.tsne_samples // 2, len(train_labels))
    test_count = min(args.tsne_samples - train_count, len(test_labels))
    train_idx = rng.choice(len(train_labels), train_count, replace=False)
    test_idx = rng.choice(len(test_labels), test_count, replace=False)

    x_train = features_from_rgb(train_rgb[train_idx], "raw_rgb")
    x_test = features_from_rgb(test_rgb[test_idx], "raw_rgb")
    x = np.concatenate([x_train, x_test], axis=0)
    y = np.concatenate([train_labels[train_idx], test_labels[test_idx]], axis=0)
    split = np.array(["train"] * train_count + ["test"] * test_count)

    pca_components = min(50, x.shape[0] - 1, x.shape[1])
    x_reduced = PCA(n_components=pca_components, random_state=args.seed).fit_transform(x)
    perplexity = min(30, max(5, math.floor((x.shape[0] - 1) / 3)))
    embedding = TSNE(
        n_components=2,
        init="pca",
        learning_rate="auto",
        perplexity=perplexity,
        random_state=args.seed,
    ).fit_transform(x_reduced)

    fig, ax = plt.subplots(figsize=(7, 6))
    for split_name, marker in [("train", "o"), ("test", "^")]:
        mask = split == split_name
        ax.scatter(
            embedding[mask, 0],
            embedding[mask, 1],
            s=8,
            alpha=0.65,
            marker=marker,
            label=split_name,
        )
    ax.set_title("t-SNE by train/test split on raw RGB")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "tsne_split.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6))
    scatter = ax.scatter(embedding[:, 0], embedding[:, 1], c=y, s=8, cmap="tab10", alpha=0.75)
    ax.set_title("t-SNE by class label on raw RGB")
    colorbar = fig.colorbar(scatter, ticks=np.arange(10), ax=ax)
    colorbar.ax.set_yticklabels(CLASS_NAMES)
    fig.tight_layout()
    fig.savefig(output_dir / "tsne_label.png", dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir) / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)

    config = Config(
        data_dir=args.data_dir,
        output_dir=str(output_dir),
        seed=args.seed,
        train_limit=args.train_limit,
        test_limit=args.test_limit,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        svm_iter=args.svm_iter,
        run_tsne=args.run_tsne,
        include_color_aug=args.include_color_aug,
        tsne_samples=args.tsne_samples,
        device=args.device,
    )
    (output_dir / "config.json").write_text(
        json.dumps(asdict(config), ensure_ascii=False, indent=2), encoding="utf-8"
    )

    data_dir = Path(args.data_dir)
    train_images, train_labels = load_idx_fashion_mnist(data_dir, "train")
    test_images, test_labels = load_idx_fashion_mnist(data_dir, "t10k")
    train_images, train_labels = limit_data(train_images, train_labels, args.train_limit)
    test_images, test_labels = limit_data(test_images, test_labels, args.test_limit)

    print(f"Loaded train={len(train_labels)}, test={len(test_labels)}")
    train_rgb = colorize_images(train_images, "bw")
    test_rgb = colorize_images(test_images, "random", seed=args.seed + 1)
    save_sample_images(train_rgb, test_rgb, test_labels, output_dir)

    results: list[dict] = []
    results.append(
        run_svm(
            "svm_raw_rgb",
            "raw_rgb",
            train_rgb,
            train_labels,
            test_rgb,
            test_labels,
            args,
            output_dir,
        )
    )
    results.append(
        run_svm(
            "svm_foreground_distance",
            "foreground_distance",
            train_rgb,
            train_labels,
            test_rgb,
            test_labels,
            args,
            output_dir,
        )
    )
    results.append(
        run_cnn(
            "cnn_bw_baseline",
            "bw",
            train_images,
            train_labels,
            test_images,
            test_labels,
            args,
            output_dir,
        )
    )
    results.append(
        run_cnn_foreground_preprocess(
            "cnn_foreground_distance",
            train_rgb,
            train_labels,
            test_rgb,
            test_labels,
            args,
            output_dir,
        )
    )
    if args.include_color_aug:
        results.append(
            run_cnn(
                "cnn_color_aug",
                "random_aug",
                train_images,
                train_labels,
                test_images,
                test_labels,
                args,
                output_dir,
            )
        )

    if args.run_tsne:
        run_tsne_visualization(train_rgb, train_labels, test_rgb, test_labels, args, output_dir)

    save_training_curves(results, output_dir)
    save_metrics(results, output_dir)

    print("\nExperiment finished.")
    print(f"Outputs saved to: {output_dir}")
    print("\nAccuracy summary:")
    for row in results:
        print(
            f"- {row['model']}: train_acc={row['train_accuracy']:.4f}, "
            f"test_acc={row['test_accuracy']:.4f}"
        )


if __name__ == "__main__":
    main()
