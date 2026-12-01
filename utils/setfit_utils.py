import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from sentence_transformers import SentenceTransformer, losses
from sklearn.metrics import accuracy_score, confusion_matrix
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

MODEL_ID = "sentence-transformers/paraphrase-MiniLM-L3-v2"
DATASET_ID = "fancyzhx/ag_news"
SHOTS, ITERATIONS, BATCH_SIZE, LR = 8, 20, 16, 2e-5
CACHE_DIR = Path.home() / ".cache" / "setfit-few-shot-project"


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def load_news(seed=42):
    dataset = load_dataset(DATASET_ID)
    class_names = dataset["train"].features["label"].names
    pool = dataset["train"].to_pandas()[["text", "label"]]
    test = dataset["test"].to_pandas()[["text", "label"]]
    pool = pool.drop_duplicates("text")
    pool = pool.loc[~pool.text.isin(test.text)]
    sample = pool.groupby("label").sample(n=SHOTS, random_state=seed)
    train_texts, y_train = sample.text.tolist(), sample.label.to_numpy()
    test_texts, y_test = test.text.tolist(), test.label.to_numpy()
    assert not set(train_texts) & set(test_texts)
    return train_texts, y_train, test_texts, y_test, class_names


def build_pairs(labels, seed):
    rng = np.random.RandomState(seed)
    pairs = []
    for _ in range(ITERATIONS):
        for i, label in enumerate(labels):
            positive = rng.choice(np.flatnonzero(labels == label))
            negative = rng.choice(np.flatnonzero(labels != label))
            pairs.extend([(i, int(positive), 1.0), (i, int(negative), 0.0)])
    return pairs


def adam_groups(model, skip=()):
    groups = {0.0: [], 0.01: []}
    for name, parameter in model.named_parameters():
        if id(parameter) not in skip:
            decay = 0.0 if "bias" in name or "LayerNorm.weight" in name else 0.01
            groups[decay].append(parameter)
    return [
        {"params": parameters, "weight_decay": decay}
        for decay, parameters in groups.items()
        if parameters
    ]


def train_encoder(train_texts, y_train, device, seed=42):
    seed_everything(seed)
    pairs = build_pairs(y_train, seed)
    model = SentenceTransformer(MODEL_ID, device=device)
    model.max_seq_length = 256
    optimizer = torch.optim.AdamW(adam_groups(model), lr=LR)
    loader = DataLoader(
        pairs,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(np.ceil(0.1 * len(loader))), len(loader)
    )
    loss_fn, history = losses.CosineSimilarityLoss(model), []
    seed_everything(seed)
    model.train()
    for a, b, target in loader:
        features = [
            model.tokenize([train_texts[int(i)] for i in indices]) for indices in (a, b)
        ]
        features = [
            {key: value.to(device) for key, value in item.items()} for item in features
        ]
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(features, target.to(device=device, dtype=torch.float32))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        history.append(loss.item())
        if len(history) % 20 == 0:
            print(f"Шаг {len(history)}/{len(loader)}, loss = {history[-1]:.4f}")
    return model, history


def load_encoder(train_texts, y_train, device, seed=42):
    folder = CACHE_DIR / f"baseline_seed{seed}"
    if (folder / "encoder" / "config_sentence_transformers.json").exists():
        assert json.loads((folder / "train_texts.json").read_text()) == train_texts, (
            "В кеше другая выборка"
        )
        model = SentenceTransformer(str(folder / "encoder"), device=device)
        history = json.loads((folder / "history.json").read_text())
        print("Загружен дообученный энкодер из кеша")
    else:
        model, history = train_encoder(train_texts, y_train, device, seed)
        folder.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(folder / "encoder"))
        (folder / "history.json").write_text(json.dumps(history))
        (folder / "train_texts.json").write_text(
            json.dumps(train_texts, ensure_ascii=False)
        )
    model.eval()
    model.requires_grad_(False)
    return model, history


def plot_loss(history):
    steps = np.arange(1, len(history) + 1)
    fig, ax = plt.subplots(figsize=(8, 3.5), layout="constrained")
    ax.plot(steps, history, alpha=0.35, label="По батчам", color="steelblue")
    ax.plot(
        steps,
        pd.Series(history).rolling(8, min_periods=1).mean(),
        label="Среднее за 8 шагов",
        color="steelblue",
    )
    ax.set(xlabel="Шаг", ylabel="Loss", title="Контрастивное дообучение из бейзлайна")
    ax.legend()
    plt.show()


def plot_comparison(y_test, predictions, class_names):
    names = list(predictions)
    values = [accuracy_score(y_test, predictions[name]) for name in names]
    fig, ax = plt.subplots(figsize=(8, 3.5), layout="constrained")
    bars = ax.bar(names, values, color=["steelblue", "darkorange"])
    ax.bar_label(bars, labels=[f"{v:.2%}" for v in values], padding=4)
    ax.set(
        ylabel="Accuracy", ylim=(0, 1), title="Классификаторы на одинаковых эмбеддингах"
    )
    plt.show()

    matrices = [
        confusion_matrix(y_test, predictions[name], labels=np.arange(len(class_names)))
        for name in names
    ]
    vmax = max(matrix.max() for matrix in matrices)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax, name, matrix in zip(axes, names, matrices, strict=True):
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=vmax)
        ax.set(
            xticks=range(len(class_names)),
            yticks=range(len(class_names)),
            xticklabels=class_names,
            yticklabels=class_names,
            xlabel="Предсказанный класс",
            ylabel="Настоящий класс",
            title=name,
        )
        for i in range(len(class_names)):
            for j in range(len(class_names)):
                ax.text(
                    j,
                    i,
                    matrix[i, j],
                    ha="center",
                    va="center",
                    color="white" if matrix[i, j] > vmax / 2 else "black",
                )
    plt.show()
