"""訓練數字模型：照類別平衡抽樣，加資料增強。

每個 epoch 結束用 val 的平均每類召回率評估，最好的存成 best.pt。
輸出在 runs/{experiment}/{時間}/：config.json、log.csv、best.pt。

用法：python -m hand_digits.train.train [--experiment baseline] [--epochs 30]
"""
import argparse
import csv
import json
import time
from datetime import datetime
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from hand_digits.data.augment import balanced_weights
from hand_digits.gestures import CLASS_NAMES
from hand_digits.train.dataset import HandDataset, seed_worker
from hand_digits.train.metrics import confusion_matrix, per_class_recall, predict
from hand_digits.train.model import build_model

RUNS_DIR = Path(__file__).resolve().parents[2] / "runs"


def make_loader(dataset, batch_size, workers, sampler=None):
    return DataLoader(
        dataset, batch_size=batch_size, sampler=sampler, num_workers=workers,
        worker_init_fn=seed_worker, persistent_workers=workers > 0, pin_memory=True,
    )


def train_one_epoch(model, loader, optimizer, scheduler, loss_fn, device):
    """回傳這個 epoch 的平均 loss。"""
    model.train()
    total, count = 0.0, 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = loss_fn(model(images), targets)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
        total += loss.item() * len(targets)
        count += len(targets)
    return total / count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", default="baseline")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--input-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    arguments = parser.parse_args()
    config = vars(arguments)

    run_dir = RUNS_DIR / arguments.experiment / datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True)
    (run_dir / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), "utf-8")
    torch.manual_seed(arguments.seed)
    device = torch.device("cuda")

    train_set = HandDataset("train", arguments.input_size, augment=True, seed=arguments.seed)
    val_set = HandDataset("val", arguments.input_size, augment=False)
    sampler = WeightedRandomSampler(
        balanced_weights(train_set.samples["digits"]), len(train_set), replacement=True,
        generator=torch.Generator().manual_seed(arguments.seed),
    )
    train_loader = make_loader(train_set, arguments.batch_size, arguments.workers, sampler)
    val_loader = make_loader(val_set, arguments.batch_size, arguments.workers)

    model = build_model().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=arguments.lr, weight_decay=arguments.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=arguments.epochs * len(train_loader),
    )
    loss_fn = nn.CrossEntropyLoss()

    best = -1.0
    with open(run_dir / "log.csv", "w", newline="", encoding="utf-8") as log_file:
        writer = csv.writer(log_file)
        writer.writerow(["epoch", "train_loss", "val_macro_recall",
                         *(f"val_recall_{name}" for name in CLASS_NAMES), "seconds"])
        for epoch in range(1, arguments.epochs + 1):
            start = time.time()
            train_loss = train_one_epoch(model, train_loader, optimizer, scheduler, loss_fn, device)
            recall = per_class_recall(confusion_matrix(*predict(model, val_loader, device)))
            macro = float(recall.mean())
            seconds = time.time() - start
            writer.writerow([epoch, f"{train_loss:.4f}", f"{macro:.4f}",
                             *(f"{value:.4f}" for value in recall), f"{seconds:.0f}"])
            log_file.flush()
            marker = ""
            if macro > best:
                best = macro
                torch.save({"model": model.state_dict(), "config": config, "epoch": epoch,
                            "val_macro_recall": macro}, run_dir / "best.pt")
                marker = "（目前最好）"
            print(f"epoch {epoch:>2}  loss {train_loss:.4f}  val 平均每類召回率 {macro:.4f}  "
                  f"{seconds:.0f} 秒{marker}", flush=True)
    print(f"完成，最好的 val 平均每類召回率 {best:.4f}，存在 {run_dir}")


if __name__ == "__main__":
    main()
