"""Train an LSTM + direct-history skip model on chronological SPEC branch-history CSVs.

Expected ../data/{train,val,test}.csv columns:
    pc,h0,...,h31,workload_id,raw_pc,taken

Run from the Neural-Branch-Prediction repo directory:
    python3 train_lstm.py --epochs 12 --batch-size 1024

The model uses only the PC ID and PREVIOUS branch outcomes. It predicts
conditional-branch direction offline; it does not simulate CPU speculation.
"""

import argparse
import csv
import json
import random
import time
from array import array
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT.parent / "data"
WORKLOADS = {
    0: "MCF", 1: "GCC", 2: "Perlbench", 3: "X264",
    4: "Leela", 5: "Deepsjeng", 6: "XZ", 7: "OMNeT++",
    8: "Xalancbmk", 9: "Exchange2", 10: "WRF", 11: "Imagick",
}


def load_split(name, vocab, fit=False):
    """Compact CSV loader: 32 MB of history per 1M samples, not Python lists."""
    path = DATA_DIR / f"{name}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run prepare_data.py first.")

    pc_buf = array("I")
    history_buf = bytearray()
    labels_buf = bytearray()
    workload_buf = bytearray()

    with path.open(newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        h_cols = [i for i, col in enumerate(header) if col.startswith("h") and col[1:].isdigit()]
        h_cols.sort(key=lambda i: int(header[i][1:]))
        if not h_cols:
            raise ValueError(f"No history columns h0... in {path}")
        pc_col = header.index("pc")
        y_col = header.index("taken")
        wid_col = header.index("workload_id")

        for row in reader:
            key = row[pc_col]  # string preserves even >64-bit composite PC IDs
            if fit and key not in vocab:
                vocab[key] = len(vocab) + 1  # reserve zero for unseen PCs
            pc_buf.append(vocab.get(key, 0))
            history_buf.extend(int(row[i]) for i in h_cols)
            labels_buf.append(int(row[y_col]))
            workload_buf.append(int(row[wid_col]))

    n = len(pc_buf)
    history_len = len(h_cols)
    if n == 0:
        raise ValueError(f"Empty split: {path}")
    data = {
        "pc": torch.from_numpy(np.frombuffer(pc_buf, dtype=np.uint32).astype(np.int64)),
        "hist": torch.from_numpy(np.frombuffer(history_buf, dtype=np.uint8).reshape(n, history_len).copy()),
        "y": torch.from_numpy(np.frombuffer(labels_buf, dtype=np.uint8).copy()),
        "wid": torch.from_numpy(np.frombuffer(workload_buf, dtype=np.uint8).copy()),
        "n": n,
        "h": history_len,
    }
    print(f"{name:5s}: {n:,} samples | history {history_len} | known PCs {len(vocab):,}", flush=True)
    return data


class AttentionLSTM(nn.Module):
    def __init__(self, num_pcs, history_length, embedding_dim=16, hidden_size=32):
        super().__init__()
        self.history_length = history_length
        self.pc_embedding = nn.Embedding(num_pcs + 1, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(input_size=1, hidden_size=hidden_size, batch_first=True)
        self.attention_score = nn.Linear(hidden_size, 1)
        self.classifier = nn.Sequential(
            nn.Linear(embedding_dim + hidden_size + history_length, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, pc_id, history):
        seq, _ = self.lstm(history.float().unsqueeze(-1))
        weights = torch.softmax(self.attention_score(seq).squeeze(-1), dim=1)
        context = (seq * weights.unsqueeze(-1)).sum(dim=1)
        features = torch.cat([self.pc_embedding(pc_id.long()), context, history.float()], dim=1)
        return self.classifier(features).squeeze(-1)


def iter_batches(data, batch_size, shuffle=False):
    indices = torch.randperm(data["n"]) if shuffle else torch.arange(data["n"])
    for start in range(0, data["n"], batch_size):
        idx = indices[start:start + batch_size]
        yield data["pc"][idx], data["hist"][idx], data["y"][idx], data["wid"][idx]


@torch.no_grad()
def evaluate(model, data, batch_size, per_workload=False):
    model.eval()
    total_loss = 0.0
    correct = 0
    workload_total = [0] * len(WORKLOADS)
    workload_correct = [0] * len(WORKLOADS)

    for pcs, histories, targets, wids in iter_batches(data, batch_size):
        targets_f = targets.float()
        logits = model(pcs, histories)
        total_loss += F.binary_cross_entropy_with_logits(logits, targets_f, reduction="sum").item()
        matches = (logits >= 0) == targets.bool()
        correct += matches.sum().item()
        if per_workload:
            for wid in WORKLOADS:
                mask = wids == wid
                workload_total[wid] += mask.sum().item()
                workload_correct[wid] += (matches & mask).sum().item()

    result = {"loss": total_loss / data["n"], "accuracy": correct / data["n"], "samples": data["n"]}
    if per_workload:
        result["workloads"] = [
            {
                "workload": name,
                "samples": workload_total[wid],
                "accuracy": workload_correct[wid] / workload_total[wid] if workload_total[wid] else None,
            }
            for wid, name in WORKLOADS.items()
        ]
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--hidden-size", type=int, default=32)
    parser.add_argument("--embedding-dim", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.001)
    args = parser.parse_args()

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    vocab = {}
    train = load_split("train", vocab, fit=True)
    val = load_split("val", vocab)
    test = load_split("test", vocab)
    if train["h"] != val["h"] or train["h"] != test["h"]:
        raise ValueError("History widths differ across splits")

    model = AttentionLSTM(len(vocab), train["h"], args.embedding_dim, args.hidden_size)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}", flush=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    checkpoint_dir = ROOT / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    checkpoint_path = checkpoint_dir / "lstm_skip_12workloads.pt"
    best_val_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        started = time.perf_counter()
        for pcs, histories, targets, _ in iter_batches(train, args.batch_size, shuffle=True):
            optimizer.zero_grad(set_to_none=True)
            logits = model(pcs, histories)
            loss = F.binary_cross_entropy_with_logits(logits, targets.float())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            loss_sum += loss.item() * len(pcs)

        metrics = evaluate(model, val, args.batch_size)
        print(
            f"Epoch {epoch}/{args.epochs} | Train loss {loss_sum/train['n']:.4f} "
            f"| Val loss {metrics['loss']:.4f} "
            f"| Val accuracy {metrics['accuracy']*100:.2f}% "
            f"| elapsed {time.perf_counter()-started:.1f}s", flush=True
        )
        if metrics["loss"] < best_val_loss:
            best_val_loss = metrics["loss"]
            torch.save({
                "model_state_dict": model.state_dict(),
                "pc_to_id": vocab,
                "history_length": train["h"],
                "embedding_dim": args.embedding_dim,
                "hidden_size": args.hidden_size,
                "model_type": "attention_lstm_skip",
                "epoch": epoch,
                "best_val_loss": best_val_loss,
            }, checkpoint_path)

    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu")["model_state_dict"])
    test_result = evaluate(model, test, args.batch_size, per_workload=True)

    print("\nPER-WORKLOAD HELD-OUT TEST RESULTS")
    print(f"{'Workload':<14} {'Samples':>9} {'LSTM Acc':>10}")
    for row in test_result["workloads"]:
        print(f"{row['workload']:<14} {row['samples']:>9,} {100*row['accuracy']:>9.2f}%")
    print(f"\nOVERALL LSTM: {test_result['accuracy']*100:.2f}% accuracy")
    print(f"LSTM misprediction rate: {100*(1-test_result['accuracy']):.2f}%")
    print(f"Best checkpoint: {checkpoint_path}")

    results_dir = ROOT / "results"
    results_dir.mkdir(exist_ok=True)
    result_path = results_dir / "lstm_skip_12workloads.json"
    with result_path.open("w") as f:
        json.dump({
            "description": "Offline direction-only test, chronological within-workload splits",
            "model": "PC embedding + attention-pooling LSTM + raw history skip + MLP head",
            "model_parameters": sum(p.numel() for p in model.parameters()),
            "history_length": train["h"],
            "seed": 42,
            "epochs": args.epochs,
            "best_validation_loss": best_val_loss,
            "test": test_result,
        }, f, indent=2)
    print(f"Results saved: {result_path}")


if __name__ == "__main__":
    main()
