"""
train.py - MiniGPT 学習スクリプト

実行方法:
    python train.py

学習の流れ:
  1. コーパスを読み込み、文字トークナイザーで語彙構築
  2. データを train / val に分割
  3. MiniGPT を初期化
  4. AdamW オプティマイザで学習
  5. 定期的に train/val loss を表示
  6. 学習済み重みを保存
"""

import torch
import time
from pathlib import Path

from config import Config
from model import MiniGPT
from tokenizer import CharTokenizer


def load_data(path: str, tokenizer: CharTokenizer):
    """コーパスを読み込み、トークン ID の Tensor を返す"""
    text = Path(path).read_text(encoding="utf-8")
    print(f"[Data] コーパス長: {len(text):,} 文字")
    tokenizer.build(text)
    ids = tokenizer.encode(text)
    return torch.tensor(ids, dtype=torch.long)


def get_batch(data: torch.Tensor, config: Config, device: str):
    """
    ランダムにバッチを取得。

    x: 入力トークン列 (batch_size, block_size)
    y: 正解トークン列 (batch_size, block_size)  ← x を 1 つ右にシフト
    """
    n = len(data) - config.block_size
    ix = torch.randint(n, (config.batch_size,))
    x = torch.stack([data[i : i + config.block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + config.block_size + 1] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model: MiniGPT, train_data: torch.Tensor,
                  val_data: torch.Tensor, config: Config, device: str) -> dict:
    """train / val の平均 loss を計算（勾配なし）"""
    model.eval()
    out = {}
    for split, data in [("train", train_data), ("val", val_data)]:
        losses = []
        for _ in range(config.eval_iters):
            x, y = get_batch(data, config, device)
            _, loss = model(x, y)
            losses.append(loss.item())
        out[split] = sum(losses) / len(losses)
    model.train()
    return out


def train():
    cfg = Config()

    # デバイス設定（Mac の Metal GPU があれば使用）
    if torch.backends.mps.is_available():
        device = "mps"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"
    print(f"[Device] 使用デバイス: {device}")

    # ─── データ準備 ──────────────────────────────────────
    tokenizer = CharTokenizer()
    all_data = load_data(cfg.data_path, tokenizer)
    tokenizer.save(cfg.vocab_path)

    split = int(len(all_data) * 0.9)
    train_data = all_data[:split]
    val_data   = all_data[split:]
    print(f"[Data] 学習: {len(train_data):,} / 検証: {len(val_data):,} トークン")

    # ─── モデル初期化 ────────────────────────────────────
    model = MiniGPT(vocab_size=tokenizer.vocab_size, config=cfg).to(device)
    print(f"[Model] パラメータ数: {model.num_parameters():,}")

    # ─── オプティマイザ ──────────────────────────────────
    # AdamW: Adam + weight decay（過学習抑制）
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=0.01
    )

    # 学習率スケジューラ（コサインアニーリング）
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.max_iters
    )

    # ─── 学習ループ ──────────────────────────────────────
    print("\n[Train] 学習を開始します...\n")
    start = time.time()

    for step in range(1, cfg.max_iters + 1):
        # 定期的に loss を評価・表示
        if step % cfg.eval_interval == 0 or step == 1:
            losses = estimate_loss(model, train_data, val_data, cfg, device)
            elapsed = time.time() - start
            lr_now = scheduler.get_last_lr()[0] if step > 1 else cfg.learning_rate
            print(
                f"  step {step:5d}/{cfg.max_iters}"
                f"  train_loss: {losses['train']:.4f}"
                f"  val_loss: {losses['val']:.4f}"
                f"  lr: {lr_now:.2e}"
                f"  時間: {elapsed:.1f}s"
            )

        # フォワードパス + loss 計算
        x, y = get_batch(train_data, cfg, device)
        _, loss = model(x, y)

        # バックプロパゲーション
        optimizer.zero_grad()
        loss.backward()
        # 勾配クリッピング（学習安定化）
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

    # ─── モデル保存 ──────────────────────────────────────
    torch.save({
        "model_state": model.state_dict(),
        "vocab_size":  tokenizer.vocab_size,
        "config":      cfg,
    }, cfg.model_path)
    print(f"\n[Save] モデルを保存しました: {cfg.model_path}")
    print(f"[Done] 学習完了！  総時間: {time.time() - start:.1f}s")
    print("\n次のコマンドで対話を開始できます:\n  python chat.py")


if __name__ == "__main__":
    train()
