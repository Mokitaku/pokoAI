"""
model.py - MiniGPT: Transformer 言語モデルのゼロ実装

アーキテクチャ概要:
  入力トークン
    └─ TokenEmbedding + PositionalEmbedding
         └─ TransformerBlock × n_layer
              ├─ LayerNorm
              ├─ MultiHeadSelfAttention (因果的マスク付き)
              ├─ LayerNorm
              └─ FeedForward (MLP)
         └─ LayerNorm
         └─ 線形層 → 語彙サイズのロジット
"""

import math
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 1. 自己注意機構 (Self-Attention Head)
# ============================================================
class Head(nn.Module):
    """
    単一の因果的自己注意ヘッド。

    Attention(Q, K, V) = softmax(Q @ K^T / sqrt(d_k)) @ V

    「因果的」= 未来のトークンを見ないよう上三角マスクを適用。
    """

    def __init__(self, head_size: int, n_embd: int, block_size: int, dropout: float):
        super().__init__()
        # Q, K, V の線形変換（バイアスなし）
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.key   = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        # 未来マスク: 下三角行列を buffer として登録（学習パラメータではない）
        self.register_buffer(
            "tril",
            torch.tril(torch.ones(block_size, block_size))
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape  # (バッチ, 系列長, 埋め込み次元)
        q = self.query(x)  # (B, T, head_size)
        k = self.key(x)    # (B, T, head_size)
        v = self.value(x)  # (B, T, head_size)

        # スケールドドット積アテンション
        scale = k.shape[-1] ** -0.5          # 1/sqrt(d_k) でスケール
        attn = q @ k.transpose(-2, -1) * scale  # (B, T, T)

        # 未来トークンをマスク（-inf → softmax 後に 0 になる）
        attn = attn.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        attn = F.softmax(attn, dim=-1)       # (B, T, T)
        attn = self.dropout(attn)

        return attn @ v                       # (B, T, head_size)


# ============================================================
# 2. マルチヘッド自己注意
# ============================================================
class MultiHeadAttention(nn.Module):
    """
    複数の Head を並列実行し、結果を結合。
    各ヘッドが異なる「注目パターン」を学習する。
    """

    def __init__(self, n_head: int, head_size: int, n_embd: int,
                 block_size: int, dropout: float):
        super().__init__()
        self.heads = nn.ModuleList([
            Head(head_size, n_embd, block_size, dropout)
            for _ in range(n_head)
        ])
        # ヘッド結合後の投影層
        self.proj    = nn.Linear(n_head * head_size, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 各ヘッドの出力を最後の次元で結合
        out = torch.cat([h(x) for h in self.heads], dim=-1)  # (B, T, n_embd)
        return self.dropout(self.proj(out))


# ============================================================
# 3. フィードフォワードネットワーク (FFN / MLP)
# ============================================================
class FeedForward(nn.Module):
    """
    トークンごとに独立した 2 層 MLP。
    中間次元は 4 × n_embd（GPT-2 と同じ比率）。
    """

    def __init__(self, n_embd: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),                        # ReLU より滑らかな活性化関数
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ============================================================
# 4. Transformer ブロック
# ============================================================
class TransformerBlock(nn.Module):
    """
    1 つの Transformer 層。

    構造（Pre-LayerNorm 形式）:
      x = x + Attention(LayerNorm(x))
      x = x + FFN(LayerNorm(x))
    """

    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float):
        super().__init__()
        head_size = n_embd // n_head
        self.attn = MultiHeadAttention(n_head, head_size, n_embd, block_size, dropout)
        self.ffn  = FeedForward(n_embd, dropout)
        self.ln1  = nn.LayerNorm(n_embd)
        self.ln2  = nn.LayerNorm(n_embd)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))  # 残差接続 + 注意
        x = x + self.ffn(self.ln2(x))   # 残差接続 + FFN
        return x


# ============================================================
# 5. MiniGPT 本体
# ============================================================
class MiniGPT(nn.Module):
    """
    GPT ライクな自己回帰言語モデル。

    forward() では CrossEntropy loss も返すので、
    学習ループがシンプルに書ける。
    """

    def __init__(self, vocab_size: int, config):
        super().__init__()
        self.config = config

        # トークン埋め込み + 位置埋め込み
        self.token_emb = nn.Embedding(vocab_size, config.n_embd)
        self.pos_emb   = nn.Embedding(config.block_size, config.n_embd)

        self.drop = nn.Dropout(config.dropout)

        # Transformer ブロックを n_layer 個積み重ねる
        self.blocks = nn.Sequential(*[
            TransformerBlock(config.n_embd, config.n_head,
                             config.block_size, config.dropout)
            for _ in range(config.n_layer)
        ])

        # 最終 LayerNorm → 語彙サイズへの線形変換
        self.ln_f  = nn.LayerNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, vocab_size, bias=False)

        # 重み共有: 埋め込み行列とlm_headを共有（GPT-2 でも採用）
        self.token_emb.weight = self.lm_head.weight

        # 重み初期化
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module):
        """GPT-2 スタイルの重み初期化"""
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor,
                targets: Optional[torch.Tensor] = None):
        """
        Args:
            idx     : (B, T) の整数トークン列
            targets : (B, T) の正解トークン列（学習時のみ渡す）

        Returns:
            logits : (B, T, vocab_size)
            loss   : CrossEntropy loss (targets がない場合は None)
        """
        B, T = idx.shape
        assert T <= self.config.block_size, \
            f"系列長 {T} が block_size {self.config.block_size} を超えています"

        device = idx.device
        tok = self.token_emb(idx)                              # (B, T, n_embd)
        pos = self.pos_emb(torch.arange(T, device=device))    # (T, n_embd)
        x = self.drop(tok + pos)                               # 位置情報を加算

        x = self.blocks(x)   # Transformer ブロックを通過
        x = self.ln_f(x)     # 最終 LayerNorm
        logits = self.lm_head(x)  # (B, T, vocab_size)

        loss = None
        if targets is not None:
            # CrossEntropy は (N, C) を期待するので reshape
            loss = F.cross_entropy(
                logits.view(B * T, -1),
                targets.view(B * T)
            )

        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int,
                 temperature: float = 1.0, top_k: Optional[int] = None) -> torch.Tensor:
        """
        自己回帰でトークンを生成。

        Args:
            idx            : (1, T) のプロンプトトークン列
            max_new_tokens : 生成するトークン数
            temperature    : 高いほどランダム（多様性↑、精度↓）
            top_k          : 上位 k 件のみからサンプリング（None = 全語彙）

        Returns:
            (1, T + max_new_tokens) のトークン列
        """
        for _ in range(max_new_tokens):
            # コンテキストを block_size に切り詰め
            idx_cond = idx[:, -self.config.block_size:]

            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature  # 最後のステップのロジット

            # Top-K フィルタリング
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")

            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)  # (1, 1)
            idx = torch.cat([idx, next_token], dim=1)             # 系列に追加

        return idx

    def num_parameters(self) -> int:
        """モデルの総パラメータ数を返す"""
        return sum(p.numel() for p in self.parameters())
