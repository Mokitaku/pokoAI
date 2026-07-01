"""
tokenizer.py - 文字単位トークナイザー

文字（1文字 = 1トークン）ベースの最もシンプルな実装。
- 日本語・英語・記号すべてそのまま扱える
- 語彙サイズ = コーパス中のユニーク文字数

使い方:
    tok = CharTokenizer()
    tok.build("こんにちは world")  # 語彙を構築
    ids = tok.encode("こんにちは")  # → [3, 5, 2, ...]
    text = tok.decode(ids)          # → "こんにちは"
    tok.save("vocab.json")          # 保存
    tok.load("vocab.json")          # 読み込み
"""

import json
from pathlib import Path


class CharTokenizer:
    """文字単位トークナイザー"""

    # 特殊トークン
    PAD_TOKEN = "<PAD>"   # パディング（未使用だが予約）
    UNK_TOKEN = "<UNK>"   # 未知文字

    def __init__(self):
        self.char2id: dict[str, int] = {}
        self.id2char: dict[int, str] = {}
        self.vocab_size: int = 0

    def build(self, text: str) -> None:
        """
        コーパステキストから語彙を構築する。

        Args:
            text: 学習用コーパス全体の文字列
        """
        # 特殊トークンを先に登録
        special = [self.PAD_TOKEN, self.UNK_TOKEN]
        chars = special + sorted(set(text))  # ユニーク文字をソートして追加

        self.char2id = {c: i for i, c in enumerate(chars)}
        self.id2char = {i: c for i, c in enumerate(chars)}
        self.vocab_size = len(chars)
        print(f"[Tokenizer] 語彙サイズ: {self.vocab_size} 文字")

    def encode(self, text: str) -> list[int]:
        """
        文字列 → トークン ID リスト

        未知文字は UNK_TOKEN の ID に変換。
        """
        unk_id = self.char2id[self.UNK_TOKEN]
        return [self.char2id.get(c, unk_id) for c in text]

    def decode(self, ids: list[int]) -> str:
        """
        トークン ID リスト → 文字列

        特殊トークン（PAD/UNK）は空文字として除外。
        """
        skip = {self.PAD_TOKEN, self.UNK_TOKEN}
        return "".join(
            self.id2char[i]
            for i in ids
            if i in self.id2char and self.id2char[i] not in skip
        )

    def save(self, path: str) -> None:
        """語彙を JSON ファイルに保存"""
        data = {
            "vocab_size": self.vocab_size,
            "char2id": self.char2id,
        }
        Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2),
                              encoding="utf-8")
        print(f"[Tokenizer] 語彙を保存: {path}")

    def load(self, path: str) -> None:
        """JSON ファイルから語彙を読み込む"""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        self.char2id = data["char2id"]
        self.id2char = {int(i): c for c, i in self.char2id.items()}
        self.vocab_size = data["vocab_size"]
        print(f"[Tokenizer] 語彙を読み込み: {path}  (語彙サイズ: {self.vocab_size})")
