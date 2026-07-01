"""
chat.py - Q&A 対話インターフェース

実行方法:
    python chat.py

ユーザーの質問を「Q: ...\nA:」形式でモデルに渡し、
回答部分（次の「Q:」が来るまで）を抽出して表示します。
終了するには 'quit' または 'exit' を入力してください。

オプション（対話中に使えるコマンド）:
    /temp <値>   : 温度を変更（例: /temp 1.2）
    /topk <値>   : top-k を変更（例: /topk 20）
    /reset       : 設定をデフォルトに戻す
    /help        : コマンド一覧を表示
"""

import torch
import sys
from pathlib import Path

from config import Config
from model import MiniGPT
from tokenizer import CharTokenizer


def load_model(cfg: Config, device: str):
    """保存済みモデルと語彙を読み込む"""
    if not Path(cfg.model_path).exists():
        print(f"[Error] モデルファイルが見つかりません: {cfg.model_path}")
        print("  先に学習を実行してください: python train.py")
        sys.exit(1)

    if not Path(cfg.vocab_path).exists():
        print(f"[Error] 語彙ファイルが見つかりません: {cfg.vocab_path}")
        sys.exit(1)

    # 語彙の読み込み
    tokenizer = CharTokenizer()
    tokenizer.load(cfg.vocab_path)

    # モデルの読み込み
    checkpoint = torch.load(cfg.model_path, map_location=device, weights_only=False)
    model = MiniGPT(vocab_size=tokenizer.vocab_size, config=cfg).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    return model, tokenizer


def generate_answer(model: MiniGPT, tokenizer: CharTokenizer,
                    user_input: str, cfg: Config, device: str,
                    temperature: float, top_k: int) -> str:
    """
    ユーザー入力を Q&A 形式のプロンプトに変換して回答を生成。

    プロンプト形式:  "Q: {user_input}\nA:"
    生成テキストから次の "Q:" が出るまでを回答として抽出する。
    """
    prompt = f"Q: {user_input}\nA:"
    ids = tokenizer.encode(prompt)

    idx = torch.tensor([ids], dtype=torch.long, device=device)

    with torch.no_grad():
        out = model.generate(
            idx,
            max_new_tokens=150,
            temperature=temperature,
            top_k=top_k,
        )

    # プロンプト部分を除いた生成テキスト
    generated_ids = out[0][len(ids):].tolist()
    raw = tokenizer.decode(generated_ids)

    # 次の Q: / A: / 空行+Q: が出たら打ち切る（余分な出力を除去）
    for marker in ["\n\nQ:", "\nQ:", "\nA:"]:
        pos = raw.find(marker)
        if pos != -1:
            raw = raw[:pos]
            break

    # 行頭が「Q:」で始まる場合（改行なしで別質問を生成した場合）も除去
    lines = raw.split("\n")
    clean_lines = []
    for line in lines:
        if line.strip().startswith("Q:") or line.strip().startswith("A:"):
            break
        clean_lines.append(line)
    raw = "\n".join(clean_lines)

    return raw.strip()


def print_help():
    print("""
  使えるコマンド:
    /temp <値>   温度を変更  (デフォルト: 0.8, 範囲: 0.1 〜 2.0)
    /topk <値>   Top-K を変更 (デフォルト: 40, 範囲: 1 〜 200)
    /reset       すべての設定をデフォルトに戻す
    /help        このヘルプを表示
    quit / exit  終了
""")


def chat():
    cfg = Config()

    # デバイス設定
    if torch.backends.mps.is_available():
        device = "mps"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"

    print("=" * 55)
    print("  pokoAI - Q&A 対話AI")
    print("=" * 55)
    print(f"  デバイス  : {device}")

    model, tokenizer = load_model(cfg, device)
    print(f"  パラメータ: {model.num_parameters():,}")
    print(f"  語彙サイズ: {tokenizer.vocab_size}")
    print()
    print("  質問を入力してください。")
    print("  /help でコマンド一覧を表示。  quit で終了。")
    print("=" * 55)

    # 生成パラメータ（対話中に変更可能）
    temperature = cfg.temperature
    top_k       = cfg.top_k

    while True:
        try:
            user_input = input("\nあなた: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\n終了します。")
            break

        if not user_input:
            continue

        # 終了コマンド
        if user_input.lower() in ("quit", "exit", "q"):
            print("終了します。")
            break

        # スラッシュコマンド
        if user_input.startswith("/"):
            parts = user_input.split()
            cmd   = parts[0].lower()

            if cmd == "/help":
                print_help()

            elif cmd == "/temp" and len(parts) == 2:
                try:
                    temperature = float(parts[1])
                    print(f"  temperature = {temperature}")
                except ValueError:
                    print("  数値を指定してください。例: /temp 0.9")

            elif cmd == "/topk" and len(parts) == 2:
                try:
                    top_k = int(parts[1])
                    print(f"  top_k = {top_k}")
                except ValueError:
                    print("  整数を指定してください。例: /topk 50")

            elif cmd == "/reset":
                temperature = cfg.temperature
                top_k       = cfg.top_k
                print(f"  設定をリセットしました (temp={temperature}, top_k={top_k})")

            else:
                print(f"  不明なコマンド: {user_input}  (/help で一覧表示)")

            continue

        # Q&A 生成
        answer = generate_answer(
            model, tokenizer, user_input, cfg, device,
            temperature=temperature,
            top_k=top_k,
        )
        print(f"pokoAI: {answer}")


if __name__ == "__main__":
    chat()
