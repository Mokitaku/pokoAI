# ===================================================
# MiniGPT ハイパーパラメータ設定
# ===================================================
# CPU Mac で動かせるよう小さめの値にしています
# モデルが大きすぎると学習・推論に時間がかかります

class Config:
    # --- トークナイザー ---
    # 'char' : 文字単位（日本語も扱いやすい、語彙が小さい）
    # 'word' : 単語単位（英語向け）
    tokenizer_type: str = "char"

    # --- モデル構造 ---
    block_size: int = 128       # 一度に見るトークン数（コンテキスト長）
    n_embd: int = 128           # 埋め込み次元数
    n_head: int = 4             # マルチヘッドアテンションのヘッド数
    n_layer: int = 4            # Transformer ブロックの積み重ね数
    dropout: float = 0.1        # ドロップアウト率（過学習防止）

    # --- 学習 ---
    batch_size: int = 32        # バッチサイズ
    max_iters: int = 20000      # 学習ステップ数（約20分・pokoペルソナ特化）
    learning_rate: float = 3e-4 # 学習率
    eval_interval: int = 300    # 何ステップごとにlossを表示するか
    eval_iters: int = 50        # loss評価時の平均サンプル数

    # --- テキスト生成 ---
    max_new_tokens: int = 200   # 生成する最大トークン数
    temperature: float = 0.8    # 温度（高いほどランダム、低いほど確実）
    top_k: int = 40             # 上位k件のトークンから確率的にサンプリング

    # --- ファイルパス ---
    data_path: str = "data/corpus.txt"
    model_path: str = "model_weights.pth"
    vocab_path: str = "vocab.json"
