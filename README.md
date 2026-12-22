# colab-qlora-lab

Google Colab（L4 / A100）上で **QLoRA（Quantized Low-Rank Adaptation）** による LLM ファインチューニングの一連のワークフローをハンズオンで学び、体験するための学習リポジトリです。

ベースモデルには **`Qwen/Qwen2.5-7B-Instruct`**、ライブラリには Hugging Face 標準スタック（`transformers` / `bitsandbytes` / `peft` / `trl` / `datasets` / `accelerate`）を使用しています。

> **まず読む：図解付き QLoRA 仕組み解説ガイド → [`docs/qlora_guide.md`](docs/qlora_guide.md)**
> Full FT / LoRA / QLoRA の VRAM 内訳比較、NF4・二重量子化・オンザフライ復元、LoRA 行列分解と `Qwen2.5-7B` の具体テンソル形状、SFT 損失・省メモリ技術、アダプタ再ロード／マージの違いを Mermaid 図解とノートブック対応表つきで解説しています。ノートブックを実行する前後でぜひ参照してください。

---

## 学習ゴール

メインのノートブック [`notebooks/01_qlora_walkthrough.ipynb`](notebooks/01_qlora_walkthrough.ipynb) を上から順に実行することで、以下を一通り理解・体験できます。

1. **4bit 量子化（NF4 + Double Quantization）** により 7B モデルを約 5〜6GB の VRAM に収める仕組み
2. **`messages` 形式の会話データセット** と `apply_chat_template` によるトークナイズ確認
3. **学習前のベースライン推論（Before）** の記録と定量評価
4. **`LoraConfig`** による低ランクアダプタの挿入と学習可能パラメータ数の確認
5. **`SFTConfig` + `SFTTrainer`** による省メモリ学習（`bf16` + `paged_adamw_8bit` + Gradient Checkpointing）と Loss 曲線の可視化
6. **学習前後の比較（Before vs. After）** で QLoRA の効果を視覚的・定量的に確認
7. **軽量 LoRA アダプタ（約 160MB）の保存と `PeftModel.from_pretrained` による再ロード検証**

---

## リポジトリ構成

```text
colab-qlora-lab/
├── docs/
│   └── qlora_guide.md               # 図解付き QLoRA 仕組み解説ガイド（まず読む）
├── notebooks/
│   └── 01_qlora_walkthrough.ipynb   # 日本語解説付き QLoRA 実践ウォークスルー
├── data/
│   ├── train.jsonl                  # 学習データ（100件 / messages 形式）
│   └── eval.jsonl                   # 評価データ（12件 / messages 形式）
├── scripts/
│   └── validate_dataset.py          # JSONL 形式・ロール・出力スキーマ検証スクリプト
├── .gitignore
└── README.md
```

---

## プライベートリポジトリを Google Colab で開く手順

このリポジトリは **Private リポジトリ** のため、Google Colab の GitHub 連携機能を使って開きます。

### Step 1: ノートブックを Colab で開く

1. [Google Colab](https://colab.research.google.com/) を開く
2. 上部メニューまたは起動画面で **「GitHub」** タブを選択
3. **「プライベート リポジトリを含める」** にチェックを入れ、GitHub の OAuth 認証を許可する
4. リポジトリ欄に `Kenken1173/colab-qlora-lab`（またはリポジトリ URL）を入力し、ブランチ `main` を選択
5. `notebooks/01_qlora_walkthrough.ipynb` をクリックして開く

### Step 2: GPU ランタイムを選択する

1. Colab 上部メニュー **「ランタイム」→「ランタイムのタイプを変更」** を開く
2. ハードウェア アクセラレータで **L4 GPU（推奨）** または **A100 GPU** を選択して保存

### Step 3: `data/` ファイルを Colab セッションへ取り込む

Colab で GitHub からノートブックを直接開くと、ノートブック単体のみがロードされ `data/train.jsonl` / `data/eval.jsonl` は自動配置されません。ノートブック内の **セクション 3** は以下のいずれかの方法で自動的にデータを取り込めます。

- **方法 A（おすすめ・Colab Secrets 利用）**
  1. GitHub で `Kenken1173/colab-qlora-lab` の読み取り権限（Fine-grained PAT の `Contents: Read-only` など）を持つ Personal Access Token を発行
  2. Colab 左サイドバーの **鍵アイコン（シークレット / Secrets）** を開き、名前 `GITHUB_TOKEN` でトークンを登録して「ノートブックからのアクセス」を ON にする
  3. セクション 3 のセルを実行すると、自動的にリポジトリを浅くクローン（`--depth 1`）して `data/` を読み込みます
- **方法 B（対話入力）**
  - Secrets 未設定のままセクション 3 を実行すると、`getpass` プロンプトで PAT 入力を求められます（画面やエラーログにトークンは出力されません）
- **方法 C（手動アップロード）**
  - Colab 左サイドバーのフォルダアイコンから `data` フォルダを作成し、`data/train.jsonl` と `data/eval.jsonl` を直接アップロードしてからセクション 3 を実行します

---

## 推奨ランタイム・VRAM / 所要時間の目安

| 項目 | L4 (24GB / Colab Pro) | A100 (40GB+ / Colab Pro+) |
|---|---|---|
| 4bit モデルロード後の VRAM | 約 5.5 〜 6.5 GB | 約 5.5 〜 6.5 GB |
| 学習時の Peak VRAM（`max_length=1024`, `batch_size=2`） | 約 8 〜 11 GB | 約 8 〜 11 GB |
| 学習所要時間（100件 × 4 epochs = 52 steps） | 約 2 〜 4 分 | 約 1 〜 2 分 |
| ノートブック全体（モデル DL 含む） | 約 8 〜 12 分 | 約 5 〜 8 分 |
| 演算精度 | `bfloat16` 対応 | `bfloat16` 対応 |

> **メモ**: T4（16GB）では `bfloat16` 非対応のため `float16` フォールバックとなり学習速度・安定性が落ちます。Colab Pro / Pro+ の **L4** または **A100** を推奨します。

---

## サンプルタスクとデータセット検証

### タスク概要：社内業務メモ → 標準タスク JSON (`task-v1`)

カジュアルな日本語の業務メモ（Slack メッセージ・会議メモなど）を、以下のような厳密な社内標準 JSON スキーマへ変換するタスクです（Markdown コードブロックなしの生 JSON 出力）。

```json
{
  "schema_version": "task-v1",
  "category": "BUG",
  "priority": "P0",
  "owner": "佐藤",
  "due": "2026-04-13",
  "summary": "本番決済画面のカード登録500エラー修正",
  "action_items": [
    "本番サーバーのエラーログを確認する",
    "原因を特定してホットフィックスを適用する"
  ],
  "needs_followup": false
}
```

システムプロンプトにはスキーマ詳細を意図的に含めていないため、学習前（Before）と学習後（After）の差が一目で分かります。

### ローカルでのデータセット検証

データセットを編集・追加した場合は、以下の検証スクリプトでフォーマットとスキーマを確認できます。

```bash
python3 scripts/validate_dataset.py
```

---

## 主要 QLoRA ハイパーパラメータ用語集

| 用語 / パラメータ | 概要・設定の目安 |
|---|---|
| `load_in_4bit` | ベースモデルの線形層重みを 4bit でメモリ保持する設定。7B モデルを約 15GB → 約 5.5GB まで圧縮。 |
| `nf4` (`bnb_4bit_quant_type`) | **NormalFloat4**。正規分布する事前学習済み重みに最適化した 4bit 量子化型。QLoRA の標準。 |
| `bnb_4bit_use_double_quant` | **二重量子化**。量子化スケール係数自体をさらに 8bit 量子化し、追加で VRAM を節約する手法。 |
| `bnb_4bit_compute_dtype` | 4bit で保持した重みを演算時に一時復元するデータ型。L4 / A100 では数値安定性の高い `torch.bfloat16` を使用。 |
| `r`（LoRA Rank） | 低ランク近似行列 $B A$ の内部次元。大きいほど表現力が増すがパラメータ数と過学習リスクも増える（定番は `8`〜`32`、本リポジトリは `16`）。 |
| `lora_alpha` | LoRA 出力のスケーリング係数（実効倍率 $= \text{lora\_alpha} / r$）。通常は `r` または `2 * r`（本リポジトリは `32`）。 |
| `lora_dropout` | LoRA パスへのドロップアウト率。小規模データセットの過学習抑制に有効（`0.05` 前後）。 |
| `target_modules` | LoRA を挿入する線形層。Attention（`q/k/v/o_proj`）に加え MLP（`gate/up/down_proj`）も対象にするとフル FT に近い性能が得られる。 |
| `paged_adamw_8bit` | 8bit 量子化オプティマイザ + GPU メモリ逼迫時の自動 CPU ページング機能。OOM スパイクを防ぐ。 |
| `gradient_checkpointing` | 順伝播の中間活性化値を保持せず逆伝播時に再計算することで VRAM 消費を大幅削減する手法（`use_reentrant=False` 推奨）。 |
| `max_length` (`SFTConfig`) | 学習時の最大トークン長（旧 `max_seq_length` の後継）。データセットの最大トークン長を上回る値を設定する。 |
| `processing_class` (`SFTTrainer`) | トークナイザー / プロセッサを渡す最新 TRL の引数（旧 `tokenizer` の後継）。 |
