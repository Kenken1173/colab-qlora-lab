# QLoRA 仕組み解説ガイド（図解付き）

このガイドでは、[`notebooks/01_qlora_walkthrough.ipynb`](../notebooks/01_qlora_walkthrough.ipynb) を実行する前後で **「いま各セルで何が起きているのか」** を直感的に理解できるよう、**QLoRA（Quantized Low-Rank Adaptation）** の仕組みを図解・具体的なテンソル形状・メモリ内訳とともに解説します。

対象モデルはこのリポジトリで使用する **`Qwen/Qwen2.5-7B-Instruct`**（約 76.2 億パラメータ、`hidden_size=3584`、`intermediate_size=18944`、`28` 層）です。

---

図と数式は GitHub Mobile でも読めるように画像・通常の文字で表示しています。数式の `^(...)` は括弧内を指数、`[...]` は添字として表記しています。元の Mermaid・LaTeX と図の再生成手順は [図のソース](qlora_diagrams/README.md) にあります。

## 目次

1. [全体像：Full FT vs LoRA vs QLoRA](#1-全体像full-ft-vs-lora-vs-qlora)
2. [4bit 量子化：NF4・二重量子化・計算精度（Compute Dtype）](#2-4bit-量子化nf4二重量子化計算精度compute-dtype)
3. [LoRA（Low-Rank Adaptation）の仕組み](#3-loralow-rank-adaptationの仕組み)
4. [SFT のデータ整形・損失計算・省メモリ技術](#4-sft-のデータ整形損失計算省メモリ技術)
5. [学習後のアダプタ保存・再ロード・マージ](#5-学習後のアダプタ保存再ロードマージ)
6. [ノートブック対応表](#6-ノートブック対応表)

---

## 1. 全体像：Full FT vs LoRA vs QLoRA

LLM の学習で VRAM を消費する要素は、大きく分けて **4 つ** あります。

1. **モデル重み（Weights）**: パラメータ本体
2. **勾配（Gradients）**: 学習対象パラメータと同じサイズが必要
3. **オプティマイザ状態（Optimizer States）**: 標準の AdamW（FP32）では、学習対象パラメータの **2 倍（1次モーメント + 2次モーメント）**、さらに Mixed Precision 時の FP32 マスター重みを含めると **計 12 bytes/param** が必要
4. **活性化値（Activations）**: 順伝播の中間出力（バッチサイズとシーケンス長に比例）

![Full Fine-Tuning・LoRA・QLoRAのVRAM内訳](qlora_diagrams/memory-comparison.png)

### 7B モデル（Qwen2.5-7B-Instruct: 7.62B パラメータ）の VRAM 内訳比較

| 項目 | Full Fine-Tuning (BF16 + AdamW) | LoRA (BF16 + AdamW) | **QLoRA (NF4 + Paged AdamW 8bit)** |
|---|---:|---:|---:|
| 学習対象パラメータ数 | 7.62B (100%) | 約 4,037 万 (0.53%) | **約 4,037 万 (0.53%)** |
| ベースモデル重み | 約 15.2 GB | 約 15.2 GB | **約 5.5 GB**（※1） |
| 勾配（Gradients） | 約 15.2 GB | 約 0.16 GB | **約 0.16 GB** |
| オプティマイザ状態 + マスター重み | 約 91.4 GB（※2） | 約 0.48 GB | **約 0.08〜0.16 GB** |
| 活性化値・一時バッファ（Grad Ckpt ON） | 約 4〜10 GB | 約 3〜6 GB | **約 2〜5 GB** |
| **合計ピーク VRAM 目安** | **約 125 GB+** | **約 19〜22 GB** | **約 8〜11 GB** |
| Colab L4 (24GB) での実行 | 不可（OOM） | ギリギリ（長文で OOM 危険） | **余裕をもって動作** |
| Colab A100 (40GB) での実行 | 不可（OOM） | 動作 | **高速かつ余裕で動作** |

> - ※1: `7.62B × 0.5 byte ≒ 3.81 GB` に加え、量子化されない Embedding 層・`lm_head`・LayerNorm（約 1.1B パラメータ × 2 bytes ≒ 2.2 GB）と量子化メタデータを含むため、実測では **約 5.5〜6.5 GB** になります。
> - ※2: 標準の Mixed Precision AdamW は FP32 マスター重み (4B) + 1次モーメント (4B) + 2次モーメント (4B) = 12 bytes/param を保持します。

**ポイント**: Full FT では「オプティマイザ状態」が最大のボトルネックです。LoRA が「学習対象を 0.53% に絞ることで勾配とオプティマイザ状態を激減」させ、さらに QLoRA が「残った最大の塊であるベースモデル重み（15GB）を 4bit 化して約 5.5GB まで圧縮」します。

---

## 2. 4bit 量子化：NF4・二重量子化・計算精度（Compute Dtype）

QLoRA（Dettmers et al., 2023）は、単なる 4bit 量子化ではなく **3 つの工夫** を組み合わせることで、16bit 学習とほぼ同等の精度を維持しながらメモリを劇的に削っています。

### 2-1. なぜ 7B モデルの重みが約 15GB から約 5.5GB に減るのか？

1 パラメータあたりのビット数が **16 bit（2 bytes）→ 4 bit（0.5 byte）** の 1/4 になるためです。
ただし Transformer のうち、語彙の入出力を担う `embed_tokens` と `lm_head`、および正規化層（RMSNorm）は精度への影響が大きいため 16bit のまま残し、パラメータの大半を占める線形層（Attention / MLP の行列）を 4bit 化します。その結果、モデル全体の VRAM は約 1/3（約 5.5〜6.5 GB）に収まります。

### 2-2. NF4（NormalFloat4）と一様量子化（INT4）の違い

4 bit で表現できる値の種類は 2⁴ = 16 通りしかありません。この 16 個の目盛りをどう配置するかが精度を左右します。

- **一様量子化（INT4 など）**: 最小値〜最大値の間を **等間隔** に 16 分割します。しかし事前学習済み LLM の重みは **0 付近に密集した正規分布 𝒩(0, σ²)** に従うため、重みがほとんど存在しない端の領域に無駄な目盛りを使ってしまいます。
- **NF4（NormalFloat4）**: 標準正規分布 𝒩(0, 1) の **等確率分位点（Quantiles）** に 16 個の目盛りを配置します。0 付近の密集エリアを細かく刻み、外れ値付近を粗く刻むことで、**情報理論的に最適な 4bit 表現** になります（さらに `0.0` を厳密に表現できるよう調整されています）。

```text
一様量子化 (INT4):  |---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|   ← 等間隔（端が目盛り過剰）
重みの分布 N(0,1):          ▁▂▄▆██▆▄▂▁                                              ← 0付近に大半が集中
NF4 (NormalFloat4): |------|---|--|--|-|-|-|-|-|-|--|--|---|------|                 ← 0付近を高密度に配置
```

### 2-3. 二重量子化（Double Quantization: `bnb_4bit_use_double_quant=True`）

重みを 4bit に量子化する際、外れ値による精度劣化を防ぐために **64 パラメータごとの小さなブロック** に分け、ブロックごとに正規化用のスケール係数 c₁（FP32 = 32 bit）を保存します。

- ブロックサイズ 64 あたり 32 bit なので、メタデータだけで 32 / 64 = 0.5 bit/param のオーバーヘッドが発生します（7B で約 0.45 GB）。
- **二重量子化** では、この「スケール係数 c₁ 自体」をさらに 256 個ずつまとめて **8bit（FP8）に量子化** し、第 2 のスケール c₂（FP32）だけを残します。
- これによりメタデータのオーバーヘッドが 8/64 + 32/(64 × 256) ≈ 0.127 bit/param に減り、**パラメータあたり約 0.37 bit（7B で約 0.3〜0.4 GB）** を精度劣化ほぼゼロで追加節約できます。

![NF4と二重量子化の処理](qlora_diagrams/double-quantization.png)

### 2-4. 計算精度（`bnb_4bit_compute_dtype=torch.bfloat16`）とオンザフライ復元

4bit 整数同士では高精度な行列積や安定した勾配計算ができません。そこで QLoRA では **「保存データ型（Storage Dtype = NF4 4bit）」** と **「計算データ型（Compute Dtype = BF16）」** を明確に分離します。

![NF4重みの復元とBF16計算](qlora_diagrams/compute-dtype.png)

- L4 / A100 では `bfloat16` が使えるため、`float16` のようなアンダーフロー／オーバーフロー（NaN）を起こさずに高速計算できます。
- ベース重み W₀ 自体は **凍結（`requires_grad=False`）** されているため、W₀ の勾配やオプティマイザ状態は一切保持されず、逆伝播では入力側（および並列に接続された LoRA 層）へ勾配を流すためだけに使われます。

---

## 3. LoRA（Low-Rank Adaptation）の仕組み

### 3-1. 行列分解と初期化の仕組み

事前学習済みの線形層 W₀ ∈ ℝ^(dₒᵤₜ × dᵢₙ) に対して、LoRA は低ランク（r ≪ min(dᵢₙ, dₒᵤₜ)）の 2 つの小さな行列 A ∈ ℝ^(r × dᵢₙ) と B ∈ ℝ^(dₒᵤₜ × r) を並列に追加します。

> **h = W₀ x + ΔW x = W₀ x + (α/r) B A x**

`Qwen2.5-7B-Instruct` の Attention `q_proj` 層（dᵢₙ = 3584, dₒᵤₜ = 3584）に `r=16`, `lora_alpha=32` を適用した場合の具体的なテンソル形状は次の通りです。

![LoRAのベース重みと学習可能行列の経路](qlora_diagrams/lora-path.png)

- **なぜ `A` はランダム初期化で `B` はゼロ初期化なのか？**
  - 学習開始時点（Step 0）で B = 0 にすると、ΔW = B A = 0 となり、**学習開始直後のモデル出力が事前学習済みベースモデルと完全一致**します（ランダムノイズで初期挙動を壊さない）。
  - 一方、もし A と B の両方をゼロにしてしまうと、連鎖律により勾配が完全に 0 になってしまい学習が進みません（対称性の破れが起きない）。A をランダム（Kaiming Uniform）初期化しておくことで、1 ステップ目から B へ非ゼロの勾配が流れ、2 ステップ目以降は A と B の両方が滑らかに更新されます。

### 3-2. `Qwen2.5-7B-Instruct` での `target_modules` とパラメータ数

Transformer 1 層の中には、大きく **Attention ブロック** と **MLP（SwiGLU）ブロック** の線形層が存在します。

![Transformer層のAttentionとMLP](qlora_diagrams/transformer-layer.png)

本リポジトリの設定（`r=16`, Attention 4 層 + MLP 3 層 = 計 7 モジュール × 28 層）では、学習可能パラメータ数は次のように計算できます。

| モジュール | 形状 (dᵢₙ → dₒᵤₜ) | 1 層あたりの LoRA パラメータ数 (dᵢₙ + dₒᵤₜ) × 16 | 28 層合計 |
|---|---|---:|---:|
| `q_proj`, `o_proj` (各1) | `3584 -> 3584` | 114,688 × 2 = 229,376 | 6,422,528 |
| `k_proj`, `v_proj` (各1, GQA) | `3584 -> 512` | 65,536 × 2 = 131,072 | 3,670,016 |
| `gate_proj`, `up_proj`, `down_proj` (各1) | `3584 <-> 18944` | 360,448 × 3 = 1,081,344 | 30,277,632 |
| **合計** | — | **1,441,792** | **40,370,176（約 0.53%）** |

### 3-3. ハイパーパラメータの意味と実践チューニング指針

| パラメータ | 本ノートブックの値 | 意味 | 実践チューニングの目安 |
|---|---:|---|---|
| `r` | `16` | 低ランク行列の内部次元（表現容量） | 形式変換・スタイル調整なら `8〜16`。複雑なドメイン知識や多タスクなら `32〜64`。大きくしすぎると小データで過学習しやすい。 |
| `lora_alpha` | `32` | LoRA 出力への倍率（実効スケール = α / r） | 基本は `r` と同値（倍率 1.0）か `2 * r`（倍率 2.0）。`r` を変えるとき `alpha/r` を一定に保つと学習率の再調整が少なくて済む。 |
| `lora_dropout` | `0.05` | LoRA パスへのドロップアウト率 | データが少ない（〜数千件）場合は `0.05〜0.1` で過学習を抑制。大規模データ（数万件〜）なら `0.0` でも可。 |
| `target_modules` | Attention + MLP 全 7 層 | LoRA を挿入する線形層 | QLoRA 論文では Attention のみ（`q_proj`, `v_proj`）より **全線形層（Attention + MLP）** に入れる方がフル FT に近い性能を出せると報告されている。 |

---

## 4. SFT のデータ整形・損失計算・省メモリ技術

### 4-1. Chat Template によるデータ整形フロー

LLM は生の JSON を直接理解するのではなく、モデル固有の特殊トークンで区切られた **1 本のテキスト列** として処理します。`Qwen2.5-7B-Instruct` は ChatML 形式（`<|im_start|>` / `<|im_end|>`）を採用しています。

![Chat TemplateからLoss計算まで](qlora_diagrams/chat-template.png)

TRL の `SFTTrainer` は、データセットに `messages` 列があると内部で自動的に `apply_chat_template()` を適用します（そのため旧来の `dataset_text_field="text"` のような手動整形は不要です）。

### 4-2. SFT の損失計算（Full-sequence Loss vs Assistant-only Loss）

Causal LM の SFT では、ある位置 t までのトークン列から **次のトークン yₜ₊₁ を予測する交差エントロピー損失（Next-Token Prediction）** を最小化します。

> **ℒ = −(1 / |T|) Σ(t ∈ T) log P[θ](yₜ | y[<t])**

ここで「どの位置 t を損失計算の対象 T に含めるか」に 2 つの方式があります。

| 方式 | `labels` の扱い | 特徴 |
|---|---|---|
| **Full-sequence Loss**（TRL デフォルト） | `system` / `user` / `assistant` 全体のトークンで Loss を計算（パディングのみ `-100` で無視） | チャットテンプレートの特殊タグに依存せず、どのモデルでも確実に動作する。プロンプト長が短いタスク（本リポジトリの社内メモ変換など）では十分な精度が出る。 |
| **Assistant-only Loss**（Completion-only） | `system` / `user` 部分の `labels` を `-100` でマスクし、**`assistant` の応答部分のみ** で Loss を計算 | 長いシステムプロンプトや文書入力を含むタスクで、モデルが入力文の暗記に容量を使わず出力品質に集中できる。TRL の `assistant_only_loss=True` を使う場合は、`{% generation %}` タグ対応の学習用チャットテンプレートが必要。 |

### 4-3. 省メモリ学習の 2 本柱（Gradient Checkpointing & Paged AdamW 8bit）

4bit 化と LoRA だけでは、長文学習時の **活性化値（Activations）** や一瞬のメモリスパイクで OOM になることがあります。これを防ぐのが以下の 2 つです。

![Gradient CheckpointingとPaged AdamW](qlora_diagrams/memory-optimization.png)

- **`gradient_checkpointing=True` + `gradient_checkpointing_kwargs={"use_reentrant": False}`**:
  - PyTorch の新しい非再入（non-reentrant）モードを使うことで、PEFT / QLoRA との相性問題や警告を避けながら安全に勾配計算できます。
  - なお学習中は KV キャッシュと併用できないため `model.config.use_cache = False` とし、推論時に `True` へ戻します。
- **`optim="paged_adamw_8bit"`**:
  - `bitsandbytes` が提供する 8bit 量子化 AdamW に、NVIDIA Unified Memory を使った自動 CPU ページングを加えたものです。長めのバッチが来た瞬間だけ CPU メモリへ退避するため、24GB GPU でも安定して学習を完走できます。

---

## 5. 学習後のアダプタ保存・再ロード・マージ

学習が終わっても、ベースモデル本体（約 15GB）は一切変更されていません。保存が必要なのは **LoRA 行列 A, B の重みと設定ファイルのみ** です。

- `adapter_model.safetensors`: 約 80〜160 MB（学習可能パラメータ約 4,037 万個分。保存精度 BF16/FP16 で約 81 MB、FP32 で約 161 MB）
- `adapter_config.json`: `r`, `lora_alpha`, `target_modules`, ベースモデル名などのメタ情報

学習済みアダプタを本番や検証で使う方法には、大きく **2 パターン** があります。

![アダプタの動的ロードと重みマージ](qlora_diagrams/adapter-deployment.png)

### 動的ロード vs マージの使い分けと注意点

- **パターン A（動的ロード）**: ノートブックのセクション 8 で実践する方式です。VRAM が最小（約 5.5GB）で済み、1 つのベースモデルに複数タスク用の LoRA アダプタを差し替えて使うこともできます。わずかに LoRA 計算のオーバーヘッドが乗ります。
- **パターン B（`merge_and_unload()` でマージ）**: W[merged] = W₀ + (α/r) B A として 1 つの通常モデルに焼き込むため、**推論時の追加オーバーヘッドが完全にゼロ** になり、vLLM・SGLang・llama.cpp 等の高速推論エンジンへそのまま渡せます。
- **重要な注意点**: **4bit 量子化状態のまま `merge_and_unload()` を呼ぶのは非推奨** です（量子化・再量子化による誤差が蓄積するため）。マージする場合は、**必ず非量子化（BF16 / FP16）のベースモデル** を読み込んでからマージし、必要であればマージ後のモデルを AWQ / GPTQ / GGUF 等で改めて量子化してください。

---

## 6. ノートブック対応表

このガイドの各概念が [`notebooks/01_qlora_walkthrough.ipynb`](../notebooks/01_qlora_walkthrough.ipynb) のどこに実装されているかの対応表です。ノートブックを実行しながら見比べてみてください。

| 解説セクション（本ガイド） | ノートブックのセクション | セル ID | 対応する主要コード / 設定変数 |
|---|---|---|---|
| 1. 環境確認・`bfloat16` 判定 | **1. 環境確認 & パッケージ導入** | `sec1-check-gpu` | `USE_BF16`, `COMPUTE_DTYPE` |
| 2. 4bit 量子化（NF4 / Double Quant / Compute Dtype） | **2. 4bit 量子化モデルのロード** | `sec2-load-model` | `MODEL_ID`, `bnb_config = BitsAndBytesConfig(...)`, `AutoModelForCausalLM.from_pretrained(..., dtype=COMPUTE_DTYPE)` |
| 4-1. Chat Template・トークン長確認 | **3. データセット読み込み & トークナイズ確認** | `sec3-inspect-dataset` | `load_dataset`, `tokenizer.apply_chat_template(...)`, `MAX_LENGTH = 1024` |
| ベースライン確認（Step 0 相当の挙動） | **4. 学習前のベースライン推論** | `sec4-baseline-inference` | `generate_response(...)`, `evaluate_output(...)`, `baseline_outputs` |
| 3. LoRA 設定・`target_modules`・パラメータ数 | **5. LoRA 設定 & 学習可能パラメータ数の確認** | `sec5-setup-lora` | `model.config.use_cache = False`, `prepare_model_for_kbit_training(...)`, `lora_config = LoraConfig(...)`, `get_peft_model(...)`, `model.print_trainable_parameters()` |
| 4-2 / 4-3. SFT 学習・Grad Ckpt・Paged AdamW 8bit | **6. SFT 学習の実行 & Loss 可視化** | `sec6-train`, `sec6-plot-loss` | `sft_config = SFTConfig(optim="paged_adamw_8bit", gradient_checkpointing=True, ...)`, `SFTTrainer(..., processing_class=tokenizer)` |
| 学習効果の定性・定量比較 | **7. 学習前後の出力比較** | `sec7-compare-before-after` | `model.gradient_checkpointing_disable()`, `model.config.use_cache = True`, `after_outputs`, `summarize(...)` |
| 5. アダプタ保存・動的再ロード検証 | **8. LoRA アダプタの保存と再ロード確認** | `sec8-save-adapter`, `sec8-reload-and-verify` | `ADAPTER_DIR`, `trainer.save_model(...)`, `PeftModel.from_pretrained(reloaded_base, ...)` |

---

### 参考リンク
- QLoRA 原論文: Dettmers et al., *"QLoRA: Efficient Finetuning of Quantized LLMs"* (2023)
- LoRA 原論文: Hu et al., *"LoRA: Low-Rank Adaptation of Large Language Models"* (2021)
- Hugging Face ドキュメント: [PEFT](https://huggingface.co/docs/peft) / [TRL SFTTrainer](https://huggingface.co/docs/trl/sft_trainer) / [bitsandbytes](https://huggingface.co/docs/bitsandbytes)
