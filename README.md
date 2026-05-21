# 模型 `opus-mt-small320d-opus100-joint32k-ft-money-coffee-ct2-int8` 完整训练手册

目标：把这个最终 20MB 部署模型**从零到量化**的每一步说清楚，包括：底模从哪来、文件什么含义、数据怎么来的、怎么增补修订、训练每个参数什么意思、最后怎么量化。
都统统讲清楚。

---

## 目录

1. [模型名拆解：每个字段是什么意思](#1-模型名拆解每个字段是什么意思)
2. [整体架构：知识蒸馏与训练流水线](#2-整体架构知识蒸馏与训练流水线)
3. [底模是什么、怎么获取、获取到哪些文件、文件什么含义](#3-底模是什么怎么获取获取到哪些文件文件什么含义)
4. [Marian 模型架构详解：参数量怎么算、怎么影响体积](#4-marian-模型架构详解参数量怎么算怎么影响体积)
5. [训练数据集：三层来源与内容](#5-训练数据集三层来源与内容)
6. [如何修订与增补数据集](#6-如何修订与增补数据集)
7. [词表裁剪：Joint 32k SentencePiece](#7-词表裁剪joint-32k-sentencepiece)
8. [学生模型配置：从 44M 到 20M](#8-学生模型配置从-44m-到-20m)
9. [蒸馏训练损失函数与关键原理](#9-蒸馏训练损失函数与关键原理)
10. [Pad Embedding 归零问题（CT2 对齐）](#10-pad-embedding-归零问题ct2-对齐)
11. [完整训练链路：逐阶段详解](#11-完整训练链路逐阶段详解)
12. [CTranslate2 int8 量化详解](#12-ctranslate2-int8-量化详解)
13. [参数速查表](#13-参数速查表)
14. [附录：名词速查](#14-附录名词速查)

---

## 1. 模型名拆解：每个字段是什么意思

```
opus-mt-small320d-opus100-joint32k-ft-money-coffee-ct2-int8
│        │         │          │       │     │       │    │
│        │         │          │       │     │       │    └─ int8 量化（每参数1字节，≈20MB）
│        │         │          │       │     │       └─ CTranslate2 推理引擎格式
│        │         │          │       │     └─ 微调混入数据：金额(money)+咖啡(coffee)增强集
│        │         │          │       └─ ft = fine-tune，在前序模型基础上做混合微调
│        │         │          └─ joint32k = 英中共用的 Joint SentencePiece 32k 词表
│        │         └─ opus100 = 主训练数据来自 OPUS-100(en-zh) 100万句对
│        └─ small320d = 学生模型：d_model=320，enc5/dec2，约20M参数
└─ opus-mt = Helsinki-NLP OPUS 项目的 MarianMT 架构（encoder-decoder Transformer）
```

**最终产物体积**：
- HF/Transformers 浮点（FP32）：约 76 MB（`model.safetensors`）
- CT2 int8 推理模型：约 **20 MB**（`model.bin`）

---

## 2. 整体架构：知识蒸馏与训练流水线

### 2.1 知识蒸馏（KD）是什么

**知识蒸馏（Knowledge Distillation, KD）** 让**小模型（学生）** 不只学人工标注的"标准答案"（hard labels），还学**大模型（教师）**的输出概率分布（soft labels）：

```
英文输入: "Hello world."
    ├─→ 教师 (opus-mt-en-zh, 52M) → 输出 logits（"你"0.7, "您"0.2, "嗯"0.1 …）
    └─→ 学生 (Tiny, ~20M)        → 学习模仿教师的分布（而不仅学"你好世界。"）
```

**蒸馏损失**：
```
loss = alpha_ce × CE(student, ground_truth) + (1 - alpha_ce) × KL(teacher_soft, student_soft) × T²
```

- **CE**：交叉熵，学生预测 vs 正确答案
- **KL**：KL 散度，学生预测 vs 教师软标签
- **T（温度）**：值越大，概率分布越平滑，学生越容易学到细微差别（通常用 T=2）
- **alpha_ce**：=0.5 时 CE 和 KL 各占一半；**=1.0 时退化为纯 CE，不做蒸馏**

> **本项目关键事实**：只有最早期 65k 词表阶段（`alpha_ce=0.5`）是真正的混合蒸馏。从 Joint32k 词表开始，teacher/student 词表不同，无法做 token-level KL，所有后续阶段均改为 `alpha_ce=1.0`（纯 CE 监督学习），但仍称为"蒸馏框架"训练。

### 2.2 训练/导出流水线概览（阶段 0-8）

```
阶段0  获取教师模型并导出 CT2
         │ → outputs/teacher-en-zh-hf / outputs/teacher-en-zh-ct2-int8-full
阶段1  生成 coffee/travel 增强数据 + 重训 Joint32k tokenizer
         │ → data/extra.* / tokenizers/opus100_joint32k
阶段2  512d 学生 × OPUS-100 1M（KD蒸馏, alpha_ce=0.5）
         │ → outputs/opus-mt-small512d-opus100 (eval_bleu≈14.37)
阶段3  在 512d 基础上混入 coffee 增强数据（alpha_ce=1.0，CE-only）
         │ → outputs/opus-mt-small512d-opus100-ft-mix-coffee (eval_bleu≈14.62)
阶段4  512d + Joint32k smoke（CE-only + teacher 初始化）
         │ → outputs/opus-mt-small512d-opus100-joint32k-smoke
阶段5  512d + Joint32k 全量训练（中间教师/对照模型）
         │ → outputs/opus-mt-small512d-opus100-joint32k (eval_bleu≈21.55)
阶段6  320d 从随机初始化全量训练（CE-only，OPUS-100 + coffee + travel）
         │ → outputs/opus-mt-small320d-opus100-joint32k (eval_bleu≈17.36, ~20MB)
阶段7  money + coffee 联合短训（修复金额小数 + 保住拿铁翻译）
         │ → outputs/opus-mt-small320d-opus100-joint32k-ft-money-coffee (eval_bleu≈16.34)
阶段8  CTranslate2 int8 量化
         └─→ outputs/opus-mt-small320d-opus100-joint32k-ft-money-coffee-ct2-int8 (~20MB)
```

---

## 3. 底模是什么、怎么获取、获取到哪些文件、文件什么含义

### 3.1 最原始底模：`Helsinki-NLP/opus-mt-en-zh`

**这是什么**：Hugging Face Hub 上的开源英→中翻译模型，由赫尔辛基大学 OPUS 项目团队训练，是本项目所有学生模型的最初教师。

**关键结构参数**：

| 参数 | 值 | 含义 |
|------|-----|------|
| `model_type` | `marian` | MarianMT 架构 |
| `d_model` | **512** | 隐藏层维度 |
| `encoder_layers` | **6** | 编码器层数 |
| `decoder_layers` | **6** | 解码器层数 |
| `attention_heads` | 8 | 多头注意力头数 |
| `encoder_ffn_dim` | 2048 | 前馈网络维度 |
| `vocab_size` | **65001** | 词表（65000 piece + 1个`<pad>`） |
| `pad_token_id` | 65000 | `<pad>` 的 id |
| `eos_token_id` | 0 | 句尾 `</s>` 的 id |
| `decoder_start_token_id` | 65000 | 解码器起始 token（Marian 用 `<pad>` 开头） |
| **总参数量** | **~52M** | 约5200万参数 |

**获取方式**：

保存到本地固定目录：

```bash
uv run - <<'PY'
from transformers import MarianMTModel, MarianTokenizer
name = "Helsinki-NLP/opus-mt-en-zh"
out_dir = "outputs/teacher-en-zh-hf"
MarianMTModel.from_pretrained(name).save_pretrained(out_dir)
MarianTokenizer.from_pretrained(name).save_pretrained(out_dir)
print("saved:", out_dir)
PY
```

### 3.2 下载后得到的文件及含义

保存到本地目录后，会得到如下文件：

| 文件 | 含义 | 用途 |
|------|------|------|
| `config.json` | MarianConfig 配置（d_model/layers/vocab_size/pad_token_id 等所有结构参数） | 模型结构定义，推理/训练必须 |
| `model.safetensors` | FP32 浮点权重（约 200MB） | 训练、继续微调的权重 |
| `source.spm` | 英文 SentencePiece 分词模型（vocab_size=65000） | 把英文文本切成 subword token |
| `target.spm` | 中文 SentencePiece 分词模型（vocab_size=65000） | 把中文 token 还原为文本 |
| `vocab.json` | token → id 的映射字典 | tokenizer 辅助文件 |
| `tokenizer_config.json` | tokenizer 配置（model_max_length 等） | tokenizer 加载需要 |
| `generation_config.json` | 生成参数（num_beams, max_length 等默认值） | 推理时的默认生成配置 |

**说明**：教师模型原始的 `source.spm` 和 `target.spm` 是两个**独立的** SentencePiece 模型（英文词表和中文词表分别训练），这和后面的 Joint32k（共享词表）不同。

### 3.3 本项目里"底模"的两种含义

| 含义 | 具体内容 | 用途 |
|------|----------|------|
| 最原始教师底模 | `Helsinki-NLP/opus-mt-en-zh` | KD 软标签来源、初始化权重来源、生成增强数据的翻译器 |
| 最终量化模型的直接底模 | `outputs/opus-mt-small320d-opus100-joint32k-ft-money-coffee` | 量化前的 HF 浮点模型 |

---

## 4. Marian 模型架构详解：参数量怎么算、怎么影响体积

### 4.1 模型结构示意

```
英文输入 "give me a cup of latte"
    │
    ▼ SentencePiece tokenize (source.spm)
["give", "▁me", "▁a", "▁cup", "▁of", "▁lat", "te", "</s>"]
    │
    ▼ Embedding lookup [vocab_size × d_model]
[32001 × 320 = 10.2M 参数]
    │
    ▼ Encoder（5 层 Self-Attention + FFN）
每层参数约 1.8M（d_model=320, ffn=1280）
    │
    ▼ Decoder（2 层 Self-Attention + Cross-Attention + FFN）
每层参数约 2.5M
    │
    ▼ LM Head（共享 Embedding 权重，tie_word_embeddings=true）
无额外参数
    │
    ▼ SentencePiece decode (target.spm)
"给我一杯拿铁"
```

### 4.2 参数量计算

**Embedding 层（最大头）**：
```
Embedding 参数 = vocab_size × d_model
教师：65001 × 512 ≈ 33.3M（Embedding 占总参数 64%）
最终：32001 × 320 ≈ 10.2M（Embedding 占总参数 51%）
```

**每个 Encoder 层（d_model=320, ffn=1280）**：
```
Self-Attention：4 × d_model × d_model = 4 × 320 × 320 ≈ 0.41M
FFN：2 × d_model × ffn_dim = 2 × 320 × 1280 ≈ 0.82M
LayerNorm 等：少量
每层约 1.25M × 5 层 ≈ 6.25M
```

**每个 Decoder 层（含 Cross-Attention，额外多一组 Q/K/V 矩阵）**：
```
每层约 1.7M × 2 层 ≈ 3.4M
```

**最终模型（d_model=320, enc=5, dec=2, vocab=32001）**：
```
Embedding:   32001 × 320 ≈ 10.2M
Encoder ×5:  约  6.25M
Decoder ×2:  约  3.4M
LM Head:     0（共享 Embedding）
总计:         约 20.02M 参数
```

### 4.3 体积决定因素

CT2 int8 量化后：**1 参数 ≈ 1 byte**（加少量 scale 开销），所以：
```
20.02M params → ~20MB model.bin
44.23M params → ~44MB model.bin（512d + Joint32k）
```

**要压体积，必须减参数。主要抓手**：

| 手段 | 效果 |
|------|------|
| vocab 从 65001 → 32001 | Embedding 从 33.3M → 10.2M，节省 23.1M 参数 |
| d_model 从 512 → 320 | 每层 Attention+FFN 参数缩减约 61% |
| encoder 从 6 → 5 层 | 节省约 1.25M 参数 |

---

## 5. 训练数据集：三层来源与内容

### 5.1 第一层：OPUS-100（主干，100万句对）

| 属性 | 值 |
|------|-----|
| 本地训练入口 | `my_local_opus100/` |
| 原始来源 | HF datasets `opus100` |
| 语言对 | `en-zh` |
| train split | **1,000,000 句对** |
| validation split | 2,000 句对 |
| 内容 | 新闻、维基、字幕、法律文档等多领域混合 |
| 格式 | `{"translation": {"en": "...", "zh": "..."}}` |

**当前仓库默认加载方式（推荐，本地离线）**：
```python
from datasets import load_from_disk
ds = load_from_disk("./my_local_opus100")
# ds["train"] → 1,000,000 条
>>> print(ds)
DatasetDict({
    test: Dataset({
        features: ['translation'],
        num_rows: 2000
    })
    train: Dataset({
        features: ['translation'],
        num_rows: 1000000
    })
    validation: Dataset({
        features: ['translation'],
        num_rows: 2000
    })
})
>>> print(ds['train'][0])
{'translation': {'en': 'Sixty-first session', 'zh': '第六十一届会议'}}
>>> print(ds['train'][1])
{'translation': {'en': 'I took some medicine for my mu for my mu my muscular for my muscular...', 'zh': '减轻酸... 酸痛的药 减轻酸痛的药'}}
```

如果本地目录还没准备好，再单独执行一次 `load_dataset("opus100", "en-zh").save_to_disk("./my_local_opus100")`；本 README 后续命令默认直接使用本地 `save_to_disk` 结果，不再重复联网拉取。

命令行参数（推荐）：`--dataset-disk-path my_local_opus100`

### 5.2 第二层：增强数据集（领域补强）

#### 5.2.1 Coffee 增强集（咖啡/拿铁场景）

**问题背景**：OPUS-100 中几乎没有 `latte`、`espresso`、`cappuccino` 等词，小模型对这些稀有词泛化极差（`give me a cup of latte` 可能翻成"来喝酒吧"）。

**生成方式**：用教师 CT2 模型翻译内置英文短句，再过采样（repeat）。

首先做 HF -> CT2 转换：

```bash
uv run -m ctranslate2.converters.transformers \
  --model outputs/teacher-en-zh-hf \
  --quantization int8 \
  --copy_files source.spm target.spm vocab.json tokenizer_config.json generation_config.json \
  --output_dir outputs/teacher-en-zh-ct2-int8-full
```

然后生成coffee训练数据：
```bash
uv run -s scripts/make_extra_coffee_data.py \
  --output-csv data/extra.coffee.r100.csv \
  --repeat 100 \
  --device cuda \
  --compute-type int8_float16
```

| 参数 | 值 | 含义 |
|------|-----|------|
| `--output-csv` | `data/extra.coffee.r100.csv` | 输出文件 |
| `--repeat` | 100 | 每条模板重复 100 次 |
| `--device` | `cuda` | 教师 CT2 跑在 GPU 上 |
| `--compute-type` | `int8_float16` | int8 权重 + fp16 计算 |

**产物**：`data/extra.coffee.r100.csv`（28 条模板 × 100 = **2800 行**）

典型内容：
```csv
source,target
give me a cup of latte,给我一杯拿铁
give me a cup of caffe,给我一杯咖啡
give a cup of coffe,给一杯咖啡
one cappuccino please,请给我一杯卡布奇诺
```

#### 5.2.2 Travel 增强集（数字/日期/人名/地名）

**问题背景**：提升模型对数字、日期格式、专有名词的翻译鲁棒性；同时这些词要在训练 Joint32k tokenizer 时出现在语料中，确保相关 subword 被收录。

```bash
uv run -s scripts/make_extra_travel_data.py \
  --output-csv data/extra.travel.r20.csv \
  --num-examples 2000 \
  --repeat 20 \
  --device cuda \
  --compute-type int8_float16
```

| 参数 | 值 | 含义 |
|------|-----|------|
| `--num-examples` | 2000 | 生成 2000 条不同模板 |
| `--repeat` | 20 | 每条重复 20 次 |

**产物**：`data/extra.travel.r20.csv`（2000 × 20 = **40000 行**）

典型内容（脚本随机拼模板，教师 CT2 生成目标）：
```csv
source,target
Tom is going to Beijing on 2026-04-20.,汤姆将于2026-04-20号去北京
My flight AA123 departs at 14:30 on Apr 20 2026.,我的AA123航班于2026年4月20日14:30起飞
The price is $89.99.,价格为89.99美元。
```

> **注意**：教师 CT2 生成的中文可能带一点格式不稳定（如日期间加空格），但这批数据的目的是"增强鲁棒性"，不是精修黄金集。

#### 5.2.3 Money 合成集（金额/小数数字保真）

**问题背景**：小模型会把 `19.99` 翻成 `1999`（小数点丢失）。如果用教师生成目标数据，教师也可能翻错，会把错误传给学生。

**解决方案**：用**纯规则模板合成**（不走教师），中文目标中金额字符串**直接保留原样**。

```bash
uv run -s scripts/make_extra_money_data.py \
  --output-csv data/extra.money.synth.r20.csv \
  --num-examples 2000 \
  --repeat 20 \
  --seed 42

# 另存一份 r50 版本供纯 money 短训实验
uv run -s scripts/make_extra_money_data.py \
  --output-csv data/extra.money.synth.r50.csv \
  --num-examples 2000 \
  --repeat 50 \
  --seed 42
```

**产物**：
- `data/extra.money.synth.r20.csv`（2000 × 20 = **40000 行**）
- `data/extra.money.synth.r50.csv`（2000 × 50 = **100000 行**）

典型内容（规则合成，金额原样保留）：
```csv
source,target
The total is 19.99 USD.,总额为19.99美元。
The total is $19.99.,总额为19.99美元。
Subtotal: $1,234.56. Tax: $1.60. Total: $19.99.,小计：1,234.56美元。税费：1.60美元。总计：19.99美元。
Your change is $0.99.,找零0.99美元。
```

> ⚠️ **Bash 陷阱**：`$19.99` 在双引号里会被当成 shell 变量展开（`$1` + `9.99`）。测试时必须用单引号：`--text 'The total is $19.99.'`

### 5.3 第三层：人工纠错（Manual Corrections）

**问题背景**：Tatoeba（早期实验用数据）中混有古文/粤语/错误翻译，例如 `This is a dog.` 被翻译为 `犬也。`（文言文）。

**纠错文件**：`data/manual_corrections.csv`（CSV 格式，`source,target` 两列）

当前内容示例：
```csv
source,target
This is a dog.,这是一条狗。
This is a cat.,这是一只猫。
It's not a cat. It's a dog.,它不是猫。它是一条狗。
```

**对 OPUS-100 训练路线的使用方式**：不能直接修改底层 `DatasetDict` 主数据，而是通过 `--extra-train-csv` + `--extra-train-repeat N` 把纠错样本混入训练：

```bash
--extra-train-csv data/manual_corrections.csv
--extra-train-repeat 200   # 高重复率强迫模型"记住"这些修正
```

### 5.4 训练集组合逻辑

`distill_en_zh.py` 的有效训练集 = 主数据 + extra：

```
有效训练集大小 = min(base_samples, max_train_samples) + Σ(extra_csv_rows × repeat)
```

最终短训（阶段7）的数据组成：
```
OPUS-100 取前 50,000 条（锚定，防止灾难性遗忘）
+ extra.coffee.r100.csv：2,800 行
+ extra.money.synth.r20.csv：40,000 行
= 总计约 92,800 行
```

---

## 6. 如何修订与增补数据集

### 6.1 当前仓库里的可审计文件

- `data/train.eng-zho.csv`：当前仓库中用于人工审计的**本地导出 CSV**，来自 `my_local_opus100["train"]` 的 **50,000 条子集**（加 1 行表头共 50001 行）
- `data/extra.coffee.r100.csv` / `data/extra.travel.r20.csv` / `data/extra.money.synth.r20.csv`：当前仓库中可直接审计的增强数据
- `my_local_opus100/`：真正训练时读取的主数据集，格式是 Hugging Face `datasets` 本地缓存，不是 CSV

如果 `data/train.eng-zho.csv` 不存在，可以从 `my_local_opus100` 导出一份审计副本：

```bash
uv run python - <<'PY'
from datasets import load_from_disk
import csv
from pathlib import Path

ds = load_from_disk("my_local_opus100")["train"].select(range(50000))
out = Path("data/train.eng-zho.csv")
out.parent.mkdir(parents=True, exist_ok=True)

with out.open("w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["source", "target"])
    w.writeheader()
    for ex in ds:
        tr = ex["translation"]
        w.writerow({"source": tr["en"], "target": tr["zh"]})

print(out)
PY
```

### 6.2 审计可疑样本

```bash
# 审计 OPUS-100 本地导出副本：找出中文译文过短（≤3字符）或无中文字符的可疑行
uv run -s scripts/audit_parallel_data.py \
  --input-csv data/train.eng-zho.csv \
  --output-csv data/review.train.short_len3.csv \
  --max-clean-len 3 \
  --flag-no-cjk

# 也可以直接审计 travel 增强集
uv run -s scripts/audit_parallel_data.py \
  --input-csv data/extra.travel.r20.csv \
  --output-csv data/review.travel.short_len3.csv \
  --max-clean-len 3 \
  --flag-no-cjk
```

产物 `data/review.train.short_len3.csv` 列出所有可疑行，人工检查后决定是否纠正。

### 6.3 写入纠错表

把确认需要修正的样本写进 `data/manual_corrections.csv`：

```csv
source,target
This is a dog.,这是一条狗。
This is a cat.,这是一只猫。
```

### 6.4 当前仓库中的纠错方式

当前仓库里有两种纠错方式：

#### 6.4.1 批量修补本地 CSV（审计/清洗用途, 无法混入模型训练）

```bash
uv run -s scripts/apply_corrections.py \
  --corrections-csv data/manual_corrections.csv \
  --in-place \
  --fail-if-missing \
  --input-csv data/train.eng-zho.csv
```

脚本行为：
- 支持多次传入 `--input-csv`
- 按 `source` 精确匹配并替换 `target`
- `--in-place` 会直接覆盖原文件；如果去掉它，则输出一个带 `.cleaned` 后缀的新文件
- `--fail-if-missing` 会在某条纠错 source 在输入 CSV 中找不到时直接报错，防止静默漏改

**重要**：这一步**只会修改你传入的本地 CSV 文件**，例如 `data/train.eng-zho.csv`。  
它**不会**反向修改 `my_local_opus100/`，也不会自动改变 `--dataset-disk-path my_local_opus100` 这条训练主链路实际读取的本地 DatasetDict。

因此，`apply_corrections.py` 的主要用途是：
- 修补本地导出的审计副本，便于人工复查
- 产出一份“清洗后的 CSV”做离线分析或后续手工处理
- 无法混入模型训练

#### 6.4.2 实际模型训练中的纠错路径

当前训练链路里，纠错样本仍然可以直接作为 extra data 使用：

```bash
--extra-train-csv data/manual_corrections.csv
--extra-train-repeat 200
```

也就是说：
- 如果只是想修补本地导出的审计 CSV，使用 `scripts/apply_corrections.py`
- 如果想让纠错**真正进入当前训练流程**，应把修正样本写入 `manual_corrections.csv`，并通过 `--extra-train-csv` + `--extra-train-repeat` 混入训练
- 如果只是想人工检查主数据，使用 `data/train.eng-zho.csv` 这类本地导出副本审计即可

### 6.5 增补数据的经验原则

| 场景 | 推荐方法 | 原因 |
|------|----------|------|
| coffee 领域短语 | 教师 CT2 生成 + repeat 过采样 | `latte`/`espresso` 等词在 OPUS-100 太稀疏，用教师生成目标更贴近原模型风格 |
| travel 场景（日期/时间/航班号/编号） | 规则模板直接生成中英对 | 教师 CT2 对日期格式不稳定，规则生成能保证 `2026年10月13日`、`AA123`、`19.99` 等字符保真 |
| 金额/小数/编号 | 纯规则合成，不走教师 | 教师也可能翻错数字，规则合成保证字符保真 |
| 固定短句纠错 | manual_corrections.csv + extra-train-repeat | 少量样本需高重复率才能让模型"记住" |

### 6.6 防止"灾难性遗忘"

任何针对性微调**必须**混入通用数据做锚定，否则模型会"忘记"通用翻译：

```bash
# ❌ 错误：只用 coffee 数据微调 → 模型把所有输入都往"咖啡"上靠
--extra-train-csv data/extra.coffee.r100.csv

# ✅ 正确：主数据（OPUS-100 子集）+ coffee 增强一起训
--max-train-samples 50000        # OPUS-100 取5万做锚定
--extra-train-csv data/extra.coffee.r100.csv
```

---

## 7. 词表裁剪：Joint 32k SentencePiece

### 7.1 为什么要压缩词表

| 词表 | Embedding 参数 | CT2 int8 体积 |
|------|---------------|---------------|
| 65001（原始教师词表） | 65001 × 512 ≈ 33.3M | ~44MB（512d 模型） |
| 32001（Joint32k） | 32001 × 320 ≈ 10.2M | ~20MB（320d 模型） |

词表从 65001 → 32001，Embedding 参数减少 **23.1M**。这是体积从 44MB 压到 20MB 的最大贡献。

### 7.2 什么是 Joint 词表

- **传统**：英文一个 `source.spm`，中文一个 `target.spm`，两个独立词表
- **Joint**：把英文和中文文本**混合**训练一个共用的 SentencePiece 模型，编码器和解码器共享同一词表

好处：编码器和解码器可以共享 embedding（`share_encoder_decoder_embeddings=true`），数字、标点等跨语种 subword 统一表示，词表更紧凑。

### 7.3 训练 Joint 32k Tokenizer

**前提**：先生成 coffee 和 travel 增强数据（这些数据会被加入 tokenizer 训练语料，确保 `latte`、日期格式等关键词被收录）。

本质上不是从原始 65001 词表里“删掉一半”，而是：
1. 取一批英中语料
2. 把英文和中文混在一起
3. 重新训练一个全新的 32000 大小的 SentencePiece 词表
4. 最后手工再加一个 `<pad>`，变成 32001

所以这里的“词表裁剪”，更准确地说是重训一个更小的 joint tokenizer，不是对教师原词表做 top-k 裁剪。
```bash
rm -rf tokenizers/opus100_joint32k

uv run -s scripts/build_joint_tokenizer.py \
  --dataset-disk-path my_local_opus100 \
  --output-dir tokenizers/opus100_joint32k \
  --max-samples 200000 \
  --extra-csv data/extra.coffee.r100.csv \
  --extra-csv data/extra.travel.r20.csv \
  --vocab-size 32000 \
  --model-type unigram
```

| 参数 | 值 | 含义 |
|------|-----|------|
| `--dataset-disk-path` | `my_local_opus100` | 从本地 `save_to_disk` 数据集读取训练语料 |
| `--max-samples` | 200000 | 从 OPUS-100 取 20 万句对用于训练 tokenizer |
| `--extra-csv` | 可多次传 | 额外语料（coffee+travel），确保这些词被收录 |
| `--vocab-size` | 32000 | SentencePiece 词表大小（不含 `<pad>`） |
| `--model-type` | `unigram` | SentencePiece 算法（unigram 对中文效果好，比 BPE 更紧凑） |

**脚本内部特殊 token 设计**：
```
eos_id = 0    （</s>，句尾标记）
unk_id = 1    （<unk>，未知词）
bos_id = -1   （不使用 bos）
pad_id = -1   （SentencePiece 不内置 pad，手工后加）
```

训练完后，脚本在 `vocab.json` 末尾额外追加 `<pad>` → id=32000，所以最终：
- `spm_vocab_size = 32000`
- `total_vocab_size = 32001`
- `pad_token_id = 32000`

### 7.4 产物目录（`tokenizers/opus100_joint32k/`）

| 文件 | 含义 |
|------|------|
| `spm.model` | SentencePiece 二进制模型（主体） |
| `spm.vocab` | SentencePiece 词表（调试用） |
| `source.spm` | 同 spm.model 的拷贝（MarianTokenizer 接口要求这个文件名） |
| `target.spm` | 同 spm.model 的拷贝（Joint 词表，两者一样） |
| `vocab.json` | token → id 映射（含手工追加的 `<pad>: 32000`） |
| `tokenizer_config.json` | `{"model_max_length": 512}` |
| `corpus.joint.txt` | 训练 tokenizer 时用的语料（英中混合文本） |

> **为什么 `source.spm` 和 `target.spm` 内容一样？**  
> 因为这是 Joint 词表，编码器和解码器共享同一套分词规则。MarianTokenizer 的接口仍要求两个文件名，所以做了两份拷贝。

---

## 8. 学生模型配置：从 44M 到 20M

### 8.1 配置生成脚本

`scripts/make_student_config.py` 以教师配置为基线，只修改结构参数：

```bash
# 第一代学生 512d 配置，建立通用翻译基础；这是项目里**唯一真正的混合蒸馏阶段**（`alpha_ce=0.5`）
uv run -s scripts/make_student_config.py \
    --teacher-model outputs/teacher-en-zh-hf \
    --output student_config_512d_dec2_joint32k.json \
    --d-model 512 \
    --encoder-layers 6 \
    --decoder-layers 2 \
    --attention-heads 8 \
    --ffn-dim 2048 \
    --vocab-size 32001
```

```bash
# 最终 320d 配置（用于最终 20MB 模型）
uv run -s scripts/make_student_config.py \
  --teacher-model outputs/opus-mt-small512d-opus100-joint32k \
  --output student_config_320d_enc5_dec2_joint32k.json \
  --d-model 320 \
  --encoder-layers 5 \
  --decoder-layers 2 \
  --attention-heads 8 \
  --ffn-dim 1280 \
  --vocab-size 32001
```

### 8.2 各代学生配置对比

| 配置项            | 教师  | 512d v1（65k词表） | 512d+Joint32k | 320d+Joint32k（最终） |
|-------------------|-------|--------------------|---------------|-----------------------|
| `d_model`         | 512   | 512                | 512           | **320**               |
| `encoder_layers`  | 6     | 6                  | 6             | **5**                 |
| `decoder_layers`  | 6     | **2**              | 2             | 2                     |
| `encoder_ffn_dim` | 2048  | 2048               | 2048          | **1280**              |
| `vocab_size`      | 65001 | 65001              | **32001**     | 32001                 |
| `pad_token_id`    | 65000 | 65000              | **32000**     | 32000                 |
| 参数量 | ~52M     | ~44M  | ~44M               | **~20M**      |                       |
| CT2 int8 体积     | —     | ~60MB              | ~44MB         | **~20MB**             |

### 8.3 最终配置文件（`student_config_320d_enc5_dec2_joint32k.json`）

关键字段及含义：

```json
{
  "model_type": "marian",           // MarianMT 架构类型
  "d_model": 320,                   // 隐藏层维度（最影响体积）
  "encoder_layers": 5,              // 编码器层数
  "decoder_layers": 2,              // 解码器层数（保持2层压缩）
  "encoder_attention_heads": 8,     // 编码器多头注意力头数（需整除 d_model）
  "decoder_attention_heads": 8,
  "encoder_ffn_dim": 1280,          // 前馈网络中间维度（≈ 4×d_model）
  "decoder_ffn_dim": 1280,
  "vocab_size": 32001,              // 词表总大小（32000 spm + 1 pad）
  "decoder_vocab_size": 32001,
  "pad_token_id": 32000,            // <pad> 的 id
  "decoder_start_token_id": 32000,  // 解码器起始 token（Marian 用 <pad> 开始）
  "eos_token_id": 0,                // 句尾 token id
  "activation_function": "swish",   // 激活函数
  "dropout": 0.1,
  "tie_word_embeddings": true,      // 输入 embedding 与输出 LM head 共享权重（省参数）
  "share_encoder_decoder_embeddings": true,  // 编码器/解码器共享 embedding（省参数）
  "scale_embedding": true,          // embedding 乘以 sqrt(d_model) 缩放
  "max_position_embeddings": 512    // 最大序列长度
}
```

---

## 9. 蒸馏训练损失函数与关键原理

### 9.1 损失函数

`distill_en_zh.py` 中的 `DistillSeq2SeqTrainer.compute_loss` 逻辑：

```python
if alpha_ce >= 1.0:
    # 纯 CE，不做 KD
    loss = CrossEntropy(student_logits, labels)
else:
    # CE + KL 蒸馏
    ce_loss = CrossEntropy(student_logits, labels)
    kl_loss = KLDivergence(
        softmax(teacher_logits / T),
        softmax(student_logits / T)
    ) * T ** 2
    loss = alpha_ce * ce_loss + (1 - alpha_ce) * kl_loss
```

**温度 T 的效果（举例，logits=[10,2,-1,-3]）**：

| T | softmax 结果 | 说明 |
|---|-------------|------|
| 1 | [0.997, 0.003, 0.000, 0.000] | 分布极尖，接近 hard label |
| 2 | [0.916, 0.075, 0.009, 0.001] | 更平滑，学生能看到第2/3选项的信息 |
| 4 | [0.803, 0.150, 0.037, 0.011] | 更平滑，信息更丰富但主峰变弱 |

T=2 是经验甜点，既保留主要信息又提供足够的软标签细节。

### 9.2 教师模型固定策略

```python
teacher.eval()                 # 关 dropout/BatchNorm
teacher.requires_grad_(False)  # 不更新梯度
teacher.half()                 # fp16 省显存

with torch.no_grad():          # 推理时不存梯度
    teacher_out = teacher(...)
```

教师从不更新参数，只做前向推理生成软标签。

### 9.3 什么时候 teacher 真正参与训练

| 场景 | 条件 | teacher 参与程度 |
|------|------|-----------------|
| 真正蒸馏 | `alpha_ce < 1.0` 且词表相同 | 参与 KL Loss 计算 |
| 权重初始化 | `--init-from-teacher` 且形状匹配 | 参与初始化（一次性） |
| 仅加载但不用 | `alpha_ce=1.0` 且无 `--init-from-teacher` | 完全不参与（即使传了 `--teacher-model`） |

> **重要**：后半段大量命令（Joint32k 阶段之后）虽然传了 `--teacher-model`，但 `alpha_ce=1.0`，teacher 实际上对 loss 没有贡献。

### 9.4 Tokenizer 与数据处理

```
英文: "give me a cup of latte"
    │
    ▼ SentencePiece encode (source.spm)
tokens: ["▁give", "▁me", "▁a", "▁cup", "▁of", "▁lat", "te"]
    │
    ▼ + </s> (eos) + padding
input_ids: [xxx, xxx, ..., 0, 32000, 32000, ...]
    │
    ▼ 中文标签同样 tokenize 后，padding 位置 labels=-100（忽略 CE 计算）
labels: [xxx, ..., 0, -100, -100, ...]
    │
    ▼ 送入 student 计算 CE，送入 teacher 计算 KL
```

---

## 10. Pad Embedding 归零问题（CT2 对齐）

### 10.1 问题

同一个 student 模型，HF `generate(beam=4)` 输出还行，但导出 CT2 后质量明显变差。

### 10.2 根因

- Marian 没有 `<bos>` token，解码器起始 token 是 `<pad>`（id=65000 或 32000）
- **HF 推理**：解码从 `<pad>` 的 embedding 向量开始
- **CT2 优化**：转换器检测到词表末尾是 `<pad>` 后，会启用 `start_from_zero_embedding` 策略，解码从全零向量开始
- **教师模型**的 `<pad>` embedding 本身就是零（满足 CT2 假设）
- **学生模型**从随机初始化训练，`<pad>` embedding 被训练成非零 → HF 和 CT2 行为不一致

### 10.3 解决方案：ZeroPadEmbeddingCallback

`distill_en_zh.py` 中实现了回调，训练开始前和每个 step 结束后强制把 `<pad>` 对应的 embedding 行置零：

```python
class ZeroPadEmbeddingCallback(TrainerCallback):
    def __init__(self, pad_token_id):
        self.pad_token_id = pad_token_id

    def _zero_pad(self, model):
        with torch.no_grad():
            model.get_input_embeddings().weight[self.pad_token_id].zero_()

    def on_train_begin(self, args, state, control, **kwargs):
        self._zero_pad(kwargs["model"])

    def on_step_end(self, args, state, control, **kwargs):
        self._zero_pad(kwargs["model"])
```

### 10.4 验证

训练完成后检查 `<pad>` embedding 是否为零：

```bash
uv run - <<'PY'
from transformers import MarianMTModel
m = MarianMTModel.from_pretrained("outputs/opus-mt-small320d-opus100-joint32k-ft-money-coffee")
pad = m.config.pad_token_id
norm = m.model.shared.weight[pad].norm().item()
print(f"Pad embedding norm: {norm}")  # 应输出 0.0
PY
```

---

## 11. 完整训练链路：逐阶段详解

### 阶段 0：获取教师模型并导出为 CT2

**目的**：把 HF 教师模型导出为 CT2 格式，供 `make_extra_coffee_data.py` / `make_extra_travel_data.py` 生成增强语料时使用。

```bash
# 0.1 下载保存教师 HF 模型（可选，代理环境下用）
export HTTP_PROXY=http://10.8.2.26:10808
export HTTPS_PROXY=http://10.8.2.26:10808

uv run - <<'PY'
from transformers import MarianMTModel, MarianTokenizer
name = "Helsinki-NLP/opus-mt-en-zh"
out_dir = "outputs/teacher-en-zh-hf"
MarianMTModel.from_pretrained(name).save_pretrained(out_dir)
MarianTokenizer.from_pretrained(name).save_pretrained(out_dir)
print("saved:", out_dir)
PY

# 0.2 导出教师 CT2 int8（供生成增强数据）
rm -rf outputs/teacher-en-zh-ct2-int8-full

uv run -m ctranslate2.converters.transformers \
  --model outputs/teacher-en-zh-hf \
  --quantization int8 \
  --copy_files source.spm target.spm vocab.json tokenizer_config.json generation_config.json \
  --output_dir outputs/teacher-en-zh-ct2-int8-full
```

**产物**：`outputs/teacher-en-zh-ct2-int8-full/`（含 `model.bin` ~76MB、`source.spm`、`target.spm` 等）

---

### 阶段 1：生成增强数据 + 训练 Joint32k Tokenizer

#### 1.1 生成 coffee 增强数据

```bash
uv run -s scripts/make_extra_coffee_data.py \
  --output-csv data/extra.coffee.r100.csv \
  --repeat 100 \
  --device cuda \
  --compute-type int8_float16
```

产物：`data/extra.coffee.r100.csv`（**2800 行**）

#### 1.2 生成 travel 增强数据

```bash
uv run -s scripts/make_extra_travel_data.py \
  --output-csv data/extra.travel.r20.csv \
  --num-examples 2000 \
  --repeat 20 \
  --device cuda \
  --compute-type int8_float16
```

产物：`data/extra.travel.r20.csv`（**40000 行**）

#### 1.3 训练 Joint 32k Tokenizer

```bash
rm -rf tokenizers/opus100_joint32k

uv run -s scripts/build_joint_tokenizer.py \
  --dataset-disk-path my_local_opus100 \
  --output-dir tokenizers/opus100_joint32k \
  --max-samples 200000 \
  --extra-csv data/extra.coffee.r100.csv \
  --extra-csv data/extra.travel.r20.csv \
  --vocab-size 32000 \
  --model-type unigram
```

产物：`tokenizers/opus100_joint32k/`，词表 32001（32000 spm + `<pad>`=32000）

---

### 阶段 2：512d 学生在 OPUS-100 上的 KD 蒸馏（65k 词表）

**目的**：用 OPUS-100 100 万句对训练第一代 512d 学生，建立通用翻译基础；这是项目里**唯一真正的混合蒸馏阶段**（`alpha_ce=0.5`）。

#### 2.1 生成学生配置

```bash
uv run -s scripts/make_student_config.py \
  --teacher-model outputs/teacher-en-zh-hf \
  --output student_config_512d_dec2.json \
  --d-model 512 \
  --encoder-layers 6 \
  --decoder-layers 2 \
  --attention-heads 8 \
  --ffn-dim 2048
```

`vocab_size` 会自动从教师配置继承（65001）。

#### 2.2 OPUS-100 全量蒸馏训练（1 epoch）

```bash
rm -rf outputs/opus-mt-small512d-opus100

uv run -s distill_en_zh.py \
  --teacher-model outputs/teacher-en-zh-hf \
  --student-config student_config_512d_dec2.json \
  --init-from-teacher \
  --dataset-disk-path my_local_opus100 \
  --output-dir outputs/opus-mt-small512d-opus100 \
  --max-eval-samples 2000 \
  --preprocess-num-proc 8 \
  --num-train-epochs 1 \
  --learning-rate 3e-5 \
  --warmup-steps 2000 \
  --per-device-train-batch-size 4 \
  --gradient-accumulation-steps 8 \
  --per-device-eval-batch-size 4 \
  --eval-steps 5000 \
  --save-steps 5000 \
  --logging-steps 50 \
  --fp16 \
  --teacher-dtype fp16 \
  --temperature 2 \
  --alpha-ce 0.5 \
  --num-beams 1
```

**参数详解**：

| 参数 | 值 | 含义 |
|------|-----|------|
| `--student-config` | `student_config_512d_dec2.json` | 从随机初始化创建学生（但会被 `--init-from-teacher` 覆盖） |
| `--init-from-teacher` | — | 把教师（同维度）权重拷贝到学生做 warm start |
| `--dataset-disk-path` | `my_local_opus100` | 主训练数据来自本地 `save_to_disk` 的 OPUS-100 |
| `--max-eval-samples` | 2000 | 评估时只取 2000 条验证集（省时） |
| `--preprocess-num-proc` | 8 | tokenize 时用 8 个 CPU 并行 |
| `--num-train-epochs` | 1 | 跑 1 个完整 epoch（100 万条） |
| `--learning-rate` | 3e-5 | 较小学习率（teacher 初始化后不需要大学习率） |
| `--warmup-steps` | 2000 | 前 2000 步线性预热，防止初期梯度爆炸 |
| `--per-device-train-batch-size` | 4 | 单 GPU 每步 batch=4 |
| `--gradient-accumulation-steps` | 8 | 累积 8 步 = 有效 batch = 4×8=**32** |
| `--fp16` | — | 混合精度训练（省显存，速度更快） |
| `--teacher-dtype` | fp16 | 教师推理用 fp16（省显存） |
| `--temperature` | 2 | KD 蒸馏温度（softmax 平滑度） |
| `--alpha-ce` | 0.5 | CE 和 KL 各占 50%，**真蒸馏** |
| `--num-beams` | 1 | 训练期评估用 greedy（省时，质量评估不精但够用） |

**有效训练步数**：1,000,000 / 32 = **31,250 steps**

**结果**：`eval_bleu ≈ 14.37`，`eval_loss ≈ 3.59`

---

### 阶段 3：512d + Coffee 混合微调（65k 词表）

**目的**：修复 `latte/caffe/coffe` 等咖啡短语的翻译；这里已退化为纯 CE（`alpha_ce=1.0`）。

```bash
rm -rf outputs/opus-mt-small512d-opus100-ft-mix-coffee

uv run -s distill_en_zh.py \
  --teacher-model outputs/teacher-en-zh-hf \
  --student-model outputs/opus-mt-small512d-opus100 \
  --dataset-disk-path my_local_opus100 \
  --extra-train-csv data/extra.coffee.r100.csv \
  --output-dir outputs/opus-mt-small512d-opus100-ft-mix-coffee \
  --max-train-samples 100000 \
  --max-eval-samples 2000 \
  --preprocess-num-proc 8 \
  --num-train-epochs 1 \
  --learning-rate 1e-5 \
  --warmup-steps 0 \
  --per-device-train-batch-size 4 \
  --gradient-accumulation-steps 8 \
  --per-device-eval-batch-size 4 \
  --eval-steps 1000 \
  --save-steps 2000 \
  --logging-steps 50 \
  --fp16 \
  --alpha-ce 1.0 \
  --num-beams 1
```

| 参数 | 值 | 含义 |
|------|-----|------|
| `--student-model` | 阶段2产出 | 从已有权重继续训练（而非随机初始化） |
| `--max-train-samples` | 100000 | OPUS-100 取10万做通用锚定（防灾难性遗忘） |
| `--extra-train-csv` | coffee | 2800 行咖啡增强混入 |
| `--learning-rate` | 1e-5 | 微调用更小学习率 |
| `--warmup-steps` | 0 | 微调不需要预热 |
| `--alpha-ce` | 1.0 | 纯 CE，不做 KD |

有效训练集：100,000 + 2,800 = **102,800**，步数 = 102,800/32 ≈ 3213

**结果**：`eval_bleu ≈ 14.62`，关键短语恢复正常

---

### 阶段 4：512d Joint32k Smoke 训练（验证新词表流程）

**目的**：验证 Joint32k tokenizer + teacher 初始化可以正常工作；只用5万样本快速跑通。

```bash
# 先生成 joint32k 的 512d 学生配置
uv run -s scripts/make_student_config.py \
  --teacher-model outputs/opus-mt-small512d-opus100 \
  --output student_config_512d_dec2_joint32k.json \
  --d-model 512 \
  --encoder-layers 6 \
  --decoder-layers 2 \
  --attention-heads 8 \
  --ffn-dim 2048 \
  --vocab-size 32001

rm -rf outputs/opus-mt-small512d-opus100-joint32k-smoke

uv run -s distill_en_zh.py \
  --teacher-model outputs/teacher-en-zh-hf \
  --student-config student_config_512d_dec2_joint32k.json \
  --tokenizer-dir tokenizers/opus100_joint32k \
  --init-from-teacher \
  --init-from-teacher-decoder-layer-map 0,5 \
  --dataset-disk-path my_local_opus100 \
  --extra-train-csv data/extra.coffee.r100.csv \
  --extra-train-csv data/extra.travel.r20.csv \
  --output-dir outputs/opus-mt-small512d-opus100-joint32k-smoke \
  --max-train-samples 50000 \
  --max-eval-samples 2000 \
  --preprocess-num-proc 8 \
  --num-train-epochs 1 \
  --learning-rate 3e-4 \
  --warmup-steps 200 \
  --per-device-train-batch-size 4 \
  --gradient-accumulation-steps 8 \
  --per-device-eval-batch-size 4 \
  --eval-steps 1000 \
  --save-steps 1000 \
  --logging-steps 50 \
  --fp16 \
  --alpha-ce 1.0 \
  --num-beams 1
```

**新增参数**：

| 参数 | 值 | 含义 |
|------|-----|------|
| `--tokenizer-dir` | `tokenizers/opus100_joint32k` | 使用自定义 joint 32k tokenizer |
| `--init-from-teacher` | — | 仍然用 teacher 权重初始化（主维度 512 一致） |
| `--init-from-teacher-decoder-layer-map` | `0,5` | 学生 decoder 2层从 teacher 6层里"跳层抽取"：学生第0层←teacher第0层（首层），学生第1层←teacher第5层（末层） |
| `--learning-rate` | 3e-4 | 词表变了，需要更大学习率让 embedding 适应新词表 |
| `--alpha-ce` | 1.0 | 词表不同，无法做 token-level KD，纯 CE |

**为什么同时有 `--init-from-teacher` 和 `--alpha-ce=1.0`？**  
- `--init-from-teacher`：复制 teacher 的 encoder/attention 权重做初始化（一次性操作）
- `--alpha-ce=1.0`：loss 函数不调用 teacher，因为词表已经变了
- 也就是说：teacher 参与**初始化**，但不参与 **loss**

初始化控制台输出：
```
Initialized student from teacher weights: copied_exact=150, copied_mapped=52, skipped_shape_mismatch=5
```

有效训练集：50,000 + 2,800 + 40,000 = **92,800**，步数 ≈ 2,900

**结果**：`eval_bleu ≈ 2.79`（smoke 质量低正常，重点是验证流程可跑通）

---

### 阶段 5：512d Joint32k 全量训练（中间教师/对照模型）

**目的**：在 smoke 基础上继续全量训练，得到一个 `d_model=512 + Joint32k` 的强模型；后续作为 320d 小模型的"对照教师"。

```bash
rm -rf outputs/opus-mt-small512d-opus100-joint32k

uv run -s distill_en_zh.py \
  --teacher-model outputs/teacher-en-zh-hf \
  --student-model outputs/opus-mt-small512d-opus100-joint32k-smoke \
  --tokenizer-dir tokenizers/opus100_joint32k \
  --dataset-disk-path my_local_opus100 \
  --extra-train-csv data/extra.coffee.r100.csv \
  --extra-train-csv data/extra.travel.r20.csv \
  --output-dir outputs/opus-mt-small512d-opus100-joint32k \
  --max-eval-samples 2000 \
  --preprocess-num-proc 8 \
  --num-train-epochs 1 \
  --learning-rate 3e-4 \
  --warmup-steps 2000 \
  --per-device-train-batch-size 4 \
  --gradient-accumulation-steps 8 \
  --per-device-eval-batch-size 4 \
  --eval-steps 10000 \
  --save-steps 5000 \
  --logging-steps 100 \
  --fp16 \
  --alpha-ce 1.0 \
  --num-beams 1
```

**与 smoke 的区别**：
- `--student-model` 指向 smoke 产出（warm start，而非随机初始化）
- 去掉 `--max-train-samples`（全量 100 万 + 增强集）
- `--warmup-steps` 增大到 2000

有效训练集：1,000,000 + 2,800 + 40,000 = **1,042,800**，步数 = 1,042,800/32 ≈ **32,588**

**结果**：
- `eval_bleu ≈ 21.55`
- `eval_loss ≈ 2.859`
- `model.safetensors` ≈ 167MB
- CT2 int8 `model.bin` ≈ 44MB（44.23M 参数）

---

### 阶段 6：320d 学生全量训练（关键体积压缩步骤）

**目的**：训练最终 20MB 模型的浮点底座。d_model 从 512→320，词表保持 32001。

#### 6.1 生成 320d 配置

```bash
uv run -s scripts/make_student_config.py \
  --teacher-model outputs/opus-mt-small512d-opus100-joint32k \
  --output student_config_320d_enc5_dec2_joint32k.json \
  --d-model 320 \
  --encoder-layers 5 \
  --decoder-layers 2 \
  --attention-heads 8 \
  --ffn-dim 1280 \
  --vocab-size 32001
```

#### 6.2 OPUS-100 全量训练（1 epoch，从随机初始化）

```bash
rm -rf outputs/opus-mt-small320d-opus100-joint32k

uv run -s distill_en_zh.py \
  --teacher-model outputs/opus-mt-small512d-opus100-joint32k \
  --tokenizer-dir tokenizers/opus100_joint32k \
  --student-config student_config_320d_enc5_dec2_joint32k.json \
  --dataset-disk-path my_local_opus100 \
  --extra-train-csv data/extra.coffee.r100.csv \
  --extra-train-csv data/extra.travel.r20.csv \
  --output-dir outputs/opus-mt-small320d-opus100-joint32k \
  --max-eval-samples 2000 \
  --preprocess-num-proc 8 \
  --num-train-epochs 1 \
  --learning-rate 3e-4 \
  --warmup-steps 2000 \
  --per-device-train-batch-size 4 \
  --gradient-accumulation-steps 8 \
  --per-device-eval-batch-size 4 \
  --eval-steps 10000 \
  --save-steps 5000 \
  --logging-steps 100 \
  --fp16 \
  --alpha-ce 1.0 \
  --num-beams 1
```

**关键变化**：

| 参数 | 值 | 含义 |
|------|-----|------|
| `--teacher-model` | `outputs/opus-mt-small512d-opus100-joint32k` | 教师从原始 HF 改为自训的 512d+Joint32k（同词表） |
| `--student-config` | `student_config_320d_enc5_dec2_joint32k.json` | d_model=320 的新配置 |
| 无 `--init-from-teacher` | — | **从随机初始化**，因为 320d ≠ 512d，权重形状对不上 |

**为什么不能 `--init-from-teacher`？**  
教师 d_model=512，学生 d_model=320，Attention 权重形状（512×512 vs 320×320）不匹配，无法直接拷贝。

有效训练集：1,000,000 + 2,800 + 40,000 = **1,042,800**，步数 ≈ **32,588**

**结果**：
- `eval_bleu ≈ 17.36`（比 512d 的 21.55 低，正常——参数少了）
- `eval_loss ≈ 3.278`
- `model.safetensors` ≈ 76MB
- CT2 int8 `model.bin` ≈ **20MB** ✅（目标达成）

---

### 阶段 7（最终推荐）：money + coffee 联合短训

**目的**：同时修复金额小数 + 保住咖啡翻译，不能顾此失彼。

```bash
# 生成 r20 版 money 数据（比 r50 少，coffee 不会被压制）
uv run -s scripts/make_extra_money_data.py \
  --output-csv data/extra.money.synth.r20.csv \
  --num-examples 2000 --repeat 20 --seed 42

rm -rf outputs/opus-mt-small320d-opus100-joint32k-ft-money-coffee

uv run -s distill_en_zh.py \
  --teacher-model outputs/opus-mt-small512d-opus100-joint32k \
  --tokenizer-dir tokenizers/opus100_joint32k \
  --student-model outputs/opus-mt-small320d-opus100-joint32k \
  --dataset-disk-path my_local_opus100 \
  --max-train-samples 50000 \
  --max-eval-samples 500 \
  --extra-train-csv data/extra.coffee.r100.csv \
  --extra-train-csv data/extra.money.synth.r20.csv \
  --output-dir outputs/opus-mt-small320d-opus100-joint32k-ft-money-coffee \
  --preprocess-num-proc 8 \
  --num-train-epochs 1 \
  --learning-rate 1e-4 \
  --warmup-steps 200 \
  --per-device-train-batch-size 4 \
  --gradient-accumulation-steps 8 \
  --per-device-eval-batch-size 4 \
  --eval-steps 1000 \
  --save-steps 1000 \
  --logging-steps 50 \
  --fp16 \
  --alpha-ce 1.0 \
  --num-beams 1
```

**参数详解**：

| 参数 | 值 | 含义 |
|------|-----|------|
| `--student-model` | `outputs/opus-mt-small320d-opus100-joint32k` | 从阶段6全量模型加载 |
| `--max-train-samples` | 50000 | OPUS-100 取5万做锚定（比纯 money 短训的2万更稳） |
| `--extra-train-csv` ×2 | coffee + money r20 | 同时混入两类增强数据 |
| `--learning-rate` | 1e-4 | 比全量训练（3e-4）更小，温和微调 |
| `--warmup-steps` | 200 | 短训不需要长预热 |

**训练数据组成**：
```
OPUS-100 50,000 条（锚定）
+ extra.coffee.r100.csv  2,800 行
+ extra.money.synth.r20.csv  40,000 行
= 总计 92,800 行
步数 = 92,800 / 32 = 2,900 steps
```

**结果**：
- `eval_bleu ≈ 16.34`
- `eval_loss ≈ 3.301`
- `max_steps = 2900`（与实际 `checkpoint-2900` 吻合）

**关键验证（验证 pad embedding 仍为零）**：

```bash
uv run - <<'PY'
from transformers import MarianMTModel
m = MarianMTModel.from_pretrained("outputs/opus-mt-small320d-opus100-joint32k-ft-money-coffee")
pad = m.config.pad_token_id
norm = m.model.shared.weight[pad].norm().item()
print(f"Pad embedding norm: {norm}")  # 必须为 0.0
assert norm == 0.0
PY
```

---

### 阶段 8：CTranslate2 int8 量化（最终产物）

```bash
rm -rf outputs/opus-mt-small320d-opus100-joint32k-ft-money-coffee-ct2-int8

uv run -m ctranslate2.converters.transformers \
  --model outputs/opus-mt-small320d-opus100-joint32k-ft-money-coffee \
  --quantization int8 \
  --copy_files source.spm target.spm vocab.json tokenizer_config.json generation_config.json \
  --output_dir outputs/opus-mt-small320d-opus100-joint32k-ft-money-coffee-ct2-int8

# 验证体积
du -h outputs/opus-mt-small320d-opus100-joint32k-ft-money-coffee-ct2-int8/model.bin
# 应显示 ~20M
```

**参数含义**：

| 参数 | 含义 |
|------|------|
| `--model` | 输入：HF/Transformers 浮点模型目录 |
| `--quantization int8` | 输出权重用 int8 存储（每参数 1 字节） |
| `--copy_files ...` | 把 tokenizer 相关文件原样带进输出目录（注意不要拷 `config.json`！） |
| `--output_dir` | 输出：CT2 格式目录 |

> ⚠️ **不要把 `config.json` 放进 `--copy_files`**：转换器会自动生成 CT2 格式的 `config.json`；如果你拷了 HF 的 `config.json` 会冲突覆盖，导致 CT2 推理出错。

---

## 12. CTranslate2 int8 量化详解

### 12.1 为什么用 CT2

| 维度 | HF Transformers | CTranslate2 |
|------|-----------------|-------------|
| 推理速度 | 较慢（Python + PyTorch） | 快（C++，高度优化） |
| 内存占用 | 大 | 小 |
| 量化支持 | 有限 | 原生 int8 / int8_float16 |
| 部署难度 | 需完整 Python+PyTorch 环境 | 只需 CT2 库 |

### 12.2 int8 量化原理

对每个权重矩阵独立量化：
```python
# 量化（存储）
scale = max(abs(W)) / 127
W_int8 = round(W_float32 / scale)    # 范围 [-127, 127]，1 byte/参数

# 反量化（推理时）
W_float_approx = W_int8 * scale
```

精度损失极小（BLEU 变化通常 < 0.5），但体积和推理速度显著改善。

### 12.3 量化后目录结构

```
outputs/opus-mt-small320d-opus100-joint32k-ft-money-coffee-ct2-int8/
├── model.bin              # 量化后权重（≈20MB，int8）
├── config.json            # CT2 运行时配置（非 HF config）
├── shared_vocabulary.json # CT2 内部词表格式（id→token 列表）
├── source.spm             # SentencePiece 模型（从 HF 目录拷贝）
├── target.spm             # 同上（joint 词表，两者相同）
├── vocab.json             # token→id 映射（从 HF 目录拷贝）
├── tokenizer_config.json  # tokenizer 配置（从 HF 目录拷贝）
└── generation_config.json # 生成参数（从 HF 目录拷贝）
```

### 12.4 CT2 推理测试

```bash
# 单句翻译
uv run -s scripts/translate_ct2.py \
  --model-dir outputs/opus-mt-small320d-opus100-joint32k-ft-money-coffee-ct2-int8 \
  --device cuda \
  --compute-type int8_float16 \
  --beam-size 4 \
  --text "give me a cup of latte"

# 交互式翻译
uv run -s scripts/translate_ct2.py \
  --model-dir outputs/opus-mt-small320d-opus100-joint32k-ft-money-coffee-ct2-int8 \
  --device cuda \
  --compute-type int8_float16 \
  --beam-size 4
```

**推理参数**：

| 参数 | 值 | 含义 |
|------|-----|------|
| `--device` | `cuda` / `cpu` / `auto` | 推理设备 |
| `--compute-type` | `int8_float16` | int8 权重 + fp16 计算（GPU）；CPU 用 `int8` |
| `--beam-size` | 4 | Beam Search 宽度（越大质量越好但越慢） |
| `--max-decoding-length` | 64 | 最大解码长度 |

### 12.5 最终效果验证

| 输入 | 输出 | 状态 |
|------|------|------|
| `give me a cup of latte` | `给我一杯拿铁` | ✅ coffee 增强生效 |
| `give me a cup of caffe` | `给我一杯咖啡` | ✅ |
| `give a cup of coffe` | `给一杯咖啡` | ✅ |
| `The total is 19.99 USD.` | `总额为19.99美元。` | ✅ money 增强，小数保真 |
| `The total is $19.99.` | `总额为19.99美元。` | ✅ |
| `Subtotal: $1,234.56. Tax: $1.60. Total: $19.99.` | `小计:1,234.56美元。税费:1.60美元。总计:19.99美元。` | ✅ |
| `Tom is going to Beijing on 2026-04-20.` | `汤姆将于2026-04-20号去北京` | ✅ 日期保留 |
| `This is a dog` | `这是狗狗` | ⚠️（"狗狗"非最自然，可用纠错集改进） |

---

## 13. 参数速查表

### 13.1 蒸馏训练参数全览

| 参数 | 含义 | 阶段2（全量KD） | 阶段7（最终短训） |
|------|------|----------------|-----------------|
| `--student-config` | 从随机初始化创建学生 | `student_config_512d_dec2.json` | 无（用 `--student-model`） |
| `--student-model` | 从已有权重继续训练 | 无 | `outputs/opus-mt-small320d-opus100-joint32k` |
| `--teacher-model` | 教师路径 | `outputs/teacher-en-zh-hf` | `outputs/opus-mt-small512d-opus100-joint32k` |
| `--tokenizer-dir` | 自定义 tokenizer | 无（用教师自带） | `tokenizers/opus100_joint32k` |
| `--init-from-teacher` | 从教师复制同维度权重 | 开 | 无 |
| `--init-from-teacher-decoder-layer-map` | decoder 跳层映射 | 无 | 无（smoke 阶段用过） |
| `--dataset-disk-path` | 本地主数据集 | `my_local_opus100` | `my_local_opus100` |
| `--max-train-samples` | 主数据截断 | 无（全量） | 50000 |
| `--max-eval-samples` | 验证集截断 | 2000 | 500 |
| `--extra-train-csv` | 增强数据（可多次） | 无 | coffee + money r20 |
| `--extra-train-repeat` | 增强数据重复次数 | 1 | 1（重复已在文件名里） |
| `--num-train-epochs` | 训练轮数 | 1 | 1 |
| `--learning-rate` | 学习率 | 3e-5 | 1e-4 |
| `--warmup-steps` | 线性预热步数 | 2000 | 200 |
| `--per-device-train-batch-size` | 单 GPU batch | 4 | 4 |
| `--gradient-accumulation-steps` | 梯度累积步数 | 8 | 8 |
| `--per-device-eval-batch-size` | 验证 batch | 4 | 4 |
| `--eval-steps` | 每 N steps 评估 | 5000 | 1000 |
| `--save-steps` | 每 N steps 保存 | 5000 | 1000 |
| `--logging-steps` | 每 N steps 打印 | 50 | 50 |
| `--fp16` | 混合精度训练 | 开 | 开 |
| `--teacher-dtype` | 教师推理精度 | `fp16` | 无（alpha_ce=1.0，不调用 teacher） |
| `--temperature` | KD 温度 | 2 | 无（alpha_ce=1.0） |
| `--alpha-ce` | CE 权重（=1.0 关闭 KD） | **0.5（真蒸馏）** | **1.0（纯 CE）** |
| `--num-beams` | 评估生成 beam 宽度 | 1 | 1 |

### 13.2 模型架构参数（最终模型）

| 参数 | 值 | 含义 |
|------|-----|------|
| `d_model` | 320 | 隐藏层/embedding 维度（最影响体积） |
| `encoder_layers` | 5 | 编码器层数 |
| `decoder_layers` | 2 | 解码器层数 |
| `encoder_attention_heads` | 8 | 编码器注意力头数 |
| `decoder_attention_heads` | 8 | 解码器注意力头数 |
| `encoder_ffn_dim` | 1280 | 前馈网络维度（≈4×d_model） |
| `decoder_ffn_dim` | 1280 | 同上 |
| `vocab_size` | 32001 | 词表（32000 spm + 1 pad） |
| `pad_token_id` | 32000 | `<pad>` id |
| `decoder_start_token_id` | 32000 | decoder 起始（Marian 约定） |
| `activation_function` | swish | 激活函数 |
| `dropout` | 0.1 | dropout 比率 |
| `tie_word_embeddings` | true | input embedding 与 LM head 共享 |
| `share_encoder_decoder_embeddings` | true | encoder/decoder 共享 embedding |
| **总参数量** | **~20.02M** | |
| **CT2 int8 体积** | **~20MB** | |

### 13.3 数据集统计

| 数据源 | 行数 | 获取方式 |
|--------|------|----------|
| OPUS-100 train | 1,000,000 | `my_local_opus100/train`（来源 HF `opus100/en-zh`） |
| extra.coffee.r100.csv | 2,800（28×100） | 教师 CT2 生成 |
| extra.travel.r20.csv | 40,000（2000×20） | 教师 CT2 生成 |
| extra.money.synth.r20.csv | 40,000（2000×20） | 纯规则合成 |
| extra.money.synth.r50.csv | 100,000（2000×50） | 纯规则合成 |
| manual_corrections.csv | 6 | 人工纠错 |

---

## 14. 附录：名词速查

| 名词 | 解释 |
|------|------|
| Marian / MarianMT | OPUS 项目的 seq2seq Transformer 架构，轻量高效，适合翻译 |
| SentencePiece | Google 开源的 subword tokenizer，把文本切成更小的单元（subword piece） |
| Subword tokenization | 把词拆成更小单元（如 `latte` → `lat` + `te`），解决未知词（OOV）问题 |
| Joint 词表 | 源端和目标端共用同一套 SentencePiece 模型 |
| CTranslate2 (CT2) | 针对 Transformer 推理高度优化的 C++ 库，比 PyTorch 推理快很多 |
| int8 量化 | 把 FP32 权重（4 bytes/参数）压缩到 int8（1 byte/参数），体积减约 75% |
| Knowledge Distillation (KD) | 让小模型（学生）学习大模型（教师）的输出分布，而不只是 ground truth |
| Cross-Entropy (CE) | 预测分布与真实分布之间的差异（翻译训练最基本的 loss） |
| KL Divergence | 两个概率分布之间的差异（蒸馏时用于测量 teacher/student 输出差异） |
| Temperature (T) | 蒸馏温度，软化 softmax 分布；T 越大分布越平滑，信息越丰富 |
| BLEU | 翻译质量评估指标（0-100），与参考译文的 n-gram 重叠度；越高越好 |
| Beam Search | 解码时维护多个候选序列（beam=4 保留4个），取最优；比 greedy 质量更好 |
| Gradient Accumulation | 分多步计算梯度再更新，等效增大 batch size 但不增加显存 |
| FP16 混合精度 | 用半精度浮点训练（省显存、速度快），重要参数仍用 FP32 维护 |
| Warmup | 训练初期线性增加学习率，防止早期梯度爆炸 |
| Layer Map | 学生层与教师层的映射关系（跳层抽取：首尾层比连续前N层效果更好） |
| 灾难性遗忘 | 微调时模型忘记了原来学过的知识；解决方法：混合训练（新旧数据一起） |
| ZeroPadEmbedding | 把 `<pad>` 对应的 embedding 向量强制设为零（解决 HF 和 CT2 推理不一致） |
| OPUS-100 | 包含 100 种语言的大规模平行语料库，来自 OPUS 项目 |
| Tatoeba | 开源多语言句子翻译数据集（本项目早期实验用，不是最终模型主干数据） |
| HF / Hugging Face | 开源 ML 平台，提供 transformers/datasets 库和模型托管 |
| smoke test | 用小样本快速验证训练流程可以跑通（不是质量测试，而是流程测试） |
| alpha_ce | CE 损失权重；=0.5 时真蒸馏，=1.0 时纯 CE（关闭 KD） |
| 软标签 (soft labels) | 教师对每个词的完整概率分布（vs 硬标签 hard labels = 只有正确答案的 one-hot） |

---
