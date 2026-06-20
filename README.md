# ALPM 深度学习课程大作业

本仓库为深度学习课程设计项目 **Addressed Latent Fact-Program Memory
(ALPM)** 的代码、报告和复现说明。项目关注的问题是：能否让大语言模型在
推理时不读取原始源文本的情况下，利用一个可寻址的 latent soft-prefix
memory slot 改变事实性回答。

ALPM 位于检索增强生成（RAG）和普通 answer-token 监督微调（SFT）之间：
它不把源文本直接放入 prompt，也不把所有事实写成一个全局 LoRA 更新；而是
为事实构造可寻址的潜在记忆程序，由路由器根据自然问题选择 slot，再把选中
的 soft-prefix embedding 注入冻结 Qwen decoder。

## 仓库内容

- `report/课程设计_戴玉鸣_202518020428005.pdf`：英文正式报告。
- `report/main_en.tex`：英文报告 LaTeX 源文件。
- `report/main_zh.tex`、`report/main_zh.pdf`：中文检查稿，便于对照阅读。
- `src/training/fastmem/alpm/`：ALPM 共享代码，包括 soft-prefix 初始化、
  预测审计、LoRA merge 诊断和 source-writer helper。
- `scripts/training/fastmem/alpm/`：实验入口脚本，包括 coverage-control 数据
  构建、BGE 路由、source-hidden generation、source-visible teacher、
  writer 诊断和 merge 诊断。
- `tests/memllm/fastmem/alpm/`：ALPM 关键模块的轻量测试。
- `docs/RESULTS.md`：报告中使用的主要结果表。
- `docs/REPRODUCIBILITY.md`：环境配置和复现命令模板。
- `docs/CLAIM_BOUNDARY.md`：当前结果支持的结论和仍未解决的问题。

## 主要结果

下表为报告保留的多问答结果。ALPM memory-on 行均为 source-hidden decode；
source-visible teacher 只作为上界参考。

| 条件 | Decode 时源文本可见 | 命中数 |
| --- | --- | ---: |
| Base Qwen question-only | 否 | 620 / 1792 |
| ALPM K8, masked BGE key | 否 | 736 / 1792 |
| ALPM K8, unmasked BGE key | 否 | 742 / 1792 |
| Source-derived ALPM, source-context route | 否 | 739 / 1792 |
| True-source visible teacher | 是 | 1016 / 1792 |

这些结果说明，在 coverage-control 设置下，被路由选中的 latent fact program
可以影响冻结 decoder 的短答案召回表现。当前结果不等价于 prompt-level RAG，
也不是普通 QA-answer SFT；同时，learned source writer 和 backbone
consolidation 仍是后续问题。

## 环境配置

建议使用 Python 3.10 或更新版本：

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

运行轻量测试：

```bash
python -m pytest tests/memllm/fastmem/alpm
```

编译英文报告：

```bash
cd report
latexmk -pdfxe -interaction=nonstopmode -halt-on-error -outdir=output main_en.tex
```

## 复现实验

完整实验需要本地准备对应的大模型、BGE embedding 模型、QA rows 和 source
windows。仓库中的脚本和 `docs/REPRODUCIBILITY.md` 给出了命令模板，例如：

```bash
python scripts/training/fastmem/alpm/build_coverage_first_alpm_data.py \
  --source-jsonl path/to/source_windows.jsonl \
  --qa-jsonl path/to/qa_rows.jsonl \
  --out-dir artifacts/alpm_data

python scripts/training/fastmem/alpm/route_bge_biencoder.py \
  --facts-jsonl artifacts/alpm_data/facts.jsonl \
  --questions-jsonl artifacts/alpm_data/questions.jsonl \
  --model-name-or-path models/bge-base-en-v1.5 \
  --out-jsonl artifacts/alpm_data/routes.jsonl

python scripts/training/fastmem/alpm/run_soft_prefix_alpm.py \
  --facts-jsonl artifacts/alpm_data/facts.jsonl \
  --routes-jsonl artifacts/alpm_data/routes.jsonl \
  --model-name-or-path models/Qwen3-4B-Instruct-2507 \
  --out-jsonl artifacts/alpm_predictions.jsonl
```

为控制仓库体积，模型权重、数据集、checkpoints、cache 和生成结果没有放入
GitHub。报告中的分数、数据集拆分和结论边界见 `report/` 与 `docs/`。
