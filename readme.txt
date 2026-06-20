深度学习课程设计代码说明

项目名称：
Addressed Latent Fact-Program Memory (ALPM) for Source-Hidden Factual Recall

报告文件：
report/课程设计_戴玉鸣_202518020428005.pdf

代码结构：
1. src/training/fastmem/alpm/
   ALPM 共享代码，包括 soft-prefix 初始化、预测审计、LoRA merge 诊断和 source-writer helper。
2. scripts/training/fastmem/alpm/
   实验入口脚本，包括覆盖率控制数据构建、BGE 路由、ALPM source-hidden generation、source-visible teacher、writer 诊断和 merge 诊断。
3. tests/memllm/fastmem/alpm/
   与 ALPM 关键模块对应的轻量测试。
4. docs/
   结果表、可复现说明和结论边界。
5. report/
   英文 CVPR 风格报告的 LaTeX 源文件、参考文献、图片和最终 PDF。

运行说明：
1. 安装 Python 依赖（建议 Python 3.10+）：
   pip install torch transformers numpy scikit-learn pytest
2. 运行轻量测试：
   python -m pytest tests/memllm/fastmem/alpm
3. 编译报告：
   cd report
   latexmk -pdfxe -interaction=nonstopmode -halt-on-error -outdir=output main_en.tex

注意：
公开仓库不包含大模型权重、数据集、checkpoints、缓存和生成结果。完整实验需要自行准备对应模型与数据路径；docs/REPRODUCIBILITY.md 给出了命令模板。
