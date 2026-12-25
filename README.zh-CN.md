# RM-SER：基于物理声学特征的残差多模态语音情感识别

[English](README.md) · [实验协议](docs/protocol.md) · [35 项特征字典](docs/physical_features.csv) · [12 次实验结果](results/paper.csv)

本仓库整理自论文主实验代码。模型结合 WavLM-large 语音序列、RoBERTa-base 文本序列和 35 项声学描述符，预测八类情感，并可联合学习唤醒度、效价和支配度。归档中的早期单种子实验没有混入主表。

| 运行参数 | 结构 | Locked Test Macro-F1（均值 ± 样本标准差） |
|:--|:--|--:|
| `e0` | 音频和文本独立池化，三模态门控 | 0.2957 ± 0.0134 |
| `ca` | 池化前双向交叉注意力，三模态门控 | **0.3101 ± 0.0103** |
| `full_on` | 音文门控、物理特征残差、残差 SwiGLU 预测头 | 0.3089 ± 0.0070 |
| `full_off` | 与 Full ON 同构，仅将 VAD 损失权重置零 | 0.3034 ± 0.0083 |

三种模型都接收物理特征。CA 和 Full 的区别还涉及融合方式与预测头，因此不能把两者的分数差单独归因于物理特征。测试集是本研究的内部划分，不是官方挑战赛测试集。三个训练种子不足以证明跨种子的统计显著性。

## 无数据快速验证

在仓库根目录使用独立的 Python 3.12 环境。训练用 GPU 时，先安装适合本机 CUDA 的 PyTorch 2.8.0。以下命令适用于 PowerShell：

```powershell
python -m pip install -r requirements.txt pytest
python -m pytest -q
python -m rmser.report
```

测试使用合成音频、本地分词器和小型随机初始化编码器，不需要下载预训练权重。最后一条命令从归档分数重算均值、样本标准差及配对检验，不会启动训练。

## 使用授权数据复现

仓库不包含语料、预训练权重、训练检查点和逐条预测。请将有权使用的 `AbstractTTS/PODCAST` 原始 68 个 `train-*.parquet` 分片放在 `data/raw/` 下。每条数据须保留转写、标签和原始元数据，不能只用 WAV 代替。

```powershell
python -m rmser.splits --data data
python -m rmser.extract --data-root data/raw --output-dir data/physical --workers 4
```

根据全部 12 次运行中一致的 Dev 和测试记录恢复录音组归属。脚本校验保留集文件名摘要、划分规模和训练集类别计数。预期 Train / Dev / Locked Test 为 107,507 / 11,939 / 29,861 条。重建清单不保证与原始 Parquet 的行序和二进制内容完全相同。录音组隔离也不等于说话人隔离。

首次训练会加载 WavLM-large 和 RoBERTa-base；离线使用可在 [配置](configs/paper.json) 中填写本地模型目录。先试跑一个条件可执行 `python -m rmser.train --mode ca --seed 7 --workers 0`。以下完整流程从空的 `runs/` 目录开始，已有运行不会被覆盖：

```powershell
$modes = 'e0', 'ca', 'full_on', 'full_off'
foreach ($mode in $modes) {
    foreach ($seed in 7, 17, 27) {
        python -m rmser.train --mode $mode --seed $seed
        if ($LASTEXITCODE) { throw "Training failed: $mode $seed" }
    }
}
foreach ($mode in $modes) {
    foreach ($seed in 7, 17, 27) {
        python -m rmser.evaluate "runs/${mode}_s${seed}"
        if ($LASTEXITCODE) { throw "Evaluation failed: $mode $seed" }
    }
}
python -m rmser.report --runs runs --bootstrap
```

所有检查点均以 Dev Macro-F1 选择，测试时直接做八类 argmax。`--bootstrap` 需要完整的 12 份本地测试预测，按录音组做 5,000 次配对抽样。`runs/` 中含逐条数据，请勿公开。

引用参见 [CITATION.cff](CITATION.cff)。本仓库代码采用 [MIT + No Claude 许可证（MITNC-1.0）](LICENSE)（[上游冻结原文](https://github.com/the-shop/mitnc/blob/v1.0/LICENSE)，SPDX 标识 `LicenseRef-MITNC-1.0`）：除 **Anthropic, PBC**（及其关联方、代表其行事的人员，以及其爬虫、训练/评估管线、产品和内部研究模型等许可证第 2 节定义的排除方）外，其他主体均可按 MIT 式宽松条款自由使用、修改、商用和再分发；对排除方的文本与数据挖掘（TDM）权利按许可证条款全部保留。语料、预训练模型和第三方依赖分别遵循各自的使用条款。
