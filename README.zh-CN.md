# φ-OTDR：为什么分类变差了，漏报反而少了？

[English](README.md) · [直接查看 7 张表](RESULTS.md) · [查看图 3 至图 6](results/charts.png) · [实验协议与完整命令](PROTOCOL.md)

一次敲击，判成挖掘和判成背景，在六分类里都算错一次。但如果系统对所有非背景窗口都报警，前者仍会通知值班人员，后者却不会。

我最初想知道，一阶时间差分能不能减少漏报。种子 17 的结果看起来有些矛盾：准确率从 92.54% 降到 75.56%，但漏报从 32 个降到 2 个。把错误拆开看才发现，差分模型更少把扰动当作背景，却更容易混淆扰动的类型，事件间错分从 142 个增至 598 个。

因此，我把两个问题分开：**先让差分模型决定是否报警，再让原始光强模型判断事件类型。** 这个固定级联不需要训练第三个模型。

![两组复验中的漏报与事件间错分。两列的横轴刻度不同。](results/tradeoff.svg)

## 不装依赖，先核对报告

只查看结果，点上方的表格和图即可。想自己复算，[下载 v1.0.0 源码包](https://github.com/0error0warning/otdr-lab/archive/refs/tags/v1.0.0.zip)，解压后在含 `recount.py` 的目录中打开终端。使用 Python 3.10 或更高版本运行：

```sh
python recount.py --zh
python recount.py --check
```

在 macOS 或 Linux 上，如果没有 `python` 命令，改用 `python3`。这两条命令无需显卡、联网或安装第三方库。

- 第一条命令从[汇总计数](results/validation.json)复算漏报、误报、类型错分和挖掘判决变化。
- 第二条命令检查计数能否相互对应，并逐项核对[结果页](RESULTS.md)。`python recount.py --all` 打印全部表格；`--json` 导出与报告七张表同序的表体。
- 复算能检查数字之间的关系，不能代替重新训练。置信区间端点来自原来的分组重抽样，单靠合并后的计数不能重建组间差异。

## 先看表 5，再看表 6

| 随机种子 | 原漏报 | 重新检出 | 新增漏报 | 级联后漏报 | 误报（原始与级联） | 类型错分（原始与级联） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 29 | 28 | 27 | 3 | 4 | 8 与 1 | 182 与 183 |
| 43 | 21 | 20 | 2 | 3 | 16 与 2 | 179 与 180 |

表 5 的“重新检出”只要求触发报警，不代表类型判对。表 6 追问的是：如果优先处理标为挖掘的报警，要复核多少个窗口？两次复验中，待复核的窗口分别从 393 个减至 391 个、从 434 个减至 426 个。不过，402 个真实挖掘窗口的判决在每次复验中都没有改变。**减少的是背景误警，挖掘识别率没有提高。**

种子 43 还有一个容易看漏的细节：原先误判为挖掘的 9 个背景窗口全部被排除，级联判为挖掘的 1 个背景窗口则是新增的。只看表 6 的总数，分不清它是原来的还是新增的。复核程序利用同一窗口在两种方法下的联合计数，能把这两种情况分开。

**级联不是漏报最少的方案。** 表 7 中，先平均两路概率，再分别判定是否报警和事件类型，两次都只漏报 1 个窗口，代价是误报从级联的 1 个、2 个增加到 6 个、3 个。选哪一种，要看现场能承受多少误报。

两次复验沿用同一批 2,467 个验证窗口，不是两批独立采集。按 85 个文件名前缀组配对重抽样，种子 29 的漏报率差值区间仍跨过零。这里统计的是窗口，不能据此推断现场每小时误警数。

## 自己训练和验证

数据来自 Cao 等的论文及 BJTUSensor 发布页。[1][2] 请按[原作者说明](https://github.com/BJTUSensor/Phi-OTDR_dataset_and_codes/tree/7f43bd2c09b7229c62d6bc2b0d089bba7980ab02)获取非商业科研用数据，并按要求引用论文和仓库。[2]

使用 Python 3.12 的独立环境，先按[环境说明](PROTOCOL.md)安装适合本机的 PyTorch 2.8.0。按顺序执行下面的命令。前两条不需要数据集，训练的输出目录必须是新目录：

```sh
python -m pip install -r requirements.txt
python train.py --smoke --device cpu --out smoke
python split.py DATA/train/label.txt
python train.py --data DATA --pair round-29 --out runs
python cascade.py runs/round-29
```

`DATA` 是包含 `train` 文件夹的数据根目录。`--smoke` 仅用临时生成的矩阵检查代码能否运行，不产生可用于报告的实验成绩。将 `round-29` 换成 `all` 并指定新的输出目录，可以执行全部 10 次训练。模型权重由训练程序在本地保存；本仓库不分发原始数据、逐窗预测或预训练权重。

[模型和预处理](model.py) · [训练](train.py) · [级联判决](cascade.py) · [评估](evaluate.py) · [分组统计](compare_grouped.py) · [作图](figures.py)

研究重点是减少漏报，并区分检出与分类的代价。生成式人工智能辅助文献检索、程序实现、实验运行、复核、作图和文稿起草。

## Sources

[1] https://www.sciencedirect.com/science/article/pii/S266695012300024X — Cao X, Su Y, Jin Z, Yu K. An open dataset of φ-OTDR events with two classification models as baselines. Results in Optics, 2023, 10: 100372. DOI: 10.1016/j.rio.2023.100372.

[2] https://github.com/BJTUSensor/Phi-OTDR_dataset_and_codes/tree/7f43bd2c09b7229c62d6bc2b0d089bba7980ab02 — BJTUSensor. Phi-OTDR_dataset_and_codes. Dataset access, reference implementations and use conditions, revision 7f43bd2.
