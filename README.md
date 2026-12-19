<p align="center">
  <a href="./张天羽_汪琪峰_李菩_人工智能与机器学习课程大作业.pdf">
    <img src="./assets/overview.svg" width="100%" alt="AI / ML 2026 · 股价时间序列、黑白棋与图像分类">
  </a>
</p>

<h1 align="center">人工智能与机器学习</h1>

<p align="center">
  浙江大学控制科学与工程学院 · 课程大作业<br>
  <strong>张天羽　汪琪峰　李菩</strong>
</p>

<p align="center">
  <a href="./张天羽_汪琪峰_李菩_人工智能与机器学习课程大作业.pdf"><strong>阅读报告 ↗</strong></a>
  · <a href="#实验结果">实验结果</a>
  · <a href="#快速开始">快速开始</a>
  · <a href="#模型权重">模型权重</a>
</p>

## 实验结果

| 任务与源码 | 评估结果 | PDF 页码 |
| :--- | :--- | ---: |
| [A 股预测](./A股预测/main.py) · CatBoost | Mo 复测 MAE **0.5742 元**，MAPE **2.05%** | 9‑45 |
| [黑白棋](./黑白棋%28Mini%20AlphaGo%29/main.py) · 蒙特卡洛树搜索与残局精确搜索 | Mo 三个难度，执黑 **10 胜 0 负** | 46‑70 |
| [手写数字识别](./手写数字识别与垃圾分类/predict_mnist.py) · 十模型集成 | MNIST **99.80%**，QMNIST 扩展集 **99.692%** | 71‑79 |
| [垃圾分类](./手写数字识别与垃圾分类/main.py) · ConvNeXt V2-Large | 选模权重在独立留出集上答对 **130 / 130** 张，另行全量重训后在 Mo 获 **100.0 分** | 80‑95 |

**局部改善能否带来整体收益？**

- **A 股预测**　214 只股票的 325,206 个回测窗口中，涨跌停组只占 2.12%。这一组的平均绝对误差比沿用前一日收盘价低 3.96%。计入普通交易日后，整体 MAE 从 0.46203 元升至 0.46316 元，差值的 95% 分块重采样区间包含零。
- **黑白棋**　从 34 个残局中选取旧版失分的全部 10 个和未失分的 5 个，各测两次。新版在这 30 次选点中找到最优着法的次数从 10 次增至 18 次。新旧版直接对弈 28 局，双方各胜 14 局。
- **数字识别**　集成从六个模型增至十个后，单图前向计算从 6 次增至 42 次。在 QMNIST 的 50,000 张扩展测试图像上，十模型纠正 33 张、新错 30 张，净少错 3 张。
- **垃圾分类**　在 459 张选模图上，25 种候选方案有 22 种全对。用负对数似然打破平局后，选中 Large（种子 2026）。四组 ConvNeXt V2 权重在留出集上均为 130/130，每类只有 5 张，难以据此区分模型优劣。

### 除权除息数据集

[下载数据与查看字段说明](./A股预测/datasets/ex_dates/) · 2024–2026 年 · 2,695,294 个窗口 · 10,500 个除权除息日

用前 14 个收盘价判断次日是否除权除息。四份文件分别用于训练、验证、跨年度测试和跨股票测试。报告第一部分第 8 节比较了两组测试中的漏报、误报与价格误差。Mo 复测时，加入分红修正后 MAE 从 0.5742 元升至 0.5744 元，仓库保留原预测程序。

## 快速开始

本仓库提供推理程序、图像权重和评估数据。报告中引用的训练脚本、历史版本和原始实验日志未随附。平台截图见 PDF 第 43、69–70、93 页，黑白棋逐局记录见第 68 页。

使用 Python 3.10 和 [Git LFS](#模型权重)，在克隆后的仓库根目录执行以下命令。只核对股价预测或黑白棋时，可以跳过图像权重下载，按下方单项说明安装依赖。

```bash
git lfs pull
python -m pip install -r requirements.txt
python check.py
```

[check.py](./check.py) 默认检查课程序列、完成一局短时限自对弈，并试跑 10 张数字图和 3 张物品照片。`python check.py --full` 按下表依次运行四项测试。图像全量评估优先使用 CUDA，在 CPU 上耗时较长。实测正确张数或数字识别的配对结果与预期不符时，脚本会报错。

| 单项测试 | 数据与运行方式 |
| :--- | :--- |
| `python check.py stock` | 仅需 NumPy。核对第一部分表 3.4 的分组数量和第 7.4 节的两例预测。在 [课程序列](./A股预测/train_data.npy) 的 1,985 个窗口上，末值基线 MAE 为 0.26418 元，复测程序为 0.26201 元。 |
| `python check.py reversi --full` | 需 `func-timeout==4.3.5`。检查开局、单方跳过和六空格残局，再用课程的 [board.py](./黑白棋%28Mini%20AlphaGo%29/board.py) 和 [game.py](./黑白棋%28Mini%20AlphaGo%29/game.py) 按默认时限完成自对弈。 |
| `python check.py digits --full` | [MNIST 官方测试集](./手写数字识别与垃圾分类/datasets/5fbdf571c06d3433df85ac65-momodel/MNIST/test) 共 10,000 张。六模型答对 9,974 张，十模型答对 9,980 张，纠正 9 张、新错 3 张。 |
| `python check.py garbage --full` | [垃圾分类留出集](./手写数字识别与垃圾分类/datasets/5fbdf571c06d3433df85ac65-momodel/garbage_26x100/val) 共 26 类，每类 5 张。随附的选模权重答对 130 张。 |

股价模型训练年份晚于课程序列，这组误差仅供核对计算过程。214 只股票的历史回测和 Mo 复测使用不同样本，平台反馈也参与了修正倍数的选择。黑白棋自对弈用于检查程序能否正常完赛，比分会随搜索过程变化。

### 两项扩展复核

以下命令单独运行，均不包含在 `--full` 中。

| 命令 | 复核内容 |
| :--- | :--- |
| `python check.py events` | 先用 `python -m pip install pyarrow` 安装读取依赖。核对四份 [除权除息数据](./A股预测/datasets/ex_dates/) 的窗口数和事件数，复算第一部分第 8.6 节误差表前两行。 |
| `python check.py qmnist` | 首次运行由 TorchVision 下载 [QMNIST](https://github.com/facebookresearch/qmnist) 测试集至本地缓存。连接失败时改用 jsDelivr 镜像，沿用相同的文件校验值。取后 50,000 张，六模型答对 49,843 张，十模型答对 49,846 张。 |

### 直接调用

以下示例分别在对应作业目录中运行。上面的 `check.py` 命令统一在仓库根目录运行。

<details open>
<summary><strong>01　A 股预测</strong>　·　14 个收盘价 → 次日收盘价</summary>

在 [A股预测](./A股预测) 目录运行。树参数已嵌入程序，只需安装 NumPy。

```bash
python -m pip install numpy==1.26.4
```

每行按时间从早到晚排列，输入形状为 `(N, 14)`，输出为 `(N, 1)`，单位为元。下面复算报告第一部分第 7.4 节的两个例子，分别对应普通交易日和连续涨停。

```python
import numpy as np
from main import predict

prices = np.array([
    [15.35, 15.13, 15.01, 15.01, 14.70, 14.51, 14.39,
     14.35, 14.56, 13.10, 13.78, 13.13, 13.38, 13.23],
    [5.92, 5.87, 6.01, 6.02, 5.83, 5.84, 5.82,
     5.91, 6.50, 7.15, 7.87, 8.66, 9.53, 10.48],
])
print(predict(prices).round(4))
# [[13.2834]
#  [11.5153]]
```

</details>

<details>
<summary><strong>02　黑白棋</strong>　·　8 × 8 棋盘 → 落子坐标</summary>

在 [黑白棋（Mini AlphaGo）](./黑白棋%28Mini%20AlphaGo%29) 目录运行，仅使用 Python 标准库。用 `X` 表示黑棋，`O` 表示白棋，`.` 表示空格。列从左到右为 A–H，行从上到下为 1–8。

```python
from board import Board
from main import AIPlayer

board = Board()
black = AIPlayer("X")
move = black.get_move(board)
assert move in {"C4", "D3", "E6", "F5"}
print(move)
```

初始局面有四个合法落点，随机模拟可能给出不同选择。当前玩家无棋可下时，`get_move` 返回 `None`。

</details>

<details>
<summary><strong>03　手写数字识别与垃圾分类</strong>　·　单张图片 → 数字或英文物品名</summary>

先[下载模型权重](#模型权重)，再进入 [手写数字识别与垃圾分类](./手写数字识别与垃圾分类) 目录安装依赖。

```bash
python -m pip install numpy==1.26.4 Pillow==12.0.0 torch==2.11.0 torchvision==0.26.0
```

下面读取仓库中的第一张 MNIST 测试图和一张塑料瓶照片。换用自己的图片时，手写数字请用黑底亮字，单个数字居中。

```python
from pathlib import Path
import numpy as np
from PIL import Image
from predict_mnist import predict as predict_digit
from main import predict as predict_garbage

data = Path("datasets/5fbdf571c06d3433df85ac65-momodel")
idx = data / "MNIST/test/t10k-images-idx3-ubyte"
digit = np.fromfile(idx, dtype=np.uint8, offset=16, count=784).reshape(28, 28)
print(predict_digit(digit))  # 7

with Image.open(data / "garbage_26x100/val/00_00/00037.jpg") as image:
    print(predict_garbage(image))  # Plastic Bottle
```

</details>

## 模型权重

只有图像分类需要单独的权重文件。11 个文件共约 1.04 GB，由 Git LFS 管理。安装 Git LFS 后，在仓库根目录运行以下命令。

```bash
git lfs pull
```

首次预测时，程序根据配置从 [results/deploy](./手写数字识别与垃圾分类/results/deploy) 加载对应模型，后续调用复用已加载的权重。

| 配置 | 模型与数据 |
| :--- | :--- |
| [mnist.json](./手写数字识别与垃圾分类/results/deploy/mnist.json) | 六个单视角模型和四个九视角模型各占一半权重。选模后用 MNIST 官方 60,000 张训练图像微调。 |
| [garbage.json](./手写数字识别与垃圾分类/results/deploy/garbage.json) | 对应报告第三部分第 7 节。用 1,829 张照片拟合，459 张选模，130 张留作独立评估。第 8 节的平台成绩对应另一套全量重训权重。 |

垃圾分类网络改编自 [ConvNeXt V2](https://github.com/facebookresearch/ConvNeXt-V2/tree/2553895753323c6fe0b2bf390683f5ea358a42b9)，随机深度实现参考 [timm](https://github.com/huggingface/pytorch-image-models/blob/v0.9.12/timm/layers/drop.py)。相关署名与许可文本见 [main.py](./手写数字识别与垃圾分类/main.py)。
