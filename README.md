# B06 · 从自动微分到字符语言模型
> 我去了我才发现我neural拼错了...
跟随 Andrej Karpathy 的 [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html) 完成的 Python 复现、中文学习笔记与实验。

## 阅读顺序

| 实验 | 重点 |
| --- | --- |
| [Micrograd · 推导与验证](01_micrograd/micrograd.ipynb) | 从标量计算图推导反向传播，使用有限差分和 PyTorch 验证梯度 |
| [Micrograd · XOR 训练](01_micrograd/train_xor.ipynb) | 调用本地 [自动微分引擎](01_micrograd/micrograd/engine.py) 与 [神经网络模块](01_micrograd/micrograd/nn.py)，检查反传并训练异或模型 |
| [Makemore Part 1 · 字符级 Bigram](02_makemore_bigram/bigram.ipynb) | 在 32,033 个名字上比较计数模型与单层分类器，观察平滑、学习率、负对数似然与采样效果 |

## 本地运行

使用 Python 3.13，在仓库根目录打开 PowerShell，运行以下命令。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyter lab
```

在 JupyterLab 中打开相应笔记，每份使用独立内核从头运行。工作目录为笔记所在文件夹。CPU 即可完成实验。交互图表可在本地切换字符和查看概率。不同 PyTorch 版本的随机采样结果可能有差异。

## 参考资料

- [Micrograd](https://github.com/karpathy/micrograd) · [上游许可](01_micrograd/LICENSE.micrograd)
- [Makemore](https://github.com/karpathy/makemore) · [原始名字数据](https://github.com/karpathy/makemore/blob/master/names.txt) · [上游许可](02_makemore_bigram/LICENSE.makemore)
- [课程 Notebook](https://github.com/karpathy/nn-zero-to-hero)
