# Assignment 00　单头因果注意力

用 PyTorch 写出一个可以反向传播的 `causal_attention`。先核对一行手算结果，再扩展到不同长度、多个样本和梯度测试。准备好 Python 环境后，预计用时 30–60 分钟。普通 CPU 即可，无需下载数据集或模型权重。

## 1　开始练习

解压后在 `assignment00_attention` 目录打开终端。建议使用 Python 3.10 或更高版本。如果已有 PyTorch 和 pytest，可跳过安装。

```bash
python -m pip install -r requirements.txt
python -m pytest -q -x
```

第一次运行会在第一项测试停下并提示 `NotImplementedError`，因为函数仍是空的。打开 `attention.py`，按里面的五处 TODO 完成函数，替换掉最后的 `raise NotImplementedError(...)`。

| 文件 | 用途 |
|---|---|
| `attention.py` | 只需修改和提交这个文件。末尾留有四道思考题的答题位置 |
| `test_attention.py` | 10 个公开测试，保留原样 |
| `requirements.txt` | PyTorch 和 pytest 依赖 |
| `README.md` | 题面、课堂样例、运行命令和评分方式 |

## 2　实现目标

```python
def causal_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
) -> torch.Tensor:
    ...
```

输入的 Q、K、V 已经完成线性投影。它们的形状均为 `[B, T, D]`，其中 B 为批大小，T 为序列长度，D 为一个头的特征维度。三个维度均为正整数，T 和 D 可以不同。返回一个形状为 `[B, T, D]` 的张量。

目标计算为

$$
O = \operatorname{softmax}\left(\frac{QK^{\mathsf T}}{\sqrt D}+M\right)V
$$

每个样本独立计算。第 i 行表示查询位置 i，第 j 列表示信息来源 j。位置 i 可以读取自己和之前的位置，不能读取未来。因果掩码 M 在可见位置为 0，在未来位置为负无穷。每一行可见位置的权重之和应为 1。

### 实现约束

- 使用 PyTorch 张量运算。可以使用矩阵乘法、三角矩阵、布尔掩码、softmax 等基础操作。不要写 Python 循环。
- 函数内不能使用 `scaled_dot_product_attention`、`nn.MultiheadAttention` 或其他现成注意力实现。测试文件可调用官方实现作对照。
- 保持输入的设备和浮点类型，支持 float32、float64，不原地改写 Q、K、V。保留对三者的自动求导。
- 本题只做单头因果自注意力的核心计算。无需加入 RoPE、QKV 投影、多头拆分、Dropout、填充掩码或输出投影。

## 3　复现课堂例子

沿用「小明 / 说 / 他 / 饿了」这四个教学 token。取 B=1、T=4、D=2。下面只看“他”对应的第 3 行，也就是 Python 索引 2。这里的向量是为了便于手算而设定的。

| 来源 | 缩放后、加掩码前的分数 | V |
|---|---:|---|
| 小明 | ln 2 | [2, 0] |
| 说 | 0 | [0, 2] |
| 他 | 0 | [2, 2] |
| 饿了 | ln 4 | [0, 4] |

先用纸笔计算这四个位置的权重，再检查输出向量是否为 `[1.5, 1.0]`。你可以在公开测试的 `test_03_classroom_example` 中找到完整输入。

```bash
python -m pytest -q -k classroom
```

## 4　按失败项排查

先通过前四个测试，再运行全部用例。出现报错时，先看第一个失败位置，确认它对应哪个计算步骤。

```bash
python -m pytest -q -k "test_01 or test_02 or test_03 or test_04"
python -m pytest -v
```

| 编号 | 验证内容 | 失败时先检查 |
|---|---|---|
| 01 | 只有一个 token | 对角线是否可见 |
| 02 | 匹配分数都相等 | 各位置的可见范围和归一化方向 |
| 03 | “小明说他饿了” | 第 3 行的权重和输出 |
| 04 | T 和 D 不相等 | 缩放使用了哪个维度 |
| 05 | 只改未来的 K 和 V | 前缀输出是否保持不变 |
| 06 | 与 PyTorch 的结果对照 | 整个 batch 的数值和形状 |
| 07 | 样本独立性和输入保护 | 有没有跨样本计算或修改输入 |
| 08 | 非连续的 float64 输入 | 有没有强制转为单精度或假定内存连续 |
| 09 | 大幅度正负分数 | 有没有溢出、NaN 或 Inf |
| 10 | 对 Q、K、V 的反向传播 | 梯度是否和官方实现一致 |

最后运行 `python -m pytest -q`，目标是看到 `10 passed`。本题在 CPU 上验证。公开测试对 float32 用 2e-5 的绝对和相对容差，对 float64 用 1e-9。

## 5　提交与批改

在 `attention.py` 底部用注释回答原来的四道思考题。分别解释打分矩阵的方向、掩码与归一化的先后顺序、改变 V 的影响，以及序列变长带来的矩阵规模变化。将这一个文件发回对话即可。遇到卡点也可以先发代码和第一条失败信息。

| 分值 | 批改内容 |
|---|---|
| 40 | 点积方向、缩放、归一化、对 V 的加权求和 |
| 20 | 因果性、不同张量形状和批次独立性 |
| 15 | 数值稳定性、输入保护、类型和 Q/K/V 梯度 |
| 15 | 张量化实现、可读性和计算开销 |
| 10 | 四道思考题，每题 2.5 分 |

沿用上一份作业的通过标准。总分至少 85 分，且核心数值、因果性与梯度正确。批改时还会使用额外输入检查，并对出错的地方给出复现方式和修改提示。

可选阅读：[Attention Is All You Need，第 3.2 节](https://arxiv.org/abs/1706.03762)。
