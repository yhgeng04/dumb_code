# dumb_code

**从公式到代码，一次拆解一个 Transformer 组件。**

PyTorch · Attention · RoPE · Learning by doing

---

这是一个通过小型 assignment 学习大模型基础组件的练习仓库。每一题聚焦一个概念：先理解原理，再用张量运算实现，最后用测试检查细节。

## 📚 练习目录

| 编号 | 主题 | 重点 | 入口 |
| :--- | :--- | :--- | :--- |
| 00 | 单头因果注意力 | 缩放点积、因果掩码、softmax 与梯度 | [查看练习](assignment00_attention/) |
| 01 | 旋转位置编码（RoPE） | 对 Q、K 按位置旋转，理解相对位置信息 | [查看练习](assignment01_rope/) |

### 00 · Causal Attention

从已投影的 Q、K、V 出发，计算缩放点积注意力，并用因果掩码阻止当前位置读取未来信息。练习输入与输出的形状为 `[B, T, D]`，并关注不同长度、批次和反向传播。

### 01 · Rotary Position Embedding

用 PyTorch 张量运算对 Q、K 的特征对进行旋转，让注意力分数体现相对位置。练习包含位置索引、不同头数和维度等细节；测试覆盖已知角度、范数与相对位置性质等。

## 🚀 快速开始

建议使用 **Python 3.10+**。普通 CPU 即可运行练习，无需下载数据集或模型权重。各目录的 README 包含题目、约束与更详细的说明。

```bash
git clone https://github.com/yhgeng04/dumb_code.git
cd dumb_code
```

选择一个目录，安装其依赖并运行测试：

```bash
# Assignment 00
cd assignment00_attention
python -m pip install -r requirements.txt
python -m pytest -q -x

# 接着从 Assignment 00 目录进入 Assignment 01
cd ../assignment01_rope
python -m pip install -r requirements.txt
python -m pytest -q
```

## 🗂️ 仓库结构

| 目录 | 主要文件 |
| :--- | :--- |
| [`assignment00_attention/`](assignment00_attention/) | `attention.py`、`test_attention.py`、`requirements.txt`、`README.md` |
| [`assignment01_rope/`](assignment01_rope/) | `rope.py`、`test_rope.py`、`requirements.txt`、`README.md` |

## 🧭 学习路径

**Attention → RoPE → 多头注意力（MHA / MQA / GQA）→ KV Cache**

仓库目前包含前两个练习；后续方向用于继续探索，并不代表已有实现。

---

*把每一个小组件弄明白，再把它们连接起来。*
