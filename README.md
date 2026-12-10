# 变长符号序列对齐训练台

基线以帧特征和非逐帧目标符号训练小型线性模型，在本机 C++ 内核里对所有合法单调对齐作概率边际化。路径、模型梯度、逐帧符号后验及报告都来自同一条 CPU 计算链。样本是合成离散事件数据。

## 运行

需要 Python 3.9+、C++20 编译器和 Make。

```sh
make check
make bench
python3 -m alignlab fixture > tiny.ndjson
python3 -m alignlab inspect tiny.ndjson --chunk 1
python3 -m alignlab score tiny.ndjson
python3 -m alignlab report tiny.ndjson
python3 -m alignlab train tiny.ndjson --workers 3 --epochs 2 --save model.json
python3 -m alignlab train tiny.ndjson --model model.json --workers 1
make sanitize PYTHON=python3.11
```

命令默认从标准输入接收数据，其中每个 UTF-8 JSON 记录是一条样本。字段 `id` 是唯一字串，`frames` 是有限浮点帧特征矩阵，`labels` 是正整数符号序列。可选正浮点 `weight` 默认为 1，可选字符串 `cohort` 默认为 all。空符号为 0，不可作为监督符号。内核支持空帧、空目标和相邻重复目标。无法对齐的有效样本进入诊断并排除于训练分母，不会产生梯度。模型检查点保存已完成步骤、参数和速度状态。基线跑多进程数据并行，每个子进程保持全条样本与模型副本。

ASan/UBSan 验证使用非系统签名的 Python 3.11。此机器的系统 Python 不允许动态加载 Clang 的 ASan 库。
