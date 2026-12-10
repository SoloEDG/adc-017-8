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
python3 verify_resume.py        # 固定 17 种子 180 帧/29 目标/8 列、第 73 帧边界的续跑验收
make resume-verify              # 同上，先确保本机 C++ 库已构建
```

命令默认从标准输入接收数据，其中每个 UTF-8 JSON 记录是一条样本。字段 `id` 是唯一字串，`frames` 是有限浮点帧特征矩阵，`labels` 是正整数符号序列。可选正浮点 `weight` 默认为 1，可选字符串 `cohort` 默认为 all。空符号为 0，不可作为监督符号。内核支持空帧、空目标和相邻重复目标。无法对齐的有效样本进入诊断并排除于训练分母，不会产生梯度。模型检查点保存已完成步骤、参数和速度状态。基线跑多进程数据并行，每个子进程保持全条样本与模型副本。

## 长序列的分段确认与跨进程续跑

`train` 的检查点只在整步发布后写入。`alignlab.resume` 在同一条 CPU 计算链上为单条长序列增加**时间分区 +  durable 确认台账**，使后半段完成并释放帧后，替换进程仍能用剩余前段完成同一条序列和同一个更新：

- `resume-init` 创建工作区：`base-model.json` 固定步骤起始参数版本（内容指纹写入 `ticket.json`），票据同时绑定样本 id、目标标签、词表/宽度、总帧数、各分区帧哈希与优化参数、初始分区（如 `--boundary 73`）。
- 段工作进程对已完成的尾部区间（必须以总帧结尾，如 `73:180`）调用 `resume-confirm --emit ack.json` 生成确认信封；`resume-send` 把信封以内容寻址的 `acks/ack-<key-hash>.json` 发布。确认记录保存该段逐帧投影项、CTC 梯度，以及用无损 `(high, low)` 补偿对数权重对表示的左边界消息 `Q[lo-1]`。
- 发布在 `flock` 下原子完成；`ack_id` 由 `(序列, 参数版本, 目标指纹, lo, hi)` 决定。同一位置由不同进程重复发送时返回 `duplicate`，同一确认文件只折叠一次，累计量不会二次改变；同 id 不同内容直接报冲突。
- 源端在确认发布后才释放该段帧（`FramePartitionSource.release`，或物理上只保留前段的 NDJSON）；恢复时已释放区间不可读。
- 替换进程运行 `resume-run --source 只剩前段的记录`：校验票据/参数版本/目标/边界哈希后，用原生 `ctc_segment` 以前段帧和确认携带的边界消息续算；`--split 40` 可在新进程中更改前段的时间分区，边界消息经前后向扫描链式拼接，结果与单段一致。所有段的逐帧投影项按全局帧序合并后走与 `step` 相同的 `finalize_step`，因此模型、速度和报告与保留全部帧的连续训练逐项相同（验收脚本中检查点字节都一致）。
- 若中断发生在任何确认发布之前，`acks/` 为空且源仍保留全序列，`resume-run` 自动回退到整条全链重算，结果同样与连续训练一致。

典型流程（验收脚本 `verify_resume.py` 自动完成全部断言与真实子进程演练）：

```sh
python3 -m alignlab resume-init   --state-dir work/state --dataset full.ndjson \
    --seed 17 --width 8 --vocab 9 --boundary 73
python3 -m alignlab resume-confirm --state-dir work/state --dataset full.ndjson \
    --range 73:180 --producer worker-A --emit work/ack-a.json
python3 -m alignlab resume-send   --state-dir work/state --ack-file work/ack-a.json
# 源端随后释放 73:180，live 数据源只保留前 73 帧
python3 -m alignlab resume-run    --state-dir work/state --source front73.ndjson \
    --split 40 --save work/model-resumed.json --report work/report.json
```

库入口包括 `alignlab.resume.create_ticket`、`ConfirmationStore.publish`、`build_tail_ack`、`continue_pending`（不计 I/O 与进程启动的本机数值续算热路径）和 `resume_sequence`。`tests/test_resume.py` 覆盖位级一致性、发布前后中断、跨进程重复发送、改分区、版本/目标/边界失效与 5 轮中位 < 3 ms；`verify_resume.py` 输出 25 项检查和 `build/resume-verify/verification.json`。


ASan/UBSan 验证使用非系统签名的 Python 3.11。此机器的系统 Python 不允许动态加载 Clang 的 ASan 库。
