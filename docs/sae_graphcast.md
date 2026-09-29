# GraphCast 风格 SAE：独立实验

本实验复用现有天气模型、激活提取层、Adam、warmup/cosine 和 AuxK
损失，仅由新增配置启用。原有配置、缓存路径和字典保持原语义。

## 新模式的定义

- 一个样本仍然是一个时间、一个空间 token 的完整隐藏向量。
- `sample_centered_unit_norm`：沿特征维减当前向量自身均值，再除以
  中心化后的 L2 范数；分母下限为 `1e-6`。
- Decoder 原子从正态分布初始化并归一化，encoder 复制对应方向。
  新模式没有 encoder bias，共享的 `b_dec` 从零开始学习。
- 主 decoder 前向使用单位范数字典；更新后继续重归一化。
- 特征在一个 batch 中有正激活就重置计数，否则增加实际 batch
  样本数。连续未激活累计达到 `3,000,000` 个样本时判为死亡。
  AuxK 使用 batch 开始时的死亡掩码，当前 batch 计数随后更新一次。
- 验证不更新死亡计数。旧模式继续按 `dead_after_steps` 判定。

参考 GraphCast 仓库没有提供完整优化器/损失训练循环；本实验保留
MyModel 现有的损失公式和优化器，不声称逐位复现其原始训练实验。

## 执行方式

在 MyModel 项目根目录，使用 MyModel conda 环境。下面的
`/path/to/weather/training/run` 需要替换为已完成的天气模型训练目录。

```bash
python -m MyModel.interpret.cache_activations \
  --config-name=sae/sae_cache_graphcast \
  training_run_dir=/path/to/weather/training/run split=train

python -m MyModel.interpret.cache_activations \
  --config-name=sae/sae_cache_graphcast \
  training_run_dir=/path/to/weather/training/run split=val

python -m MyModel.interpret.train_sae \
  --config-name=sae/sae_train_graphcast
```

默认输出为 `data/sae/layer7_graphcast/dict_m4096_k32/sae.pt`。
`sae.n_input` 仍需与天气模型宽度对应：默认 1024，其他模型可覆盖。
`use_logger=false` 可关闭外部日志服务，`in_memory=false` 可减少 RAM
占用。不要把新实验的 `out_dir` 指向旧字典目录。

生成图谱和频谱时，显式选择新缓存目录：

```bash
python -m evaluation.sae.feature_atlas \
  cache_dir=data/sae/layer7_graphcast

python -m evaluation.sae.sae_temporal_spectrum \
  cache_dir=data/sae/layer7_graphcast
```

现有 SAE 预报命令使用 `sae.cache_dir=data/sae/layer7_graphcast` 选择
新实验，其他天气模型与预报配置仍须与提取缓存时相同。

## 缓存、推理与兼容性

缓存仍为 `[snapshot, token, feature]` 的已标准化 float16 数组，
训练读取为 float32；SAE 的 `forward/encode` 接收已标准化向量。
不要对缓存重复做训练集中心化，也不要把旧缓存当作原始激活直接
应用新公式。由于缓存量化，新模式与原始 float32 实时标准化有
微小数值误差，测试按 float16 容差验证。

新缓存还写入 `<split>_sample_mean.npy` 和
`<split>_sample_norm.npy`，形状均为 `[snapshot, token, 1]`、float32。
它们用于离线还原；metadata 的 `mean=0`、`scale=1` 只是兼容标记，
不能用于把单位范数向量还原到原始尺度。

在线预报从当前原始激活保存均值 m 和分母 r，然后执行
`raw_reconstruction = normalized_reconstruction * r + m`。
训练损失在标准化空间计算，原始均值和尺度不由 SAE 学习。

旧 checkpoint 缺少新增字段时，加载器默认使用旧结构和旧计数。
新 checkpoint 显式记录 encoder bias、decoder normalization、
样本死亡阈值和归一化模式。旧配置文件未改动。

新增代码不会将正在运行的旧训练自动切换到新方案；如果同时启动
新任务，GPU 显存、计算和主机 RAM 的竞争仍可能影响运行速度。

## 验证

```bash
python -m pytest -o addopts='' \
  tests/test_interpret_*.py tests/test_sae_*.py -q
```

覆盖默认兼容性、参考公式及梯度、死亡阈值边界、验证状态隔离、
缓存逆变换、CPU 小规模 Adam 训练、checkpoint 和下游模型加载。
完整天气模型重跑、全量缓存和长时间 SAE 训练属于实际实验阶段。
