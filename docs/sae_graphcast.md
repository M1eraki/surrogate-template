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


## 严格 GraphCast 模式

严格模式使用独立配置和目录，不会读取或覆盖上面的旧实验：

~~~text
模式                                    缓存内容        dtype                         训练打乱
sample_centered_unit_norm               已标准化激活    float16                       全局 token
sample_centered_unit_norm_online        原始模型激活    train/val float16, test float32  逐时刻、时刻内
~~~

sample_centered_unit_norm_online 在 SAE forward 内依次执行逐向量减均值、
除中心化 L2 范数、减共享 b_dec、线性 encoder、ReLU、TopK。缓存阶段不做
这些变换，也不生成 *_sample_mean.npy 或 *_sample_norm.npy。每个时刻
512 个 token 先在时刻内打乱，再分成四个 batch size 128 的 batch；任何
训练 batch 都不会混合两个时刻。

严格缓存的存储精度由 cache_dtype 按 split 设置。train 与 val 存
float16 以减半训练读取量，写盘时拒绝超出 float16 范围或非有限的值；
test 存 float32，测试集评估的输入不经量化。读取时一律转为 float32。
一次运行在同一进程内依次写出 splits 中的 train、val、test，并原地覆盖
已有缓存：每个 split 先删除其 *_meta.npz 再重写数组，中断时该 split
缺少元数据，训练会拒绝使用。

严格训练配置固定 precision=bf16-mixed：前向与损失在 bfloat16 autocast
下计算，参数、梯度与 Adam 状态为 float32，TopK 选择、训练中的验证和
sae_best.pt 的选择均为 float32。in_memory=true 可把 float16 训练缓存
一次读入内存（约 60 GiB）。

严格缓存的 train、val、test 用以下命令一次生成：

~~~bash
CONFIG_NAME=sae/sae_cache_graphcast_strict \
CUDA_DEVICES=0 \
SESSION_NAME=sae-cache-graphcast-strict \
bash scripts/run_cache_activations_tmux.sh \
  training_run_dir=data/models/det_train_001
~~~

单个 (m, k) 组合保留 Adam、AuxK、warmup/cosine 和 W&B logger：

~~~bash
CONFIG_NAME=sae/sae_train_graphcast_strict \
CUDA_DEVICES=0 \
SESSION_NAME=sae-strict-m4096-k64 \
bash scripts/run_train_sae_tmux.sh \
  sae.n_dict=4096 sae.k=64
~~~

多个 (m, k) 组合可在一个 tmux 会话中顺序训练。use_logger=true 是
继承的默认值，因此每个组合都会写入 W&B；exp_name 含有对应的 m 和 k：

~~~bash
CONFIG_NAME=sae/sae_train_graphcast_strict \
CACHE_DIR=data/sae/layer7_graphcast_strict \
SWEEP_M="2048 4096 8192" \
SWEEP_K="16 32 64" \
CUDA_DEVICES=0 \
SESSION_NAME=sae-strict-sweep \
bash scripts/run_sae_sweep_tmux.sh
~~~

严格配置固定 batch_size=128、total_steps=50000、
warmup_steps=5000、dead_after_samples=3000000、precision=bf16-mixed，
并关闭 encoder bias。输出目录为
data/sae/layer7_graphcast_strict/dict_m<m>_k<k>。旧 layer7_graphcast
缓存存的是已标准化向量，不能复用。

训练期间每次验证后都会比较 val/recon_loss。若该值有限且严格低于此前
最佳值，则立即覆盖保存 sae_best.pt；训练全部完成后仍保存最终步模型为
sae.pt。两个 checkpoint 都记录 best_step 和 best_val_recon_loss。
Sweep 仍以 sae.pt 是否存在判断一个组合是否完整完成，因此只有
sae_best.pt 的中断任务不会被误判为完成。

## 特征修改（feature modification）

复现 MacMillan & Ouellette (2025, arXiv:2512.24440) 3.1 节：在每次前向中
把第 f 个特征按 `1+γ` 缩放，并保留 SAE 重建误差，

~~~text
h_mod = D(α̃) + (h − D(α)),   α̃_f = (1+γ) α_f
~~~

由于解码与逆标准化都是仿射的，实现等价于
`h + γ·α_f·d_f·r`（严格模式，r 为逐向量中心化范数），因此 γ=0 时
逐位等于原模型，特征未激活的 token 不受影响。入口为
`sae.mode=modify sae.feature_index=<f> sae.gamma=<γ>`；
`sae_insitu_by_step.csv` 额外记录每步被修改的 token 数。

热浪个例（2020-07-05 起报，默认特征 1838，7 个 γ 档依次运行）：

~~~bash
nohup scripts/run_feature_modification_sweep.sh \
  > logs/feature_modification_sweep.log 2>&1 &
python -m evaluation.sae.feature_modification_heatwave
~~~

默认起报区间 2020-07-03 00 至 07-06 18 恰为 det_forecast_001 的一个
16 起报 batch，分析脚本先检查 γ=0 与 det_forecast_001 逐位一致
（`gamma0_check.csv`），再输出区域 T2m 曲线、响应-γ 曲线和差值图。

## 验证

```bash
python -m pytest -o addopts='' \
  tests/test_interpret_*.py tests/test_sae_*.py -q
```

覆盖默认兼容性、参考公式及梯度、死亡阈值边界、验证状态隔离、
缓存逆变换、CPU 小规模 Adam 训练、checkpoint 和下游模型加载。
完整天气模型重跑、全量缓存和长时间 SAE 训练属于实际实验阶段。
