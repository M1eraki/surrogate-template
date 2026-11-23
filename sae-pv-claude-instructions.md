# SAE 持续干预：上层 PV 输送与演变诊断——Codex 实施指令

本文可直接交给Codex。研究方法和数值规则在此固定；真实文件路径、变量名以及现有阻塞结果接口由 Codex在实际项目中检查后填入配置，不得编造。

## 1. 任务范围与科学问题

只分析已经完成的、每个预报时间步均施加 SAE 特征干预的结果。比较同一起报时刻下的 Original（未干预）与 Steered（持续干预），不新增短时干预、撤除干预，不修改 SAE 算法，不重新训练模型，不重新计算气候态。

采用一种方法：**等熵面 Ertel PV 的结构演变，以及水平 PV 平流与实际 PV 变化的对应诊断**。

要检验的问题：干预诱导或削弱的阻塞，是否伴随有组织的低 PV 空气输送、低 PV 脊发展或侵蚀，以及相协调的反气旋和西风变化？

这是一项物理一致性和输送过程诊断，不是完整 PV 收支闭合，也不预先假定水平平流是唯一或主导原因。持续 SAE 干预、跨等熵面运动、非绝热过程和数值误差均可能影响实际 PV 变化。

交付：5 个顺序执行脚本、1 个公共计算模块、配置文件、必要的解析测试、2 张主图、1 张可选核对图，以及真实数据检查报告。没有数据时交付可运行代码和明确的缺失清单，不得生成模拟预报图冒充结果。

## 2. 文件职责及执行接口

在实际项目根目录下新建：

| 文件 | 职责 | 主要输出 |
|---|---|---|
| `configs/sae_pv.yaml` | 输入映射、事件、比较组、等熵面、区域、绘图时刻 | 可复现配置 |
| `scripts/sae_pv/pv_utils.py` | 单位、球面微分、完整压力坐标 PV、等熵插值、面积权重 | 公共函数 |
| `scripts/sae_pv/01_prepare_inputs.py` | 检查并标准化现有预报数据 | `inputs_manifest.json`、各组 `normalized.nc` |
| `scripts/sae_pv/02_compute_pv.py` | 计算完整 PV 并插值到共同等熵面 | 各事件各组 `pv_isentropic.nc`、`theta_selection.json` |
| `scripts/sae_pv/03_analyze_transport.py` | 计算平流、实际变化、配对响应、固定区域统计 | `pv_transport.nc`、两张 CSV |
| `scripts/sae_pv/04_plot_results.py` | 只读取已计算结果绘图，不重新计算物理量 | 两张主图、可选核对图及图源数据 |
| `scripts/sae_pv/05_validate_results.py` | 核对单位、插值、符号、掩膜、配对、输出和图件 | `validation.json`、`validation.md` |
| `tests/test_sae_pv.py` | 解析场和数值恒等式测试 | 测试结果 |
| `outputs/sae_pv/README.md` | 运行说明、文献、指标解释和限制 | 使用说明 |

所有脚本支持 `--config configs/sae_pv.yaml` 和可选的 `--case CASE_ID`，支持 `--help`。阶段 1 另支持 `--inspect-only`；阶段 4 支持 `--transport-maps`。

执行顺序：

```bash
python scripts/sae_pv/01_prepare_inputs.py --config configs/sae_pv.yaml --inspect-only
python scripts/sae_pv/01_prepare_inputs.py --config configs/sae_pv.yaml
python scripts/sae_pv/02_compute_pv.py --config configs/sae_pv.yaml
python scripts/sae_pv/03_analyze_transport.py --config configs/sae_pv.yaml
python scripts/sae_pv/04_plot_results.py --config configs/sae_pv.yaml
python scripts/sae_pv/05_validate_results.py --config configs/sae_pv.yaml
```

使用项目已有 Python 环境，建议 NumPy、xarray、pandas、PyYAML、netCDF4 或 h5netcdf、Matplotlib、Cartopy、pytest；MetPy 可用于独立参考核对。不要新建与现有环境无关的框架。

### 2.1 配置必须包括什么

- `output_root`；每个事件的 `case_id`、`init_time`。
- 每个事件的独立 `control` 文件、一个或多个 `steered` 文件；每个干预组有唯一 `run_id`，记录实际 `variant`、`gamma` 等元数据。不同 variant 不得仅用 gamma 命名而覆盖。
- 各组源变量及坐标映射：temperature、u、v、pressure、latitude、longitude、valid_time 或 lead_time；可选 z500、blocking_mask、blocking_index、blocking_flag。
- 单位覆盖只能用于源文件缺失属性且能从现有导出代码确定单位的情况，必须记录依据。不能按数值大小猜测 Pa/hPa 或温度单位。
- `theta.mode` 为 `fixed` 或 `auto`。`fixed` 使用显式 K 值；`auto` 使用第 4.3 节的规则。默认 auto，候选为 `[315,320,325,330,335,340,345,350]` K。
- 每个事件一个预先固定的 `analysis_box`，格式 `[west,east,south,north]`。欧洲示例为 `[0,60,50,75]`，应优先沿用原分析区域；不能追着有利结果移动。
- `map_extent` 欧洲示例为 `[-80,100,25,85]`，必须检查实际数据覆盖。
- `plot_leads_hours` 默认 `[24,72,120,168]`。如果资料时效不足，列出真实可用时效并在 resolved config 中明确改动，不能把最近时刻冒充指定时刻。
- `expected_step_hours: 6`；`min_common_area_fraction: 0.8`，这是工程质量检查阈值，不是物理机制成立阈值。

将填好真实路径、选定等熵面后的配置另存为 `resolved_config.yaml`。下面所有输出位于 `output_root/CASE_ID/`，不同干预组放独立子目录。

## 3. 阶段 1：检查并标准化输入

### 3.1 首先读取现有实现

检查项目中现有的预报输出和动力诊断导出程序，例如已有的 `export_sae_dynamics_6hourly.py`、阻塞指数/掩膜结果和预报文件。读取已有 `AGENTS.md`，遵守项目约定。

特别检查是否已有各组自己的多层 T、U、V。先前若只导出了 Z、U、V，需从对应预报缓存补导出 T。**不能用 ERA5 温度配合 Steered 风场来计算 Steered PV。**

若温度或必要垂直层在现有保存结果中没有，输出缺失清单及需要修改的最小导出接口；不擅自启动昂贵的模型重跑，不用其他资料填充。不允许只靠单层 Z500、U500、V500 伪造 Ertel PV。

Original 必须来自真正未干预的预报。不要把仍包含特征清零操作的 `swap,gamma=0` 当作未干预基线。

### 3.2 标准化约定

- 核心数组统一为 `(time, pressure, latitude, longitude)`，float64。
- `temperature`：K；`u,v`：m/s；`pressure`：Pa。
- 纬度由南向北递增；压力由小到大递增（高空到近地面）。
- 经度标准化到 `[0,360)` 并排序；若存在重复 0°/360° 点，验证两列相同后仅保留一列，记录处理。
- 时间必须为实际有效时间，同时保留距起报时刻的 `lead_hours`。相邻时间须为 6 h，不跨缺口计算变化。
- 仅支持规则的一维经纬度坐标和一维压力层坐标。若是混合层、曲线网格、旋转风分量或其他格式，明确报告需转换内容；不得假装等同于规则等压面数据。
- 两组必须具有相同起报时刻、时间、压力层和经纬度坐标；标准化排序后仍不匹配则报错，不能静默 inner join 丢弃时刻或随意插值。
- 使用所有可用的、物理有效的压力层，至少三层；按实际非等距压力计算垂直导数。
- 地下层、源缺测值、非有限值保留为缺测。若源文件有地面气压，用其识别地下层，不凭空制造地面气压。

`inputs_manifest.json` 记录每组真实源路径、变量映射、单位转换、网格间距、时间/压力范围、缺测比例和原始干预元数据。分组写出标准化 NetCDF，不覆盖源文件。

本方法不需要新增气候态。已有阻塞结果只作定位和对应，不重新发明阻塞定义。

## 4. 阶段 2：PV 计算及等熵插值

### 4.1 固定常数和导数

```text
a = 6371000.0 m
Omega = 7.292115e-5 s^-1
g = 9.80665 m s^-2
Rd = 287.05 J kg^-1 K^-1
cp = 1004.0 J kg^-1 K^-1
p0 = 100000.0 Pa
kappa = Rd/cp
```

公式中的经纬度使用弧度。标量水平导数为：

```text
dF/dx|p = (1/(a*cos(phi))) * dF/dlambda|p
dF/dy|p = (1/a) * dF/dphi|p
```

球面相对涡度为：

```text
zeta_p = [dv/dlambda|p - d(u*cos(phi))/dphi|p] / (a*cos(phi))
f = 2*Omega*sin(phi)
```

优先在完整原始经纬度范围计算导数后再裁图。全球、完整 360° 的等间距经度采用周期中心差分；区域经度不使用周期连接。其他一维坐标用按真实坐标的三点、二阶精度有限差分，垂直方向可用 `numpy.gradient(F,p,axis=...,edge_order=2)`。

纬度不周期连接。屏蔽 |latitude|>=89° 的结果；区域资料最外侧一圈水平格点不用于诊断统计。缺测参与的差分模板必须输出缺测，不能跨缺测洞做差分。

### 4.2 完整压力坐标 Ertel PV

```text
theta = T * (p0/p)**kappa

q = -g * [
    (zeta_p + f) * dtheta/dp
    + du/dp * dtheta/dy|p
    - dv/dp * dtheta/dx|p
]

q_pvu = q * 1e6
```

q 的 SI 单位是 K m² kg⁻¹ s⁻¹，1 PVU=10⁻⁶ K m² kg⁻¹ s⁻¹。

必须保留三项，不得在等压面上直接删去风垂直切变相关项。本公式是静力、传统近似下的 Ertel PV，不是准地转 PV。

可选保存完整压力层 q，但主输出只需保存后续等熵面数据及检查统计，避免无必要地复制大文件。记录三项的范围用于发现单位/符号问题，不扩展为三套机制分析。

### 4.3 等熵面选择：仅依据 Original 的垂直位置

fixed 模式：按配置给定 theta0。auto 模式：对候选 theta0，先只处理同事件 Original：

1. 在每个时间和水平格点寻找 theta(p)=theta0 的有效交点。
2. 按下节规则得到 p_theta。
3. 在固定 analysis_box 内，计算所有输出时刻等权、空间面积加权的比例：交点唯一有效且 p_theta 在 15000–50000 Pa 之间。
4. 选择该比例最高的候选；分数相同时先选择距 330 K 最近的，再选择较低 theta 值。
5. 一个事件的所有干预幅度使用这一相同 theta0，全时段固定。不得根据 Steered 响应、阻塞指数或“哪张图更明显”选面。

把各候选得分、选中值、p_theta 分布写入 `theta_selection.json`。150–500 hPa 和候选范围是明确的诊断设计选择，不是普适的上对流层边界。最佳比例若低于 0.7，标记 `upper_level_applicability: limited`，不要自动宣称图件代表目标区上层过程；报告具体垂直分布供调整配置。

### 4.4 等熵面插值：明确一种实现

使用“先在压力层计算完整 q，再插值到 theta0”的路线。不能先拿某个压力层的相对涡度代入简化等熵 PV 公式。

每个柱内按原本的压力相邻顺序寻找交点；不按 theta 重排垂直层。不外推，不跨缺测层连接。

- theta0 正好命中一个源层时，使用该层值；相邻两段共享的同一个交点只计一次。
- 一个柱有多个不同交点时，标记多交点并置缺测，不任意选择、不垂直平均。
- 目标值落在一对相邻有效层 theta1、theta2 之间时，令 `w=(theta0-theta1)/(theta2-theta1)`，对 q、u、v 和 p 均使用 `F(theta0)=(1-w)*F1+w*F2`。
- theta1=theta2=theta0 的平台视为不唯一；不除以零。

输出 `pv_isentropic.nc`：

```text
维度：time, latitude, longitude
q_theta             PVU
u_theta, v_theta     m s^-1
p_theta             Pa
valid_theta         bool/int
crossing_count      int
坐标：valid time, lead_hours, latitude, longitude
属性：theta0_K、case_id、run_id、variant、gamma、公式、常数、源文件
```

保存目标面有效率、多交点比例、p_theta 分位数。不能将“低 PV”强制解释为 PV<0；北半球阻塞低 PV 脊通常仍可具有正 PV。

## 5. 阶段 3：水平输送、实际变化和配对响应

### 5.1 在同一个等熵面计算平流

对每组分别计算，q 使用 PVU：

```text
A_lambda(t) = -u_theta/(a*cos(phi)) * dq_theta/dlambda|theta
A_phi(t)    = -v_theta/a           * dq_theta/dphi|theta
A(t)        = A_lambda(t)+A_phi(t)
```

此时单位为 PVU/s。所有用于图和 CSV 的 A 乘以 86400，转换为 PVU/day。q 的空间梯度必须在插值完成的 q_theta 上计算，不能把等压面梯度直接插值后当作等熵面梯度；风也必须是同面 u_theta、v_theta。

保留经向平流分量用于核对，但不增加新的机制分解图。A<0 表示该水平平流项使当地 PV 降低，不代表非绝热地“生成”了低 PV。

### 5.2 用同一个 6 h 区间比较作用和结果

为避免瞬时平流与不同时段倾向错位，主诊断采用区间中点：

```text
dt = t[i+1]-t[i]，以秒为单位，必须为21600 s
time_mid[i] = (t[i]+t[i+1])/2

T_interval[i] = [q_theta(t[i+1])-q_theta(t[i])] / dt * 86400
A_interval[i] = 0.5*[A(t[i])+A(t[i+1])] * 86400
unexplained[i] = T_interval[i]-A_interval[i]
```

上式中 `A(t)` 指未乘 86400 的 PVU/s 值，禁止重复转换。代码内部采用清晰命名，例如 `adv_pvu_s` 与 `adv_interval_pvu_day`。

T_interval、A_interval 和 unexplained 的单位均为 PVU/day。区间任一端或所需差分邻点缺测，则该区间对应结果缺测。不能跨缺时段，不做平滑、带通或日平均后再求导。

unexplained 仅称为“未由水平平流解释的变化”。它包括跨等熵面运动、非绝热/摩擦过程、持续干预、插值和离散误差等，不命名为潜热加热项或完整方程残差，不用它单独判定预报非物理。

### 5.3 配对差值

对每个 Steered 与同事件 Original 配对：

```text
delta_q = q_steered-q_control
delta_A = A_interval_steered-A_interval_control
delta_T = T_interval_steered-T_interval_control
delta_unexplained = delta_T-delta_A
```

先分别计算 A 再相减，不能用 `-delta_v dot grad(delta_q)` 替代 delta_A。

每一幅配对地图采用相同的有效区域掩膜；缺测不能填零。报告每时次/区间共同有效面积比例。

### 5.4 固定区域统计

主统计区使用配置的固定 analysis_box，不使用随干预结果移动的核心区。

从原网格中心构造经纬度单元边界，纬度边界限制在 ±90°；面积：

```text
cell_area = a^2 * delta_lambda * [sin(phi_north)-sin(phi_south)]
mean(F) = sum(cell_area*F) / sum(cell_area)
```

每个事件建立一个主时间序列用的固定共同掩膜：analysis_box 内，Original 和该事件配置的全部 Steered 在全分析时段的 q、u、v、A 及对应区间值均有效的格点交集。对所有曲线、q 均值和区间均值使用相同格点与权重。不要逐时改变分母后仍声称是同一区域倾向。

记录该掩膜占 analysis_box 总面积的比例和有效格点数。若比例低于配置阈值，不自动缩小区域来改善图像；输出覆盖不足警告，并将相关统计标记为 limited。

输出：

- `pv_transport.nc`：每组瞬时 A、区间 A/T/unexplained、每个配对的 delta 字段、掩膜、单位和时间坐标。
- `pv_state_timeseries.csv`：case、run、valid_time、lead_hours、theta0、mean_q、mean_p_theta、共同有效面积比例；能明确匹配时附原有 BI/flag。
- `pv_interval_timeseries.csv`：case、run、time_mid、lead_mid_hours、mean_A、mean_T、mean_unexplained、配对 delta 值、面积覆盖。

附加描述性指标：区域各时段的 delta_A 与 delta_T 均值、加权空间相关、加权 RMSE。倾向近零、样本不足或空间方差为零时，相关或相对指标设为 NaN 并说明，不制造“通过机制检验”的分数或 p 值。

## 6. 阶段 4：两张主图和一张可选核对图

先生成每个事件、每个 Steered 对照配对的独立结果；不把不同季节、不同事件拼成一个有利的平均。仅绘图稀疏风箭头，计算使用全分辨率数据。

### 图 1：`pv_evolution.png` 与同名 PDF——阻塞结构如何出现或减弱

2 行×4 列，列为配置的相同 lead_hours：

- 第一行 Original；第二行对应 Steered。
- 填色：实际 q_theta，PVU，两组/全部时次共用色标。
- 箭头：实际 u_theta、v_theta，统一抽稀和箭头比例，并放风速标尺。
- 细黑线：2 PVU 等值线，仅作为 PV 结构参考，图注明确不是阻塞判据；若场中没有该等值线，正常跳过并记录。
- 粗紫线：已有阻塞空间掩膜边界，仅在确有二维掩膜且时间对应时绘制。日资料只可依据明确的日定义覆盖相应时段；不能假装有 6 h 掩膜。
- 若只有原有标量阻塞指数/flag，放到时间序列图，不凭标量凭空生成空间阻塞轮廓。
- 标出固定 analysis_box；图题注明 theta0、初始化、干预 variant/gamma；每列注明真实有效时间和时效。

PV 默认显示范围 -2 至 8 PVU，可在配置统一修改；超界使用 extend 标记并报告比例，不能截断原数据后计算。低 PV 与高 PV 使用同一可感知顺序色图；不能把 PV=0 人为设成“阻塞中心”。

主图要允许读者看出：低 PV 舌是否向北伸展、是否形成持续脊、风是否绕行，或者低 PV 脊是否被侵蚀、收缩、平移。不要预先画出代表预期机制的示意输送箭头。

### 图 2：`pv_transport_timeseries.png` 与同名 PDF——输送是否对应实际变化

每个配对一张图，共享横轴 lead_hours：

1. 面板 A：mean(q_theta)_Original 和 mean(q_theta)_Steered，单位 PVU，瞬时时间。
2. 面板 B：mean(delta_A) 和 mean(delta_T)，单位 PVU/day，放在同一纵轴，使用相同的区间中点时间；画零线。不要分别归一化，也不用双纵轴制造同步。
3. 面板 C：已有的 Original 与 Steered BI。若没有原有 BI，但有 flag，则显示两条阻塞状态时间带；两者都没有则仅输出前两个面板，明确“未接入原有阻塞诊断”。

颜色：Original 灰色、Steered 蓝色；面板 B 的 delta_A 橙色、delta_T 蓝色，线型和图例明确。原有 flag 可用浅色背景标记，但不把简单 BI 阈值替换成实际 TM 等阻塞判定。

有真实且定义清楚的形成/结束时间时才标竖线；否则不自动判读“机制先发生”。不要给单事件加虚构置信区间。

### 可选图 3：`pv_transport_maps.png` 与同名 PDF——核对空间对应

用 `--transport-maps` 启用，采用 2 行×4 列：

- 第一行 delta_A_interval。
- 第二行 delta_T_interval。
- 每列使用以配置 lead_hours 为区间结束时刻的真实 `[lead-6 h,lead]` 区间，标题完整标注起止时刻；两行严格同一时段。
- 两行统一零中心发散色标、相同范围，单位 PVU/day；范围由本图所有面板共同的绝对值第 98 百分位确定，超界 extend 标记、记录比例，不删除数据。
- 使用该区间两端 Steered q_theta 平均值的 2 PVU 细线作结构参照，另画固定 analysis_box。

此图用于判断变化在脊入口、侧翼、核心还是其他区域，而不是要求整片阻塞区都是同一符号。若是明显偶极响应，应考虑位移/变形，不能仅凭区域均值称为消散。

### 统一绘图质量

Matplotlib+Cartopy，PNG 至少 300 dpi，PDF 保留可编辑文字；图件面板等宽、地图范围和投影一致，图例不遮数据，缺测用浅灰色。不要自动下载大数据集作为运行前提；缺少本地海岸线时可先用经纬网绘制并报告。

每张图同时导出 figure source data/绘图配置。最终实际渲染后，检查面板绘图区对齐、字体、单位、风速标尺、色条、时刻及图例遮挡；记录结果，不能只凭脚本无报错就声称图件通过检查。

## 7. 阶段 5：必要验证和结果解释边界

### 7.1 必须先通过的解析测试

解析场只用于测试函数，不作为预报结果或论文图数据。

1. **静止稳定大气：**u=v=0，theta=330-alpha*(p-30000)，alpha=1e-3 K/Pa。理论 q=g*f*alpha，北半球为正；检验 PV 单位、负号及压力方向。
2. **球面涡度：**u=U0*cos(phi)、v=0，理论 zeta=2*U0*sin(phi)/a；不能把其算成零。2° 网格、避开边界和赤道后，相对 RMS 误差应小于 1%。
3. **完整 PV 的切变项：**u=S*(p-30000)、v=0，theta=330+beta*a*phi-alpha*(p-30000)。取 S=1e-3 (m/s)/Pa，beta=1e-5 K/m。理论 q=-g*[(zeta+f)*(-alpha)+S*beta]，zeta=u*tan(phi)/a。确保删掉 du/dp*dtheta/dy 后测试会失败，防止只算垂直项。
4. **等熵插值：**唯一交点、正好命中源层、同一命中层不重复计数、多交点、无交点、平台、缺测、禁止外推均有测试。
5. **平流：**常量 q 时 A=0；再用 q=q0+B*cos(phi)*sin(lambda)、u=U0、v=V0，理论 A=-(U0*B/a)*cos(lambda)+(V0*B/a)*sin(phi)*sin(lambda)，检验球面因子、周期接缝和符号。B 与 q 使用同一单位。
6. **时间与差值：**T_interval*dt/86400 严格还原 q[i+1]-q[i]；delta_A 必须等于两组 A 的差，且输入两组相同时所有 delta 为零。
7. **单位与配对：**同一数据明确标注的 hPa 与 Pa 两种输入应得相同 PV；打乱坐标排序后标准化结果一致；缺时段不能跨越；不同网格或起报时刻必须报错。

### 7.2 真实结果检查

`validation.json` 和 `validation.md` 至少包含：

- 每个源变量及单位是否明确；T/U/V 是否来自同一预报分组；是否确为未干预基线。
- PV 公式、三项范围、压力顺序、球面微分、theta0 及选择依据。
- 唯一/多交点/缺测比例，p_theta 分布和上层适用性。
- 所有组的时间和网格配对、6 h 时间间隔、共同掩膜面积和格点数。
- A、T、unexplained 和配对响应的实际单位、范围及描述统计。
- 原有阻塞指数/flag/mask 的来源和时间匹配方式；未接入项明确写缺失。
- 源数据未覆盖的地图范围、色标超界比例、图件实际可视检查结果。
- 测试实际运行结果和失败项；数据不可用时写“未运行”，不得写通过。

不要对单事件空间格点当作独立样本做显著性检验。不要设定一个通用相关阈值来自动断言“物理机制已证明”。

### 7.3 结果如何表述

支持水平输送参与发展的证据组合：

- 相比 Original，Steered 中低 PV 空气有组织地进入并扩展为目标脊；
- 相应风场具有反气旋和西风绕行结构；
- 在同一增长阶段、相关空间区域，负的水平 PV 平流作用与实际 PV 降低相对应；
- 阻塞指数/判定的改变与上述连续演变相协调。

支持水平输送参与侵蚀的证据组合：较高 PV 空气进入原低 PV 脊，正 PV 平流与实际 PV 上升对应，同时脊及反气旋减弱。单纯负 PV 平流减少只说明供给减弱；整块结构移出 analysis_box 不等于物理消散。

若 A 与实际变化不对应，应如实写：当前水平输送诊断不足以解释该演变。不能把 unexplained 强行解释为某个湿过程，也不能将不闭合自动归因于 SAE 非物理。

只允许将结论限定为“支持物理一致性，支持水平输送参与”；本方案不能证明持续干预下的完整 PV 守恒，不能证明水平输送唯一主导，不能直接推断真实大气中的干预因果关系。

## 8. 三条可直接发送给 Claude Code 的阶段命令

### 命令一：检查接口并实现 PV 计算

请按本文第 1–4 节，在当前实际项目实现上层 PV 诊断的前半部分。先读取现有项目约定、预报导出脚本和 Original/Steered 文件，填写真实配置映射；不要猜文件名和变量。实现 pv_utils.py、01_prepare_inputs.py、02_compute_pv.py，并为单位、球面涡度、完整 PV 三项、等熵插值及坐标标准化编写解析测试。严格使用本文的完整压力坐标 PV，再插值到共同等熵面。theta0 只能按 Original 的垂直位置规则选择，不能看干预响应。保留原来的持续干预实验，不重新计算气候态。优先复用已保存预报；缺 T 或垂直层时给出最小补导出方案，不混用 ERA5 字段。实际运行检查和测试；有数据时生成等熵面 NetCDF、输入清单和等熵面选择记录，没有数据时明确列出缺失，不生成伪结果。完成后报告实际实现文件、执行命令、变量来源、theta0 及 p_theta 范围。

### 命令二：实现输送与实际变化分析

基于命令一的真实输出，严格按本文第 5 节实现 03_analyze_transport.py。每组分别在同一个等熵面计算球面水平 PV 平流，再以同一个 6 h 区间的平均平流对比实际 PV 差分倾向；先独立计算两组 A 后相减。正确处理 PVU/s、PVU/day、区间中点时间及缺测。使用预先固定的区域和跨全部比较组/时次的共同有效掩膜，输出 NetCDF 和状态/区间 CSV。接入已有 BI/flag/mask，保留原定义，不能自行用一个 BI 阈值替代原阻塞判定。测试平流符号、周期边界、时间恒等式和零差值。unexplained 只叫未由水平平流解释的变化，不当作潜热加热或完整残差。实际运行后报告单位、有效覆盖、A/T 响应和缺失项，不预先保证机制成立。

### 命令三：实现绘图并完成验证

严格按本文第 6–7 节实现 04_plot_results.py 和 05_validate_results.py。默认输出 Original/Steered 的 2×4 PV+风场演变图，以及 PV/输送响应/原有阻塞结果的联合时间序列；另用 --transport-maps 输出 delta_A 与 delta_T 的配对空间核对图。对照与干预使用相同时间、地图范围、色标、箭头比例和配对掩膜。只读取前面计算的物理量，不在绘图时改公式、平滑数据或重选等熵面。没有阻塞空间掩膜时不要画伪轮廓；未接入 BI 时明确说明。输出 PNG、可编辑文字 PDF、图源数据和验证报告。运行解析测试和真实数据检查，逐张打开图核对单位、时间、色条、布局和遮挡。结合实际空间与时间对应，报告水平输送是否支持阻塞发展/侵蚀、哪些变化仍解释不了；不要把持续干预的结果写成完整自然演变机制已证实。

## 9. 文献与公式出处

1. Hoskins, B. J., McIntyre, M. E. & Robertson, A. W. (1985). *On the use and significance of isentropic potential vorticity maps*. Q. J. R. Meteorol. Soc., 111, 877–946. 一般定义为式（12），压力/等熵坐标形式为式（13）–（14），第 880–881 页。https://doi.org/10.1002/qj.49711147002
2. MetPy 官方 `potential_vorticity_baroclinic` 文档明确列出本方案使用的三项压力坐标公式，并注明来自 Bluestein (1993), Eq. 4.5.93。https://unidata.github.io/MetPy/latest/api/generated/metpy.calc.potential_vorticity_baroclinic.html
3. Steinfeld, D., Boettcher, M., Forbes, R. & Pfahl, S. (2020). *The sensitivity of atmospheric blocking to upstream latent heating – numerical experiments*. Weather Clim. Dynam., 1, 405–426. 本文提供阻塞低 PV 空气输送与上层 PV 平流诊断的研究背景；它的加热敏感性实验不属于本方案实施范围，也不能据此把本方案的 unexplained 认定为潜热。https://doi.org/10.5194/wcd-1-405-2020

配置中的候选等熵面、选面打分、区域示例、覆盖阈值、绘图时刻和色标是本方案的实施选择，不能标注成上述文献给出的普适物理判据。
