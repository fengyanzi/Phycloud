# 三维积云云街开发交接

更新于 2026-12-13　｜　复现种子 2035　｜　主入口 `street3d/`　｜　公共物理代码 `cloudsim_v5/`

**下一轮优先解决云形。** 先让云街在俯视下自然断续，让小碎云与大云头的厚度有层次，再检查太阳方向、云影与透射率是否一致。用户希望参考已有素材的风格，不需要重建某张照片。现有结果是可旋转的静态体场，研究目标是面向宽幅遥感去云的可控合成。单幅效果图的观感和辐射监督的可信度要分别评估。

## 1. 先跑通一份已有样例

在含 `AGENTS.md` 的目录打开 [离线场景](../output/street3d/CloudStreets_3D.html)。如果文档预览器拦截脚本，解压后用本地 Chrome 或 Edge 打开。点击“俯视”看条带，“横街看”看云头和云底，“剖开云层”读消光剖面。按 H 隐藏面板，按 R 恢复默认。更多操作见[查看器说明](../street3d/README.md)。

下面的命令都在项目根目录执行。原工作区是 `D:\AIcode\cloudsim_windows`。有现成虚拟环境时，用 `.\.venv\Scripts\python.exe` 代替 `python`。解压到其他机器后，路径均相对于解压根目录。仅浏览网页无需 Python。

| 场景 | 本次验证环境 | 入口 |
|---|---|---|
| 读数据、重算直射标签、检查配对 | Python 3.10.11、NumPy 2.2.6 | `street3d.labels`、`street3d.check` |
| 生成三维云体或重打包网页 | 上述环境加 PyTorch 2.6.0+cu124，支持 CPU 路径 | `street3d.build` |
| v5 遥感 RGB 命令行 | 再加 Pillow 10.4.0 | `cloudsim_v5` |
| 可选浏览器回归 | 单独的 Python 3.11 环境、Playwright 1.57.0、本机 Chrome，需 WebGL 2 | `street3d.check_viewer` |

已有基线的检查只读文件，正常完成后输出 JSON。它会重算六张标签，核对元数据、单位对应的网格尺寸、浮点类型、消光范围和透射率关系，解码网页检查所嵌入的量化体数据。默认使用 `output/street3d/` 下的三个文件。检查不导入 PyTorch。

```powershell
python -m street3d.check
python -m unittest cloudsim_v5.test_physics -v
```

第二条检查共享的 v5 物理模块，包括均匀层、相变、太阳角、分块、独立光线积分与梯度。两条都通过仍不能证明与真实观测一致。若希望重建环境，先装与设备匹配的 PyTorch，再安装 NumPy 和 Pillow。原项目的 `requirements.txt` 不包含 PyTorch。

## 2. 按改动范围选择最短路径

下列命令使用不同实验目录。保留 `output/street3d/` 中的初始样例，可以随时退回相同的云体做对照。更换实验名后请同步改动后续命令中的路径。

**只改镜头、界面、着色器或网页光照**，直接复用原始体数据，避免云形变化干扰判断。

```powershell
python -m street3d.build --from-npz output/street3d/streets.npz --out output/relight
python -m street3d.check --html output/relight/CloudStreets_3D.html
```

此模式只写 HTML。随命令传入的 `--seed`、`--amount`、`--no-roll` 不会重新生成云场。修改模板后要重新打包。只通过 `check` 不能证明新着色器能编译，需在浏览器里复查。

**改云形、湿过程或形态参数**，完整生成体数据、场景和对应标签。首轮保留默认种子，后续在其他种子上比较。

```powershell
python -m street3d.build --seed 2035 --amount 0.50 --out output/exp01
python -m street3d.labels --volume output/exp01/streets.npz --elevation 38 --azimuth 335
python -m street3d.check output/exp01
```

`build` 默认优先 CUDA，可传 `--device cpu`。只做数值实验时用 `--data-only`，检查时配 `--no-html`。同目录重跑会改写同名文件，`build` 不会自动更新已有直射标签。

**固定云形，只变太阳位置**，给新标签单独命名。可在浏览器里手动设相同角度查看光影。

```powershell
python -m street3d.labels --volume output/street3d/streets.npz --elevation 25 --azimuth 90 --out output/solar/e25_a90.npz
python -m street3d.check --labels output/solar/e25_a90.npz --no-html
```

**网页回归**可在单独装有 Playwright 的环境运行，下列命令使用本机 Chrome。若浏览器未被识别，传 `--browser` 和浏览器可执行程序路径。去掉 `--out` 可只检查。指定输出时选择尚不存在的目录。

```powershell
python -m street3d.check_viewer output/street3d/CloudStreets_3D.html --out output/view_check_01
```

脚本验证六个相机、旋转缩放、剖切、伪彩色、海面云影、云缘开关、太阳角、消光倍率、复位、PNG 导出和窄屏布局，检测页面报错与 HTTP 请求。比较依据是同一次运行中帧是否按预期变化。不要用跨设备 JPEG 字节完全相等作为验收条件。

## 3. 代码从哪里改

| 现象或目标 | 文件与位置 | 如何判断改动是否落在正确处 |
|---|---|---|
| 云街太直、间距过齐、街间碎云偏多 | [build.py](../street3d/build.py) 的 `RollWeather.drivers` | 控制卷轴相位、弯曲、上升带宽及水汽强度。先对比俯视的 τ，避免把阴影误判为云街 |
| 热泡像细柱、云底散乱、云头缺少层次 | 同文件的 `generate`、`eddies` | 看 `support/reach`、随高度位移、稀释及底部渐变。固定多个 x 剖面比较小云和主云体 |
| 修改温湿驱动、风切变、相变、凝结水到消光的转换 | [weather.py](../cloudsim_v5/weather.py) 的 `Weather.drivers`、`evolve`、`adjust`、`volume` | 这里也影响其他 v5 云型。改公共代码后跑全部单元测试 |
| 改太阳投影、直射标签、云高阈值 | [labels.py](../street3d/labels.py) 的 `trace_sun`、`targets`、`verify` 与 [check.py](../street3d/check.py) | 用天顶、45° 均匀层、孤立体素和晴空检验方向、单位及边界 |
| 海面投影截断或光照随相机漂移 | [app.js](../street3d/app.js) 的 `lightWorker`、`installLight` 与 [volume.glsl](../street3d/volume.glsl) 的 `sea`、`main` | 改相机应只变观察路径。低太阳高度角下检查云影是否突然齐边 |
| 界面或剖切读数异常 | [viewer.html](../street3d/viewer.html) 与 `app.js` 的 `preset`、`plot`、`toggleCut` | 超出量程的颜色会饱和。用浮点场复核剖面位置和轴向 |
| 需要遥感底图、线性 RGB 重建和网络损失 | [v5 说明](../cloudsim_v5/README.md)、[transport.py](../cloudsim_v5/transport.py)、[supervision.py](../cloudsim_v5/supervision.py) | `python -m cloudsim_v5 --types streets` 会走 v5 自己的场景流程，不能复现本例的 `RollWeather` 云体 |

**完整工作区与精简包的区别。** 完整工作区中的根 README、`cloudsim/`、`run_demo.py` 和旧的批量脚本主要服务 v4。三维链路仅复用 v5 独立模块。交接包排除了旧版代码、虚拟环境、历史实验缓存和临时脚本。原始交付包仍可作为历史快照，后续编辑以本次目录中的源文件为准。

## 4. 从体数据到监督量

计算范围为 12.288 × 9.216 km，高度 480–1,120 m，网格间距均为 16 m。假定背景风沿 +x，速度 8 m/s，层顶与层底的水平风速差为 3 m/s。十步湿过程用于形成一个静态场。水汽、温度、凝结物和浮力是计算中间量，目前保存的是经位移、稀释与边界渐变处理后的消光系数。不能据此声称求解了完整的大涡模拟或满足全域水量守恒。

| 数据 | 约定 | 典型误用 |
|---|---|---|
| [streets.npz](../output/street3d/streets.npz) | `beta[z,y,x]` 为 float32，形状 40 × 576 × 768，单位 m⁻¹，参考波长 550 nm | 把最底层误当云顶，或将数组按 x、y、z 三轴直接读取 |
| [direct_labels.npz](../output/street3d/direct_labels.npz) | 六张 float32 二维图均为 576 × 768，索引顺序 [y,x]。两份 NPZ 都有 JSON 字符串 `metadata` | 用网页截图替代标签，或直接传给需要完整 RGB 监督字典的 `load_targets` |
| `tau` 与 `tau_sun` | 无量纲。前者按 Δz 逐层累加 β，后者从海面沿太阳方向，在层中心做双线性插值，并计入斜程。域外按晴空处理 | 把非均匀云的太阳光学厚度近似为每个像素的垂直厚度除以太阳高度角正弦 |
| `t_up` 与 `t_down` | 分别等于 exp(−τ) 和 exp(−τ_sun)，这里只包含直射 | 把它们当作含漫射照明、邻近散射和路径辐射的 RGB 系数 |
| `cloud_base_m` 与 `cloud_top_m` | 取 β 大于 0.001 m⁻¹ 的首末体素外边界，晴空为 NaN。两者之差包括夹在中间的空隙 | 对含 NaN 的全图直接求平均，或把包络厚度当作逐层有云厚度之和 |

云街数组的西南角是水平坐标起点。体素中心按 `((i+0.5)dx, (j+0.5)dx, 480+(k+0.5)dz)` 解释。x 向东，y 向北，z 向上，首层中心为 488 m。GLSL 使用水平居中、单位 km 的坐标。遥感图像采用向下递增的行号，北朝上显示时用 `tau[::-1, :]` 或 `beta[:, ::-1, :]`。接入 Torch 时可用 `.copy()` 消除负步长。对齐实际影像还需确认 GSD、像元中心与地理原点。

太阳方位从正北顺时针计算，高度角 38° 对应天顶角 52°。默认方位 335° 时太阳在西北，云影投向东南。若重设标签角度，读取标签元数据顶层的 `elevation_deg` 与 `azimuth_deg`，内嵌 `cfg` 仍记录生成时的设定。页面滑块只改预览，不回写 NPZ。

```python
import json
from pathlib import Path
import numpy as np

p = Path("output/street3d")
with np.load(p / "streets.npz", allow_pickle=False) as v:
    beta = v["beta"]
    meta = json.loads(str(v["metadata"]))
with np.load(p / "direct_labels.npz", allow_pickle=False) as d:
    tau = beta.sum(axis=0, dtype=np.float64) * meta["dz"]
    np.testing.assert_allclose(d["tau"], tau, rtol=2e-6, atol=1e-7)
    print((tau > 0.5).mean(), np.nanmedian(d["cloud_top_m"] - d["cloud_base_m"]))
```

**监督边界。** 查看器把 β 平方根量化成 8 位纹理。视线积分用了消光衰减，云内亮暗使用经验散射项。云缘微结构只改变显示采样，阴影和离线标签仍来自基础场。剖切或伪彩色会关闭这部分细节。定量比较时先关掉它，保持消光倍率为 1。严格的多次散射、传感器响应和真实观测校准尚未完成。需要训练 RGB 模型时，先明确地表输入和透射、路径辐射、邻近项如何从同一份 β 计算，避免将两套独立生成的场按相同种子硬配对。

## 5. 已复现的对照实验

本机同一 CUDA 环境重建默认场景后，浮点体数组最大绝对差为 0，原始 NPZ 和 HTML 的 SHA-256 各自与对应基线相同。以下是种子 2035 的单场景诊断，详见[机器可读记录](street3d/baseline.json)。这些结果用于发现回归，不是今后必须拟合的真实观测指标。

| 量 | 默认驱动，amount 0.50 | 关闭新增驱动，amount 0.50 | 关闭新增驱动，amount 0 |
|---|---:|---:|---:|
| τ > 0.5 的面积比例 | 15.69% | 34.00% | 22.27% |
| 全域平均 τ | 0.9996 | 2.7314 | 1.3961 |
| 横风主波长 | 2.304 km | 4.608 km | 4.608 km |
| 目标频点功率占比 | 55.30% | 4.46% | 4.60% |
| 有效列包络厚度 P10 / P50 / P90 | 32 / 208 / 448 m | 48 / 256 / 496 m | 32 / 224 / 464 m |

| 默认云街 | 关闭新增卷轴驱动，其他输入相同 |
|---|---|
| ![默认场景俯视](street3d/roll_top.jpg) | ![对照场景俯视](street3d/no_roll_top.jpg) |

横风谱先沿 x 求 τ 均值，再沿 y 做实数 FFT，排除直流项。目标频点功率占比为第 4 频点幅值平方占所有非零频点幅值平方之和的比例。2,304 m 间距是显式先验，峰值与设定吻合只能说明条带组织生效。4,608 m 是该对照场景的谱峰，不代表有两条清晰云街。默认场景的透射率公式最大残差约 4.66×10⁻⁸，显示量化导致的垂直 τ 平均绝对误差约 0.00117，两个数衡量的是不同的数值误差。

```powershell
python -m street3d.build --seed 2035 --amount 0.50 --no-roll --out output/no_roll
python -m street3d.labels --volume output/no_roll/streets.npz
python -m street3d.check output/no_roll
```

把 `--amount` 换成 0，三条命令的目录都换成 `output/no_roll_zero` 即可复现第三列。这里有两个重要限制。第一，`--no-roll` 只把驱动切回 `Weather`，底层 `streets` 的风向相关项和后处理 `yy` 中依赖 `SPACING` 的正弦位移仍在。第二，`amount` 会影响饱和条件，无法直接指定覆盖率。同种子下即使减到 0，对照组的覆盖率仍高于当前默认组。因此不能仅凭两张图把所有差异都归因于卷轴组织。

## 6. 下一轮建议

| 顺序 | 可独立完成的任务 | 交付和检查 |
|---|---|---|
| 1　先把形态对照做干净 | 将上升带空间起伏、供水均值、周期位移分开控制。记录每个开关实际影响的项，先对齐两组云量，再逐项消融 | 固定 2035 调试，至少另选两个种子复查。保留同角度俯视、近景、侧视和 x 剖面，报告覆盖率、平均 τ、云厚分位数与横风谱。可从 25% 左右的共同覆盖区间试起，先核实是否可达 |
| 2　提高云团发育感 | 如果小云仍像竖柱，检查局部支持量到高度的映射。如果边缘只在近看时有细节，关掉显示微结构检查 β 中的卷吸和断裂 | 分大小云团比较云底起伏、云顶高度和沿风断续长度。参考相近分辨率的真实影像，先说明样本来源和尺度 |
| 3　加强辐射监督 | 在未量化体场上增加独立斜程积分对照，再考虑对齐实测或高精度散射参考。记录地表反射、观测方向和光谱假设 | 变换太阳角后垂直 τ 与上行直射保持不变，太阳路径和投影方向应变。分别报告直射、漫射与 RGB 的验证范围 |
| 4　扩展网格和场景 | 先把域尺寸、相机边界、投影留边和剖面量程统一从元数据计算，再改变分辨率 | 当前 GLSL 的 `low/high`、JS 每侧 240 格与 GLSL 3.84 km 的留边、滑块上限 767、默认剖面 540 和高度刻度相互关联。标签测试中孤立体素位移假定 dx = dz。尺寸变化后复测最低太阳高度角、两端剖面和拼接边界 |

接手者可以直接从以下任务开始。

> 先运行基线检查，保留现有输出。在独立实验目录将卷轴起伏、均值和周期位移拆开，做覆盖率相近的形态对照。固定相机、太阳角和微结构开关，记录不同种子结果。说明哪些变化来自三维消光场，哪些只影响预览，哪些辐射项仍需外部验证。提交改动文件、复现命令、对照图、指标和失败案例。

已有资料的出处见[场景说明中的方法参考](../street3d/README.md)和 [v5 文档](../cloudsim_v5/README.md)。本次交接图均来自场景实际渲染。先前上传的 WebP 未能读取，未用于逐图拟合或验证。
