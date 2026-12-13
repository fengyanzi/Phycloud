# CloudSim v5 物理增强版

独立 Python 包，入口是 `python -m cloudsim_v5`。无需导入 v4。输入为 RGB uint8，默认使用正下视和平坦地表。图像左上第一个像素中心为坐标原点，向右为 x 正方向，向下为 y 正方向。长度使用米，默认 GSD 为假设值 2 m，真实项目请填写传感器 GSD。

## 运行

在项目根目录或发行压缩包解压后的根目录运行。现有 Windows 项目可将下文的 `python` 换为 `.\.venv\Scripts\python.exe`。验证环境为 Python 3.10.11、PyTorch 2.6.0+cu124、NumPy 2.2.6、Pillow 10.4.0。可用 CPU，GPU 更适合宽幅样本。

```powershell
python -m cloudsim_v5 --types cellular_cumulus veil_cumulus --labels none --audit-rays 0 --out output/v5_preview
python -m cloudsim_v5 --types cellular_cumulus veil_cumulus --labels full --audit-rays 128 --sun-azimuth 292.44580683 --sun-zenith 30.10298952 --out output/v5_reproduction
python -m cloudsim_v5 --image examples/clear --types haze fog thin mixed --labels train --out output/v5_batch
python -m unittest cloudsim_v5.test_physics -v
```

第二条命令复现 v4 / v5 对照图中的 v5 样本。相同种子在两版中对应不同云场，云量控制函数也不同。输出目录按图名和类型分组，使用新的 `--out` 可避免覆盖已有结果。目录模式按文件名派生独立种子，未指定风向时也会为每张图采样风向。若要拼接同一地理区域的多个输入块，请使用单图模式、固定种子并指定相应的 `--origin X Y`。只生成局部可用 `--crop X Y W H`，参数为像素，程序自动调整原点。独立裁剪时，地表邻近效应在切边处缺少外部地物信息，整图处理则自动保留重叠区域。

可直接指定 `haze fog thin cirrus cumulus wispy stratus floccus streets mixed`。六个混合配方是 `cellular_cumulus veil_cumulus haze_cumulus_cirrus thin_cumulus haze_stratus_cirrus wispy_thin_cirrus`。命令行将配方名直接放在 `--types` 后。Python 接口使用 `cloud_type="mixed", recipe="cellular_cumulus"`。未指定配方时按种子选取。

| 控制参数 | 默认值 | 含义 |
|---|---:|---|
| --amount | 0.5 | 0 到 1，调节供水和饱和条件，不等于覆盖率 |
| --strength | 1 | 消光系数乘数，0 时输出原图 |
| --scale | 1 | 云胞水平尺度倍率，与 GSD 独立 |
| --gsd | 2 | 地面采样距离，m/px |
| --grid / --levels | 8 / 16 | 动力网格水平间距与每个介质层的垂直格数，卷云和霾的水平网格为 1.75 倍 |
| --steps | 8 | 局地湿过程演化步数，0 可检查初始凝结场 |
| --wind / --wind-speed | 25 / 4 | 顺着图像向右方向顺时针的流向角，随流坐标系内的背景速度尺度，m/s |
| --shear | 1.5 | 单层顶底水平风速差，m/s |
| --sun-zenith / --sun-azimuth | 35 / 292 | 太阳天顶角、太阳从图像上方向顺时针的方位角，单位为度 |
| --ray-step | 0.75 | 每个积分步的投影长度上限，单位为细化网格间距 |
| --tile | 1024 | 分块边长上限，实际边长还受物理覆盖范围限制 |
| --audit-rays | 32 | 每块独立双精度积分抽查数，0 关闭 |

## 形态与渲染

`weather.py` 使用共享湿区、风向、局部竞争和多尺度湍动构造温湿初值与驱动项。三维网格上以半拉格朗日法推进水汽、凝结物和温度扰动，包含风切变、局地浮力、湍流混合、相变与潜热。密集云的薄层与云头来自同一水凝物场，湿区和局地上升强度决定逆温层附近的垂直占比。薄幕配方叠加低空积云和高层薄幕。霾使用单独的气溶胶光学厚度与垂直廓线。相变步骤在局地交换水汽与凝结物，整个开放系统不保证严格质量守恒。

`transport.py` 在求解网格下细化水凝物形态，再沿太阳方向和观测方向积分。对液态水云采用近似消光系数 3 LWC / (2 ρw reff)，卷云采用等效冰粒半径。上行和下行直射透射率使用 Beer–Lambert 定律。体散射光源使用可见度加权、双流近似和经验漫射项。邻近效应是有限支撑近似。输入 sRGB 经过线性化作为相对地表亮度，未做传感器定标。输出不能作为绝对辐亮度真值。当前版本不解完整流体动力学，不处理 DEM、非垂直观测、真实气象同化、完整多次散射或传感器光谱响应。

## 监督标签

`--labels none` 保留结果图与元数据。如需跳过额外参考文件，同时指定 `--audit-rays 0`。`train` 输出训练字段，`full` 另外保存分介质和高度标签。每块 NPZ 使用 float32，空间顺序为 HW 或 HWC，RGB 波长取 645、555、470 nm。每个块的 `xywh` 和文件名见 `scene.json`。光学厚度为无量纲量。

| 字段 | 定义 |
|---|---|
| tau / tau_sun | 550 nm 垂直光学厚度和太阳斜程光学厚度，含雾和霾 |
| t_up / t_down | RGB 上行和下行直射透射率，均不含漫射补偿 |
| t_detail | 计入前向散射近似的地表细节传递系数 |
| irradiance | 地表相对辐照度，含直射和漫射贡献 |
| path / adjacency | 介质路径辐射和地表邻近散射贡献 |
| radiance / valid | 未裁剪的线性图和所有通道未超过 1 的掩膜 |
| opacity / shadow | 1 减去 t_detail 或 irradiance 的 RGB 均值 |
| tau_cloud / tau_fog / tau_haze | 三种介质垂直光学厚度，仅 full |
| height_m / height_valid | 消光加权平均海拔（地面为 0），仅 tau > 0.01 有效，仅 full |

线性合成关系为 `radiance = clear_linear * irradiance * t_detail + adjacency + path`。读取清晰图后先做 sRGB 逆变换。不要用 t_up 替换 t_detail。真实地表恢复损失可按 `valid` 和可见性加权，避免把不可观测厚云下的纹理当作可靠证据。

`supervision.py` 另外按网格交点切分光线，用双精度二点高斯积分单独计算直射项。该计算与快速渲染共享同一消光场，检查数值积分精度，无法证明湿场、路径辐射或多次散射与真实观测一致。若有对齐的外部辐射传输结果，可将同单位、同布局的张量字典传入 `reference` 覆盖相应标签。外部标签与现有标签应使用同一物理约定。

```python
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from cloudsim_v5.transport import linear
from cloudsim_v5.supervision import load_targets, load_rays, transport_loss

root = Path("output/v5_sample/j4c7_0/cellular_cumulus")
tile = json.loads((root / "scene.json").read_text(encoding="utf-8"))["tiles"][0]
x, y, w, h = tile["xywh"]
clear = np.array(Image.open(root / "clear.png").convert("RGB"))[y:y+h, x:x+w]
j = linear(torch.from_numpy(clear).permute(2, 0, 1).float()[None] / 255.)
target = load_targets(root / tile["targets"])
rays = load_rays(root / tile["reference"])
# 仅测试梯度。训练时改成网络预测的同名 BCHW 张量。
pred = {k: (target[k] + .01).requires_grad_()
        for k in ("tau", "tau_sun", "t_up", "t_down", "irradiance", "t_detail", "path", "adjacency")}
loss, details = transport_loss(pred, target, j, rays=rays)
loss.backward()
print(loss.item(), {k: v.item() for k, v in details.items()})
```

损失对光学厚度使用 log1p 后的 L1，对透射率、辐照度、路径辐射与邻近散射使用 L1，另加线性图重建约束和可选光线抽查约束。默认权重分别为 0.5 和 0.25，属于初始设置。可只预测部分字段。使用光线监督时至少需要一个直接透射或光学厚度字段。对样本裁剪或翻转时须同步变换抽查坐标。若仅需稠密监督，省略 rays 即可。

## 运行与验证记录

两幅 2048² 样例分别抽查 512 个像素，逐块统计见输出目录的 scene.json，汇总见 audit.json。两种配方的上行 RGB 透射率平均绝对偏差均低于 0.000003，下行低于 0.00007。NumPy 复合重建与保存图最大相差 1 DN。另在 RTX 4050 Laptop 上以均匀底图、GSD 2 m、默认几何、1024 分块运行 8192² cellular_cumulus，流式读取 tau、t_up、t_down、opacity、radiance，64 块约 19.7 秒，PyTorch 峰值已分配显存约 512 MiB，不含独立光线抽查和压缩写盘。8K 场景优先使用 iter_tiles，simulate 会在主存拼全所有标签。

## 物理公式与方法背景

- [WMO 饱和水汽压与混合比公式](https://essd.copernicus.org/articles/11/23/2019/)
- [3DCLOUD 的简化动力学与统计云场方法](https://gmd.copernicus.org/articles/7/1779/2014/)
- [C3IEL 三维云场、光学属性与成像过程](https://amt.copernicus.org/articles/15/6221/2022/)

上述文献用于物理公式及方法背景，当前程序独立实现了简化方案。形态参数尚未使用真实云统计量反演或标定。


## v6 / v6.3 扩展更新

- **25 类单层物理云雾预设**：在原有基础云型之外，全面接入 `mist`（斑块薄雾）、`uniform_mist`（广域均匀薄雾）、`advection`（平流雾带）、`valley`（河谷薄雾）、`open_cell`（开放胞状云）、`waves`（宽波状起伏云）、`ribbon`（高空薄云带）、4 类公里级大尺度层积云（`stratocumulus`、`stratocumulus_sheet`、`stratocumulus_rolls`、`broken_stratocumulus`）、`altocumulus`（高积云群）、`congestus`（浓积云塔）、`cirrostratus`（卷层云幕）与 `anvil`（对流云砧）。
- **物理耦合多层配方与 Ekman 风向偏转**：新增 7 组真实多层气象配方（`morning_valley_cumulus`、`marine_advection_streets`、`marine_stratocumulus_mist`、`mist_waves_cirrus`、`frontal_system`、`convective_outflow`、`coastal_open_cell_veil`），按高度自动叠加 Ekman 风向偏转并保持自上而下的多层斜影耦合；同时支持任意非重叠升序自定义 `+` 多层组合语法：

```powershell
python -m cloudsim_v5 --types uniform_mist stratocumulus broken_stratocumulus marine_stratocumulus_mist "uniform_mist=0.65+broken_stratocumulus+cirrus=0.55" --out output/v6_nadir
```
