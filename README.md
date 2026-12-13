# PhyCloud v6 — 物理驱动的三维云雾仿真与遥感退化合成

PhyCloud 面向宽幅高分辨率遥感去云与三维大气辐射传输研究，以统一的三维湿过程物理内核（`cloudsim_v5/`）与元数据驱动的 WebGL 2 三维体渲染管线（`street3d/`）为核心，同时输出高保真遥感正俯视合成图像、未量化 float32 三维消光场及可验证的物理监督标签。

## 目录结构

```text
Phycloud/
├── README.md                      项目总说明
├── AGENTS.md                      开发与交接规范
├── requirements.txt               PyTorch 以外的 Python 依赖
├── cloudsim_v5/                   三维湿过程物理内核与正俯视辐射传输
│   ├── config.py                  云雾参数、25 类单层预设、13 类物理多层配方及 '+' 组合解析
│   ├── weather.py                 世界坐标分块不变的半拉格朗日三维湿过程演化
│   ├── transport.py               亚网格细化、三波段辐射传输、双流闭合与邻近散射
│   ├── supervision.py             双精度光线抽查与物理一致性训练损失
│   └── test_physics.py            核心物理与梯度单元测试
├── street3d/                      多云型三维体构建、直射标签与离线 WebGL 2 查看器
│   ├── build.py                   解耦云街驱动、LCL 平底与收束云塔三维形态、多云型/多层构建
│   ├── labels.py                  未量化 float32 直射光学厚度与云高标签
│   ├── check.py                   体场、直射标签与 HTML 量化一致性校验
│   ├── check_viewer.py            可选 Playwright 浏览器回归测试
│   └── viewer.html / app.js / volume.glsl   元数据驱动的离线 3D 体积查看器
├── docs/
│   ├── NEXT_VERSION_NOTES.md      版本迭代记录与下一轮待办
│   ├── CloudStreets_HANDOFF.md    三维云街实验交接手册
│   └── street3d/                  基线对比记录
└── examples/clear/                2048×2048 清晰遥感参考底图
```

## 环境安装

推荐 Python 3.10–3.12。先按本机显卡安装对应版本的 PyTorch（CPU 或 CUDA 均可，宽幅图与高分辨率 3D 推荐 CUDA），再安装其余依赖：

```powershell
# 示例：CUDA 12.4
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

## 快速上手

### 1. 正俯视遥感合成与物理监督（`cloudsim_v5`）

支持全部 25 类单层物理云雾预设与 13 组内置多层气象配方（内置随高度递增的 Ekman 风向偏转与自上而下的多层斜影耦合），以及任意非重叠升序 `+` 自定义组合：

- **近地雾/霾层**：`haze`、`fog`、`mist`（斑块薄雾）、`uniform_mist`（广域均匀薄雾）、`advection`（平流雾带）、`valley`（河谷薄雾）
- **低空积云与大尺度层积云**：`cumulus`、`congestus`（浓积云塔）、`streets`、`cellular`、`open_cell`、`stratus`、`stratocumulus`（大尺度闭胞层积云）、`stratocumulus_sheet`（广域连续层积云幕）、`stratocumulus_rolls`（大尺度层积云滚轴）、`broken_stratocumulus`（大尺度碎裂层积云块）、`wispy`、`floccus`
- **中高空波状与冰晶云**：`waves`（宽波状起伏云）、`altocumulus`（高积云群）、`thin`、`veil`、`ribbon`、`cirrus`、`cirrostratus`（卷层云幕）、`anvil`（对流云砧）
- **物理耦合多层配方**：`morning_valley_cumulus`、`marine_advection_streets`、`marine_stratocumulus_mist`、`mist_waves_cirrus`、`frontal_system`、`convective_outflow`、`coastal_open_cell_veil` 及原有 6 组基础配方

```powershell
# 单图大尺度层积云、全域薄雾与物理多层配方
python -m cloudsim_v5 --types uniform_mist stratocumulus stratocumulus_sheet stratocumulus_rolls broken_stratocumulus marine_stratocumulus_mist frontal_system --out output/v6_nadir

# 自定义非重叠多层 '+' 组合
python -m cloudsim_v5 --types "uniform_mist=0.65+broken_stratocumulus+cirrus=0.55" --out output/v6_custom

# 批量目录合成并输出训练监督标签
python -m cloudsim_v5 --image examples/clear --types broken_stratocumulus marine_advection_streets convective_outflow --labels train --out output/v6_batch
```

详细参数、监督字段定义与 8K 分块流式接口见 [cloudsim_v5/README.md](cloudsim_v5/README.md)。

### 2. 多云型三维体场与离线 WebGL 2 查看器（`street3d`）

支持任意单层预设、内置多层配方或 `+` 自定义多层组合，自动按物理高度配置网格，可选嵌入真实遥感底图并在浏览器内切换海面/底图、调节太阳角、垂直比例（1×–5×）与横风消光剖面：

```powershell
# 生成大尺度层积云、双层海雾+云街与广域薄雾三维场景
python -m street3d.build --type stratocumulus --seed 2035 --ground-image examples/clear/j4c7_0.png --out output/v6_sc
python -m street3d.build --type broken_stratocumulus --seed 2035 --ground-image examples/clear/j4c7_0.png --out output/v6_broken_sc
python -m street3d.build --type marine_advection_streets --seed 2035 --ground-image examples/clear/j4c7_0.png --out output/v6_marine_streets
python -m street3d.build --type uniform_mist --seed 2035 --ground-image examples/clear/j4c7_0.png --out output/v6_uniform_mist

# 解耦卷轴先验并自动对齐覆盖率做干净消融
python -m street3d.build --type streets --no-roll --target-fraction 0.17 --seed 2035 --out output/v6_noroll_matched

# 计算未量化直射标签并校验一致性
python -m street3d.labels --volume output/v6_sc/streets.npz --elevation 38 --azimuth 335
python -m street3d.check output/v6_sc
```

详细操作与标签约定见 [street3d/README.md](street3d/README.md)。

## 回归测试

```powershell
python -m unittest cloudsim_v5.test_physics -v
```
