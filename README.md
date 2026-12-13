# PhyCloud v6 — 物理驱动的三维云雾仿真与遥感退化合成

PhyCloud 面向宽幅高分辨率遥感去云与三维大气辐射传输研究，以统一的三维湿过程物理内核（`cloudsim_v5/`）与元数据驱动的 WebGL 2 三维体渲染管线（`street3d/`）为核心，同时输出高保真遥感正俯视合成图像、未量化 float32 三维消光场及可验证的物理监督标签。

## 目录结构

```text
Phycloud/
├── README.md                      项目总说明
├── AGENTS.md                      开发与交接规范
├── requirements.txt               PyTorch 以外的 Python 依赖
├── cloudsim_v5/                   三维湿过程物理内核与正俯视辐射传输
│   ├── config.py                  云雾参数、16 类单层预设、6 类混合配方及 '+' 多层组合解析
│   ├── weather.py                 世界坐标分块不变的半拉格朗日三维湿过程演化
│   ├── transport.py               亚网格细化、三波段辐射传输、双流闭合与邻近散射
│   ├── supervision.py             双精度光线抽查与物理一致性训练损失
│   └── test_physics.py            核心物理与梯度单元测试
├── street3d/                      多云型三维体构建、直射标签与离线 WebGL 2 查看器
│   ├── build.py                   解耦云街驱动、LCL 平底与收束云塔三维形态、多云型构建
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

支持全部基础云型（`haze`、`fog`、`thin`、`cirrus`、`cumulus`、`wispy`、`stratus`、`floccus`、`streets`）、扩展组织先验（`mist`、`advection`、`valley`、`open_cell`、`waves`、`ribbon`）、6 组内置多层配方（如 `cellular_cumulus`、`veil_cumulus`、`haze_cumulus_cirrus`）以及任意非重叠升序 `+` 自定义组合：

```powershell
# 单图多云型 + 自定义多层组合
python -m cloudsim_v5 --types mist advection valley open_cell waves "mist=0.65+open_cell+cirrus=0.55" --out output/v6_nadir

# 批量目录合成并输出训练监督标签
python -m cloudsim_v5 --image examples/clear --types cellular_cumulus open_cell streets --labels train --out output/v6_batch
```

详细参数、监督字段定义与 8K 分块流式接口见 [cloudsim_v5/README.md](cloudsim_v5/README.md)。

### 2. 多云型三维体场与离线 WebGL 2 查看器（`street3d`）

支持任意预设或 `+` 多层配方，自动按物理高度配置网格，可选嵌入真实遥感底图并在浏览器内切换海面/底图、调节太阳角、垂直比例（1×–5×）与横风消光剖面：

```powershell
# 生成积云云街与开放胞状云三维场景（嵌入海岸遥感底图）
python -m street3d.build --type streets --seed 2035 --ground-image examples/clear/j4c7_0.png --out output/v6_streets
python -m street3d.build --type open_cell --seed 2035 --ground-image examples/clear/j4c7_0.png --out output/v6_open_cell
python -m street3d.build --type valley --seed 2035 --ground-image examples/clear/j4c7_0.png --out output/v6_valley

# 解耦卷轴先验并自动对齐覆盖率做干净消融
python -m street3d.build --type streets --no-roll --target-fraction 0.17 --seed 2035 --out output/v6_noroll_matched

# 计算未量化直射标签并校验一致性
python -m street3d.labels --volume output/v6_streets/streets.npz --elevation 38 --azimuth 335
python -m street3d.check output/v6_streets
```

详细操作与标签约定见 [street3d/README.md](street3d/README.md)。

## 回归测试

```powershell
python -m unittest cloudsim_v5.test_physics -v
```
