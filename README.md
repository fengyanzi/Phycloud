# PhyCloud v7 — 物理驱动的三维云雾仿真与遥感退化合成

PhyCloud 面向宽幅高分辨率遥感去云与三维大气辐射传输研究，以统一的三维湿过程物理内核（`cloudsim_v5/`）与元数据驱动的 WebGL 2 三维体渲染管线（`street3d/`）为核心，同时输出高保真遥感正俯视合成图像、未量化 float32 三维消光场及可验证的物理监督标签。

## v7.0 核心升级亮点

1. **重构重力波状云（`waves`）与新增地形背风波（`lee_waves`）**：采用非线性非对称波峰、跨波云枕与随波峰起伏的三维云顶高度，彻底告别模糊棉条感。
2. **三维立体梯度薄雾（`uniform_mist`、`radiation_fog`）**：贴地 0–260 m 双尺度指数垂直衰减（近地消光比顶部高约 30×，靠近地面透明度显著更低），叠加起伏逆温顶与 3D 内部微涡旋，兼具全域均匀薄雾与真实三维立体感。
3. **7 类大尺度层积云家族与三维穹顶起伏（消除等厚度）**：在 `stratocumulus`、`stratocumulus_sheet`、`stratocumulus_rolls`、`broken_stratocumulus` 基础上新增 `stratocumulus_lenticularis`（荚状起伏层积云）、`stratocumulus_castellanus`（堡状层积云）与 `stratocumulus_cumulogenitus`（积云演化层积云）；全部引入空间变化三维云顶 `top(x, y)` 与 LCL 起伏底面 `bot(x, y)`，并在 `street3d/build.py` 中新增专用 `_sculpt_stratocumulus` 雕刻器。
4. **多尺度云缘夹卷雕刻与暖日光/冷天光立体光影**：`transport.py` 在世界坐标下引入 4 倍频亚网格涡旋与边缘选择性干空气夹卷雕刻，并升级暖日光直射 + 冷天光漫射双分量色温对比，使云团边缘丝缕分明、三维自阴影层次立体（同时严格保持 Beer-Lambert 闭合与分块裁剪不变性）。
5. **32 类单层云雾 + 22 组物理多层混合配方**：新增 `lee_waves`、`radiation_fog`、`altostratus`、`cirrocumulus` 及 9 组真实气象耦合多层配方（如 `mist_broken_sc_cirrus`、`mist_sc_castellanus_ac`、`warm_front_overrunning`、`cold_front_post_sc`、`marine_inversion_double_deck` 等），并修复 `street3d` 对含卷云/霾等 1.75× 粗网格多层配方的世界坐标采样对齐。

## 快速上手

### 1. 正俯视遥感合成与物理监督（`cloudsim_v5`）

```bash
# 渲染重构波状云、立体薄雾、7 类层积云与物理多层配方
python -m cloudsim_v5 --types waves lee_waves uniform_mist stratocumulus broken_stratocumulus stratocumulus_castellanus mist_broken_sc_cirrus cold_front_post_sc --out output/v7_nadir

# 自定义升序非重叠 '+' 多层组合
python -m cloudsim_v5 --types "uniform_mist=0.72+broken_stratocumulus+cirrus=0.55" --out output/v7_custom
```

### 2. 三维体场与离线 WebGL 2 查看器（`street3d`）

```bash
python -m street3d.build --type stratocumulus_castellanus --seed 2035 --ground-image examples/clear/j4c7_0.png --out output/v7_sc_cast
python -m street3d.build --type uniform_mist --seed 2035 --ground-image examples/clear/j4c7_0.png --out output/v7_uniform_mist
python -m street3d.build --type mist_broken_sc_cirrus --seed 2035 --ground-image examples/clear/j4c7_0.png --out output/v7_mixed_3d

python -m street3d.labels --volume output/v7_sc_cast/streets.npz --elevation 38 --azimuth 335
python -m street3d.check output/v7_sc_cast --html output/v7_sc_cast/PhyCloud3D_stratocumulus_castellanus.html
```

## 回归测试

```bash
python -m unittest cloudsim_v5.test_physics -v
```
