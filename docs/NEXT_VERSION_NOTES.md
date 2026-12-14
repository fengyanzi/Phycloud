# 新版物理仿真问题记录与迭代方向

记录日期：2026-12-13（已更新 v6.3 迭代进展）

## 1. 现状与架构演进

PhyCloud 已将原有分散的 `cloudsim_v5/`、`street3d/` 与历史 `cloudatlas/` 统一收敛为单一物理驱动栈，并清理了 v4 遗留代码与参数化二维近似模块：

- **`cloudsim_v5/`**：统一三维湿过程（平流、相变潜热、浮力、风切变）与三波段辐射传输内核，支持 25 类单层物理云雾预设、13 组物理耦合多层气象配方及任意非重叠升序 `+` 自定义多层组合，支持 8K 分块流式生成与双精度光线抽查监督。
- **`street3d/`**：基于同一 `cloudsim_v5` 内核构建未量化 float32 三维消光场与元数据驱动的离线 WebGL 2 体渲染查看器，支持任意单层/多层配方、遥感底图嵌入、横风剖面与直达路径 Beer-Lambert 一致性校验。

## 2. 已完成迭代记录

### v6.0 — 统一物理内核与三维云形态重构
1. **将多类组织先验接入三维湿过程**：`mist`、`advection`、`valley`、`open_cell`、`waves`、`ribbon` 全部改为世界坐标分块不变的三维驱动先验，支持 `+` 自定义多层组合。
2. **改进 `street3d` 三维云团形态与干净消融**：解耦 `RollWeather` 卷轴幅度（`--roll-amp`）、供水均值（`--roll-bias`）、周期位移（`--roll-shift`）和断续度（`--intermittency`），新增 `--target-fraction` 二分校准；在未量化 float32 `beta` 中引入两尺度水平支撑、宏观平整 LCL 云底与随高度收窄的 3D 夹卷稀释，消除小热泡柱状感。
3. **元数据驱动 3D 查看器与非等距网格验证**：清除着色器与前端硬编码尺寸，支持任意云型、1×–5× 垂直比例调节与遥感底图嵌入；`labels.py` 兼容任意 `dx != dz` 网格。

### v6.2–v6.3 — 广域薄雾、宽波状云、公里级大尺度层积云与物理多层耦合
1. **新增广域均匀薄雾（`uniform_mist`）**：0–140 m 连续半透明贴地薄雾，跳过会挖孔的小尺度涡旋蚀刻并加入冷青白空气光色调（天顶实测 `tau ≈ 0.24`，`P10/P90 ≈ 0.17/0.31`，无生硬晴空截断）；三维端对薄雾自动收紧量化标尺。
2. **重构真实宽波状云（`waves`）**：去除偏假、类似“拉丝棉花条”的窄正弦条带，扩大特征尺度至 `460 m`（波长约 1.4–1.9 km），改为局地云幕上的缓和厚度起伏与宽圆云枕（Stratocumulus / Altocumulus Undulatus）。
3. **大幅扩充公里级大尺度层积云家族与中高空云型**：
   - 4 类 1.2–4.5 km 真实尺度层积云：`stratocumulus`（大尺度闭胞层积云）、`stratocumulus_sheet`（广域连续层积云幕）、`stratocumulus_rolls`（大尺度层积云滚轴）、`broken_stratocumulus`（大尺度碎裂层积云块）。
   - 补充 `altocumulus`（高积云群）、`congestus`（750–1800 m 浓积云塔）、`cirrostratus`（高空卷层云幕）与 `anvil`（对流云砧）。
4. **物理耦合多层气象配方与 Ekman 风向偏转**：在 `config.py` 中引入随高度递增的 Ekman 风向偏转（`_ekman_turn`），新增 7 组真实气象耦合多层配方（`morning_valley_cumulus`、`marine_advection_streets`、`marine_stratocumulus_mist`、`mist_waves_cirrus`、`frontal_system`、`convective_outflow`、`coastal_open_cell_veil`），并同步打通 `street3d` 多层垂直网格自适配（大跨度多层自动提升至 `nz >= 48`）。

## 3. 后续可选演进方向

- 引入真实地形高程（DEM）驱动河谷雾与地形背风波定位，替代当前纯程序化河道/山谷先验。
- 针对遥感去云基准集，使用真实 Sentinel-2 / Landsat 云掩膜统计分布对各云型的 `tau` 分位数与云块尺寸谱做定量标定。

### v7.0 — 立体起伏、云缘微结构、重力波重构与多层气象扩展（2026-12-14）
1. **重构重力波状云（`waves`）与新增地形背风波（`lee_waves`）**：引入非线性非对称波峰、跨波云枕与随波峰起伏的三维云顶高度；`lee_waves` 实现弯曲杏仁状荚状波列。
2. **立体梯度均匀薄雾（`uniform_mist`、`radiation_fog`）**：扩展 `uniform_mist` 至 0–260 m，采用双尺度贴地指数衰减（近地消光约为顶部 31×，贴地透明度更低）+ 空间起伏逆温顶 + 3D 高度相位涡旋；新增 `radiation_fog` 贴地辐射雾。
3. **7 类层积云家族与三维穹顶起伏**：新增 `stratocumulus_lenticularis`、`stratocumulus_castellanus`、`stratocumulus_cumulogenitus`；全系列层积云改为空间变化 3D 云顶 `top(x, y)` 与起伏底面 `bot(x, y)`，打破完全等厚度伪影；`street3d/build.py` 新增 `_sculpt_stratocumulus` 专用三维形态雕刻器。
4. **边缘微结构雕刻与三维光影增强**：`transport.py` 扩展至 4 倍频亚网格涡旋 + 边缘选择性干空气夹卷雕刻，并升级暖日光直射与冷天光漫射双分量着色，显著提升立体感与云缘自然度。
5. **物理多层配方扩展与 `street3d` 多步长采样修复**：单层扩展至 32 类（新增 `altostratus`、`cirrocumulus` 等），多层配方扩展至 22 组；修复 `street3d/build.py` 中含 1.75× 粗网格冰云/霾层时的跨尺度世界坐标采样对齐。
### v7.1 — 三维形态真实度与体积光影重构（2026-12-14）
1. **三维云体核缘解耦与羽化边缘（`street3d/build.py`）**：将 `cloudsim_v5/transport.py` 的核缘分离机制引入三维体场构建——厚实云核（`core_mask`）仅保留大尺度平滑隆起以消除内部碎噪/泡沫块感，外缘与侧面（`edge_mask`）采用乘法羽化替代硬截断减法夹卷，并消除小云团被压扁的伪影。
2. **三维耦合半透明碎云（`_add_3d_fractus`）与有机边界衰减（`_organic_taper`）**：在主云团周围湿润夹卷晕与间隙中生成真三维半透明碎云；使用噪声扰动边界渐隐替代直线矩形框截断。
3. **三维 Perlin-Worley 细节纹理与双八度多次散射（`street3d/app.js`、`street3d/volume.glsl`）**：将 `uDetail` 由纯白噪声升级为可无缝平铺的 48³ RGBA8 三维 Worley 卷云隆起 + 平滑 fBm 纹理，着色器改为边缘门控微结构；光照线程升级为三指数近似双八度多次散射与柔和地表半影，着色器引入双叶 Henyey-Greenstein 相函数、Beer-Powder 自对比度与厚核体积法线受光起伏。
### v7.2 — 多尺度分形菜花轮廓与窄幅半透明外缘（2026-12-14）
1. **恢复平流扩散抹平的高频分形轮廓（`street3d/build.py`）**：新增 `_fractal_3d`（4 倍频三维湍流直至体素奈奎斯特尺度），对云体施加多尺度三维域扭曲与中尺度菜花团瓣隆起，消除平滑“棉花糖/喷枪块”感。
2. **窄幅半透明撕裂外缘（约 15–25% 宽度）与层次化碎云（`street3d/build.py`）**：收缩外缘门控 `rim_mask` 仅作用于窄幅半透明边缘，结合高对比度分形撕裂（`sigmoid(2.65 * fbm_rim)`）与厚核增益（`core_boost`），使明亮致密云核与细碎半透明云边清晰衔接；提高 `_add_3d_fractus` 阈值形成离散层次化伴生碎云。
3. **锐利地表投影与三倍频边缘着色（`street3d/app.js`、`street3d/volume.glsl`）**：收紧地表云影半影模糊（`r=2`, `0.72 direct + 0.28 soft`）并增强直射阴影深度；着色器升级为三倍频 `uDetail` 窄缘分形雕刻，显著拉近三维仿真与真实高分遥感云图（及二维基准）的形态拟真度。
