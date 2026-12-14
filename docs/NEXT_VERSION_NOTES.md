## v8.1 (True 3D Volumetric Cauliflower Geometry, Zero Vertical Curtains & Expanded Cloud Regimes)

- **`street3d/ref_morph.py` — True 3D Support-Coupled Volumetric Sculpture**:
  - Replaced v8.0's straight vertical extrusion + hard column normalization (which created vertical curtain/pillar sidewalls on low-angle 3D views) with multi-scale horizontal support-coupled tower heights (`sup_sm`, `sup_md`, `sup_lg`): isolated fragments remain shallow and plump (`12–24%` depth), broad shoulders form rounded cumulus mounds, and only wide dense updraft cores rise into stepped hemispherical cauliflower turrets (`congestus`).
  - Added 3D height-varying multi-octave curl displacement (`_noise3d_multi`) and quadratic dome level-set contraction (`dome_mask`) so cloud flanks taper smoothly inward with altitude from a flat-ish LCL base to rounded cauliflower domes — eliminating both vertical curtains and flat rectangular slab artifacts.
  - Replaced hard per-column `tau_2d / col_sum` renormalization with soft-clamped optical-depth calibration (`soft_floor = max(0.18, 0.06 * tau_ref)`, `col_gain <= 3.2`) plus bounded global `mean_tau` scaling (`<= 1.85`), preserving soft feathered edges and authentic 3D overhangs.
  - Expanded `REF_MORPH_KINDS` to 13 cloud regimes, adding wave-band globular `altocumulus` and fine-rippled `cirrocumulus` alongside `cumulus`, `congestus`, `broken_stratocumulus`, `stratocumulus`, `stratus`, `stratocumulus_castellanus`, `stratocumulus_cumulogenitus`, `wispy`, `floccus`, `thin`, and `cirrus`.
- **`street3d/viewer.html`**: Updated HUD badge to `v8.1`.

## v8.0 (Macroscopic Morphology, Spatial Distribution & Density Aligned to `cloudsim_reference`)

- **Reference-Aligned 3D Morphology Engine (`street3d/ref_morph.py`, `street3d/build.py`)**: Ported `cloudsim_reference/cloudsim/fields.py`'s macroscopic morphology architecture directly into `street3d` for `cumulus`, `congestus`, `broken_stratocumulus`, `stratocumulus`, `stratus`, `stratocumulus_castellanus`, `stratocumulus_cumulogenitus`, `wispy`, `floccus`, `thin`, and `cirrus`:
  - Flat-topped mesoscale cluster pedestal (`0.42 * tanh(1.6 * macro_carved) - 0.75 * clamp(-macro_carved - 0.10, 0)`) carving clear-sky corridors without flooding cluster interiors into giant slabs;
  - 4-scale Fourier power-law puff hierarchy (`p1 + p2 + billow_lg + billow_md`) + boundary/saddle fractal cotton tearing (`edge_tear`) + 2-stage strain-limited diffeomorphic `warp` (`MAX_STRAIN = 0.6`);
  - Quantile-calibrated coverage & two-component continuous skirt-to-core optical depth profile (`0.28 * skirt + 0.72 * deep_body * ridge_mod`);
  - True 3D volumetric extrusion via `_convective_relative_height` + `_competing_caps_2d` domes + 3D internal billow modulation and upper-level wind shear, preserving exact column optical depth `sum_z(beta) * dz == tau_2d`.
- **Photometric & Semi-Transparency Alignment (`street3d/volume.glsl`, `street3d/app.js`)**: Decoupled two-stream `visExt` from 3D `reliefW`, calibrated neutral cotton-white crowns (`bodyLuma = (cloudAmb + 0.74 * litTerm) * (0.94 + 0.10 * sun.z)`) with sculpted pearl-grey leeward folds, `micro_tint`, and crisp `f = 0.18` / `r = 2` ground shadows.

## v7.5 (Aligned to `cloudsim_reference`)

- **Two-Stream Semi-Transparency Decoupled from 3D Relief (`street3d/volume.glsl`)**: Decoupled visual extinction `visExt = mix(0.18, 0.78, smoothstep(0.003, 0.032, beta))` from 3D dome relief weight `reliefW = 1 - exp(-beta * 125)`, matching `cloudsim_reference` two-stream translucent skirts (`0 < tau < 8.5`) and opaque updraft cores (`tau > 8.5`).
- **Clean Cotton Lighting & Micro-Tint (`street3d/volume.glsl`)**: Replaced dark blue shadow bounce with neutral pearl-grey multiple-scattering ambient (`cloudAmb = (0.22 + 0.12 * skyVis) * ao`), strong central-difference macro slope shading (`[0.42, 1.30]`), two-scale directional sun-derivative micro-billow relief, short-range up-sun turret screening (`screenShade`), `cloudsim_reference` warm-crest / pearl-fold `micro_tint`, and `knee = 0.85` soft-clip roll-off.
- **Competing-Caps Cauliflower Domes (`street3d/build.py`)**: Ported `_competing_caps_2d` (overlapping convective domes with U-shaped inter-puff notches from `cloudsim_reference/cloudsim/fields.py`) into `_sculpt_convective` and `_sculpt_stratocumulus` while preserving float32 `beta` and Beer-Lambert invariants.
- **Crisp Reference-Aligned Ground Shadows (`street3d/app.js`, `street3d/volume.glsl`)**: Aligned ground irradiance to `f * sky + (1 - f) * sun * t_down` (`f = 0.18`, `sky = (0.88, 0.96, 1.08)`) with crisp `r = 2` penumbra (`0.78 * direct + 0.22 * soft`).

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
### v7.3 — 精细梯度噪声微结构与 Delta-Eddington 半透明物理对齐（2026-12-14）
1. **Delta-Eddington 前向散射相似性透射率（`street3d/volume.glsl`、`street3d/app.js`）**：修正三维体渲染中薄云直接使用各向同性 $\exp(-\tau)$ 导致 $\tau \in [0.2, 2.5]$ 区域过早变实、半透明感偏弱的物理偏差；引入随密度平滑过渡的相似性有效消光 `visExt = mix(0.36, 0.82, coreSolid)`，使半透明薄纱与云缘透射曲线与二维参考仿真（`cloudsim_v5/transport.py`）一致，同时保持厚云核完全实心明亮；同步柔化薄云边缘 Beer-Powder 衰减（`0.24 -> 0.10`）、加入薄缘天光提亮与相似性双指数地表阴影。
2. **64³ C2 梯度 Perlin-Worley 纹理与四倍频去相关微结构（`street3d/app.js`、`street3d/volume.glsl`）**：将 `uDetail` 从 48³ 值噪声升级为 64³ 五次平滑 3D 梯度 Perlin + 双倍频 Worley + 独立去相关双通道卷曲扰动纹理，消除值噪声网格块感与通道复用条纹；着色器升级为四倍频高频微丝采样（最高 `wp * 8.10`，覆盖 ~20 m 细丝）与自适应空域跳过/云内细步长步进，修复厚核体积法线计算中将已调制 `signal` 与未调制 `uField` 相减导致的斜向颗粒噪点（改为未调制场中心差分宏观法线）。
3. **无体素颗粒感的柔和羽化与流场扭曲碎云（`street3d/build.py`）**：将三维体场 `_fractal_3d` 截止波长提高至 `1.65 * ds` 以消除体素奈奎斯特尺度粗颗粒（将 20–40 m 细微丝缕交由 64³ GPU 细节纹理平滑呈现）；放宽并柔化边缘羽化门控与 `_add_3d_fractus` 微分同胚流场扭曲及软阈值，使云核细腻绵密、外缘与伴生碎云呈现丝滑半透明过渡。
### v7.4 — 强化三维立体起伏、菜花微泡自阴影与快饱和半透明解耦（2026-12-14）
1. **快饱和 Delta-Eddington 半透明解耦（`street3d/volume.glsl`）**：将核心致密权重从 `1 - exp(-beta * 42)` 提升至 `1 - exp(-beta * 145)`，使仅在真正稀薄的外缘与碎云（$\beta < 0.006$）呈现丝滑半透明，而中等厚度积云塔与云核迅速饱和为致密立体云体，彻底消除 v7.3 中段云体发虚、立体感变平的问题。
2. **三维立体光影与定向微泡自阴影重构（`street3d/volume.glsl`、`street3d/build.py`）**：恢复云顶菜花穹顶起伏与厚核团瓣对比（`dome_warp` 提升至 `46 m` / `40 m`）；着色器在未调制中心差分宏观法线（`slopeMod` 扩展至 `[0.58, 1.24]`）基础上，新增沿太阳方向采样的 `uDetail` Worley 定向微泡导数自阴影（`microRelief`）与缝隙环境光遮蔽（`ao`），显著增强暖白受光顶与冷蓝灰背光侧的立体对比。
3. **平衡地表云影高度感（`street3d/app.js`、`street3d/volume.glsl`）**：调整地表云影环境光为 `0.24`、半影扩散 `r=3`（`0.64 direct + 0.36 soft`），兼顾逼真柔边与强烈的三维悬浮高度感。
