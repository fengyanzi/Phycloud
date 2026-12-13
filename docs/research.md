# 遥感影像云雾合成调研笔记

本文件是 `cloudsim/` 重新实现的设计依据，记录主要云雾类型的外观特征、成像物理和已有方法，以及它们在代码中的对应位置。

## 1. 旧实现为什么"假"

旧实现见 `legacy/generate_cloud_xt.py` 和 SatelliteCloudGenerator，存在以下问题：

| 现象 | 原因 |
|---|---|
| 云是灰白色的平滑团块，像磨砂玻璃 | 720×720 的 Perlin 掩膜裁小块后放大 20~50 倍，没有任何高分辨率结构 |
| 云不够"白"，厚云处发灰 | 在 sRGB（gamma）空间做 `I(1-α) + α` 线性混合，而且 α 上限约 0.85 |
| 没有体积感 | 云顶没有受光面和背光面，没有自阴影 |
| 没有云影 | 未开启 shadow；开启后也只是把同一掩膜反相，并不按太阳方向偏移 |
| 薄云下地面细节与透明度不协调 | alpha 混合只做"淡化"，缺少前向散射引起的模糊和对比度损失 |
| 雾、薄云、厚云外观相同 | 只有一个参数 α，没有光谱差异（霾偏蓝、云近中性） |

PGCS（Xu et al., TGRS 2025）也指出，纯 Perlin 噪声 + alpha 混合属于"computer generation"类方法，生成的云分布不符合真实统计规律，而且忽略了光谱特性。

## 2. 主要云雾类型及其在高分辨率影像中的外观

本项目的影像为亚米级航拍/卫星影像。一张 2048 像素的子图大约覆盖 0.6–2 km，这一尺度决定了云看起来是什么样子。

| 类型 | 高度 | 光学厚度 τ（550 nm） | 外观特征 | 对应预设 |
|---|---|---|---|---|
| 霾 / 气溶胶 | 边界层（< 2 km） | 0.2–1.5 | 全幅、低频、均匀的"发白/发蓝"薄纱，对比度和饱和度下降；波长越短衰减越强（Ångström 指数约 1–1.5） | `haze` |
| 雾 / 低层轻雾 | 贴地 | 0.5–3 | 和霾类似，但颜色近中性（白灰），可有缓慢的块状起伏 | `haze`（fogginess→1） |
| 薄云（薄层云 / 高层云） | 2–6 km | 1–6 | 半透明的大片云层，边缘柔和，地面纹理依稀可见但被柔化，有淡淡的云影 | `thin` |
| 卷云（卷云 / 卷层云） | 8–12 km | 0.3–3 | 冰晶云，纤维状、被风切变拉长的条纹（fibratus），条纹成束并缓慢弯曲；云影偏移很远且极淡 | `cirrus` |
| 积云（淡积云） | 0.6–2 km | 10–80 | 亮白、边界清楚的独立云团，顶部有花椰菜状凸起，受光面亮、背光面灰；云影按太阳方位明显偏移，呈蓝灰色 | `cumulus` |
| 层积云 | 0.5–2 km | 5–30 | 大片几乎连续的云盖，内部呈团块状，云隙处地面受光，云下大面积处于阴影中 | `stratus` |
| 混合 | — | — | 真实场景常见：边界层霾 + 低云 + 高空卷云 | `mixed` |

## 3. 统计结构：云不是普通噪声

- **幂律谱**：云的光学厚度（以及它的对数）的一维功率谱大约服从 \(k^{-5/3}\)，适用范围从米级一直到外尺度（几十到上百千米），超过外尺度后谱变平（Cahalan et al. 1994；Davis et al. 1996；3DCLOUD, Szczap et al. 2014）。
  因此本实现用傅里叶滤波白噪声，振幅取 \((k^2 + k_0^2)^{-(\beta+1)/4}\)（`cloudsim/noise.py`），而不是固定若干倍频程的 Perlin 噪声。
- **对数正态分布**：bounded cascade 等模型和实测的液水路径都呈对数正态分布，所以云内的 τ 起伏用 `exp(σ·n)` 建模。
- **辐射平滑**（Marshak et al. 1995）：在厚云内部，多次散射会把反射辐射场在约 100–300 m 以下的尺度上抹平。对亚米级影像来说，这相当于几百个像素，所以真实的高分辨率云图是"大形体柔和、边缘有细节"，而不是满屏的细碎斑点。
  实现时用归一化卷积，只在云内部平滑，不把云边界向外扩散（`render._radiative_smooth`）。
- **边缘**：积云边缘由湍流夹卷形成分形结构。实现方法是在阈值化之前给形状场叠加细尺度湍流（`edge_noise`），云体从边缘向内按 `1 - exp(-d/w)` 增厚。
- **卷云纤维**：纤维由风切变拉伸形成。实现方法是用强各向异性的纹理，再按一个缓慢变化的方向场混合 7 个不同方向的纹理，让纤维成束并弯曲（`fields._curved_fibres`）。
- **避免折叠**：domain warp 的位移场局部应变必须小于 1，否则会产生蕾丝状伪影。实现中自动把应变限制在 0.6 以内（`fields._displacement`）。

## 4. 成像物理（`cloudsim/render.py`）

所有计算都在线性反射率空间进行（先做 sRGB 逆变换），按 R/G/B（645/555/470 nm）三个通道分别计算。

1. **云层光学性质**（双流近似，保守散射）
   - 反射率：\(R = \dfrac{(1-g)\tau}{2\mu_0 + (1-g)\tau}\)，其中水云 \(g≈0.85\)，冰云 \(g≈0.75\)
   - 总透过率：\(T = 1 - R\)
   - 保持地面细节"清晰"的部分采用 δ 缩放后的直射透过：\(t_{sharp} = e^{-(1-g^2)\tau}\)
   - 其余的漫射透过 \(T - t_{sharp}\) 让地面以模糊的形式到达传感器：近处是前向散射晕，远处是大尺度平均
2. **大气层顶信号**（参考 RTFormer 中简化的辐射传输方程 \(\rho_{TOA} = \rho_a + (T_a + t_a)\rho_s(T_a^* + t_a^*)\)）
   \(L = \rho_c \cdot E_{cloud} + L_{below} \cdot t_{sharp} + \mathrm{blur}(L_{below}) \cdot (T - t_{sharp})\)，
   并考虑地表与云底之间的多次反射 \(1/(1 - R\bar\rho_s)\)。
3. **云影**：把同一层云沿太阳方向平移 \(H\tan\theta_0\) 后，衰减地面直射辐照（直射用 δ 缩放透过，漫射部分做大尺度模糊），再加上半影模糊。天空漫射光（占 15–30%，偏蓝）不被遮挡，所以阴影呈蓝灰色而不是全黑。
4. **云体光照**：云顶高度场 \(h ∝ \sqrt{\tau}\)，再叠加花椰菜状凸起，然后计算 Lambert 着色和沿太阳方向步进的自阴影。背光面由天空光和周围云壁的反射光照亮（`cloud_ambient`）。
5. **霾/雾**：Koschmieder 模型 \(L t + A(1-t)\)，其中 \(t = e^{-\tau_\lambda}\)，\(\tau_\lambda = \tau_{550}(\lambda/0.55)^{-\alpha}\)；并包含邻近效应模糊。霾位于云层之下（边界层），所以积云顶部始终是清晰的。
6. **层序**：地面辐照（含云影）→ 边界层霾 → 低云 → 高云（卷云）。
7. **传感器**：高光软饱和（模拟真实影像中云顶接近饱和）、sRGB 编码、少量与信号相关的噪声（0.5–1.5 DN）。

## 5. 已有方法对照

| 方法 | 思路 | 优点 | 局限 |
|---|---|---|---|
| Perlin + alpha（Enomoto 2017；SatelliteCloudGenerator, Czerkawski 2023） | 噪声掩膜做 alpha 混合，可选云色、通道偏移、云下模糊、阴影 | 简单、可控、无限样本 | 外观偏"假"，缺少物理和光谱依据 |
| 透射率估计（Pan 2020） | 用暗通道从真实云图估计透射率，反向合成 | 云形状真实 | 过度平滑，依赖真实云图 |
| 云自减（Xu 2023） | 从海面云图提取云分量 | 真实 | 偏蓝、数量受限 |
| PGCS（Xu et al., TGRS 2025） | StyleGAN 学习卷云波段的空间分布，再按物理规律拟合各波段 | 空间形态真实，光谱准确 | 需要 Landsat 卷云波段数据和 GAN 训练；主要针对薄云 |
| RTFormer / RTCR（2025） | MODTRAN 模拟各波段 R/T，用真实卷云波段作为空间先验，云高 + 太阳角投影云影 | 物理最严谨 | 需要 RTM 和真实云先验，仅支持多光谱 |
| **本实现** | 统计云场（幂律谱、对数正态、辐射平滑）+ 双流辐射合成 + 几何投影云影 + 云顶光照 | 无需外部数据，6 类云型参数可控，GPU 上每张 2048 图约 50 ms | 云形态仍是统计模型，并非学习得到；RGB 三通道近似光谱 |

## 6. 参考文献

- Czerkawski M. et al. *SatelliteCloudGenerator: Controllable Cloud and Shadow Synthesis for Multi-Spectral Optical Satellite Images*. Remote Sensing 15(17):4138, 2023.
- Xu L., Li H., Shen H. et al. *PGCS: Physical Law embedded Generative Cloud Synthesis in Remote Sensing Images*. IEEE TGRS, 2025. <https://arxiv.org/abs/2410.16955>
- *RTFormer: radiative transfer model-coupled transformer for cloud removal in optical remote sensing imagery*. GIScience & Remote Sensing, 2025. <https://doi.org/10.1080/15481603.2025.2584294>
- Szczap F. et al. *A flexible three-dimensional stratocumulus, cumulus and cirrus cloud generator (3DCLOUD)*. GMD 7, 2014.
- Venema V. et al. *Surrogate cloud fields generated with the IAAFT algorithm*. GRL, 2006.
- Cahalan R. et al. *Independent pixel and Monte Carlo estimates of stratocumulus albedo*. JAS, 1994.
- Marshak A. et al. *Radiative smoothing in fractal clouds*. JGR 100, 1995.
- Makarau A. et al. *Cirrus removal in multispectral data without 1.38 µm spectral data*. ISPRS Annals III-7, 2016.
- Sen2Cor L2A ATBD（卷云/阴影检测，B10 1.375 µm 波段）。
