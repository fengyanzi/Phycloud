# 积云云街 · 三维场景与直射监督

在项目或交接包内打开 [CloudStreets_3D.html](../output/street3d/CloudStreets_3D.html)。推荐使用启用硬件加速的新版 Chrome 或 Edge。页面自带压缩体数据、WebGL 2 着色器和光照计算线程，可离线使用。浏览器需要支持 gzip 解压和至少 768 的三维纹理尺寸。仅查看场景无需 Python，生成器使用包内独立的 cloudsim_v5。继续开发请看 [AGENTS.md](../AGENTS.md) 与[交接手册](../docs/CloudStreets_HANDOFF.md)。

## 建议的观察顺序

先用“俯视”观察四条云街，关闭海面云影以单独看云体。切到“沿街看”检查行间空隙，再选“近看”检查云顶与碎云。在“横街看”和“云底”中检查云底平整度。左键旋转，滚轮缩放，右键或 Shift 拖动平移，双击云体聚焦。H 隐藏浮层，R 复位，F 全屏。“保存视图”导出当前画布的 PNG。

左下“剖开云层”切去靠近视点的一侧，拖动位置可沿风向扫描云体。图中横向从北到南，纵向从 480 到 1,120 m，为了看清高度放大了纵轴。悬停可查消光系数 β。云内光照和海面投影保留整层贡献。青绿至黄色对应消光增强，色标在约 0.088 m⁻¹ 饱和。用剖面浮窗读取数值，用 NPZ 做计算。

## 物理假设与边界

- 计算域为 12.288 × 9.216 km，z 为海面以上 480–1,120 m，网格间距均为 16 m。+x 朝东、顺风，+y 朝北。8 m/s 为背景风速，垂直切变的速度差设为 3 m/s。默认种子 2035。
- 假定边界层顶约 1.12 km，横向卷轴间距 2.304 km，二者之比约 2.06。卷轴上升带通过湿度和抬升驱动给定，沿街起伏会打断连续云带。半拉格朗日输运、水汽饱和调整、浮力反馈和液水消光计算来自随附的 v5 模块。细小热泡的垂直伸展受邻近 300 m 范围内的云水代理量约束，卷吸和位移用相关随机场近似。分块流体计算包含相邻区域，形态修正使用全局坐标。
- 这是一份静态理想化样例。条带约束、额外的云缘稀释和高度修正带有经验性，后处理没有保持严格水量守恒。间距峰反映了输入约束。样例没有从照片反演几何，也没有解完整的大涡模拟方程。
- 查看器采用平方根编码的 8 位三维纹理和前向体积积分。海面为程序化背景。逐层累积太阳方向与竖直方向的遮蔽，再用经验散射源项近似亮部和阴影。“云缘微结构”只在显示阶段加细节，进入剖切或伪彩色时会禁用。显示包含色调映射，不能用截图替代定量辐亮度或训练标签。尚未用实测辐射或多次散射求解器做外部校准。

## 训练数据与复现

`output/street3d/streets.npz` 中的 beta 为 float32 [z,y,x]，单位 m⁻¹，首层中心高 488 m，纵向从低到高。原点取西南角，水平中心位置为 (i+0.5) × 16 m。默认场景中，垂直光学厚度大于 0.5 的格点占 15.69%，全域平均光学厚度约 1.000。压缩显示数据按层求和后，相对未量化数据的光学厚度平均绝对误差为 0.00117。

`output/street3d/direct_labels.npz` 中的六张图为 float32 [y,x]，行号向北增加。按北朝上的惯例显示时请上下翻转。两份文件都有 JSON 字符串 metadata，可用 json.loads(str(f["metadata"])) 读取。

| 字段 | 定义 |
| --- | --- |
| tau、tau_sun | 垂直和从海面沿太阳方向的无量纲光学厚度 |
| t_up、t_down | 对应直射透射率 exp(−τ)，取值在 [0,1]，不含漫射 |
| cloud_base_m、cloud_top_m | β 大于 0.001 m⁻¹ 的最低与最高体素外边界高度，晴空为 NaN |

标签在未量化的 beta 上沿各层中心积分，太阳斜程采用双线性插值，域外按晴空处理。太阳高度角默认 38°，方位角从正北顺时针计为 335°。页面上的参数更改只影响预览。可在解压根目录运行以下命令，第一条只需 NumPy，第二、三条还需 PyTorch。

```powershell
python -m street3d.labels --elevation 38 --azimuth 335 --out output/recheck/direct_labels.npz
python -m street3d.check --labels output/recheck/direct_labels.npz
python -m street3d.build --from-npz output/street3d/streets.npz --out output/repacked
python -m street3d.build --seed 2036 --amount 0.50 --out output/seed2036
python -m street3d.labels --volume output/seed2036/streets.npz
```

生成器优先使用 CUDA，也可添加 `--device cpu`。用 `--no-roll` 可关闭此场景新增的卷轴调制，底层 v5 的云街各向异性仍在。可用 `--data-only` 跳过网页。更换种子后要重新生成对应的标签。labels.py 内置空域、均匀层、天顶方向、孤立体素投影方向与透射率一致性检查。示例的 exp(−τ) 最大数值残差小于 5×10⁻⁸，这仅检验数值关系，不代表物理真实性误差。

## 方法参考

- [NASA Earth Observatory · Cloud Streets Trace Cold Coastal Winds](https://science.nasa.gov/earth/earth-observatory/cloud-streets-trace-cold-coastal-winds-87524/) 描述海面上空沿风排列的云街与上升气流。
- [Journal of the Atmospheric Sciences · Estimating the Orientation and Spacing of Midlatitude Linear Convective Boundary Layer Features](https://journals.ametsoc.org/view/journals/atsc/69/1/jas-d-11-070.1.xml) 讨论条带间距、方向与边界层结构。
- [GPU Gems · Volume Rendering Techniques](https://developer.nvidia.com/gpugems/gpugems/part-vi-beyond-triangles/chapter-39-volume-rendering-techniques) 介绍三维体纹理采样和光学合成。


## v6 扩展更新

- **多云型与多层三维构建**：`street3d.build` 支持全部 25 类单层预设（含 `uniform_mist`、4 类大尺度层积云 `stratocumulus`/`stratocumulus_sheet`/`stratocumulus_rolls`/`broken_stratocumulus`、`congestus`、宽波状云 `waves` 等）、13 组物理耦合多层配方（如 `marine_advection_streets`、`marine_stratocumulus_mist`）及 `+` 自定义组合；大跨度多层场景自动扩展垂直层数，贴地薄雾自动收紧量化标尺以保留细微消光梯度；支持 `--ground-image` 嵌入遥感底图。
- **形态重构与解耦消融**：云底采用平整微起伏 LCL 过渡，结合两尺度水平支撑与随高度收窄的 3D 夹卷稀释，改善小热泡柱状感；卷轴先验拆分为独立参数 `--roll-amp`、`--roll-bias`、`--roll-shift`、`--intermittency`，并支持 `--target-fraction` 自动对齐覆盖率做干净消融。
- **元数据驱动查看器**：`volume.glsl`、`app.js` 与 `viewer.html` 全面改为从 `scene` 元数据读取域尺寸、留边与高度刻度，并新增 1×–5× 垂直比例滑块以便观察近地薄雾结构。`labels.py` 自检已兼容任意 `dx != dz` 网格。

```powershell
python -m street3d.build --type open_cell --seed 2035 --ground-image examples/clear/j4c7_0.png --out output/v6_open_cell
python -m street3d.build --type streets --no-roll --target-fraction 0.17 --seed 2035 --out output/v6_noroll
```
