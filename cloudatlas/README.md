# 云雾图谱 · CloudAtlas

默认生成 4 组共 20 个正俯视场景，使用同一幅海岸底图、同一组太阳角度和相同的空间尺度。场景的整体形态、边缘与雾层浓淡在体场中生成。可见光视图、直射监督和三维浏览都来自同一组逐高度消光系数。该模块适合做遥感图像退化实验、检查空间组织、生成监督样例，尚未用真实消光观测或高精度辐射传输结果定标。

## 从哪里看

直接打开单独提供的 `CloudAtlas.html`。首页是正俯视图谱，选中图块进入详情，左右方向键切换，Esc 返回。滚轮缩放，放大后拖动画面。三维视图可旋转和调整倾角，默认垂直比例 1 倍。雾厚只有几十至几百米，想看清近地结构时可手动放大高度。单独的 `CloudAtlas_20.jpg` 适合快速选型。

源码包中 `examples/nadir/` 是 20 张 1024 × 1024 的无损正俯视图，`examples/labels_sample/` 是对应的直射监督抽样，`examples/scenes/` 保存逐层参数和统计量。`examples/clear/j4c7_0.png` 来自原 v5 项目。图像以正方形区域映射到 10.24 km × 10.24 km，每像素 10 m 是实验设定，未核验原始影像的定位或比例尺。

## 运行和合并

在解压后含 `cloudatlas` 与 `street3d` 的目录中执行。已在 Python 3.12、NumPy 2.3.5、SciPy 1.17.0 下运行。默认单进程，只用 CPU。首次运行推荐先试三个类型。

```powershell
python -m pip install -r requirements.txt
python -m cloudatlas --types mist cellular_cumulus veil_cumulus --size 512 --out output/quick
python -m cloudatlas --size 1024 --workers 2 --seed 2035 --labels --out output/atlas2035
python -m cloudatlas.check output/atlas2035
python -m unittest cloudatlas.test_atlas -v
```

每次指定新的输出目录。首条生成命令会得到 `output/quick/CloudAtlas.html` 和分场景文件。完整运行附带浮点监督时需预留约 1 GB 磁盘。三维体文件只在指定 `--volumes` 时生成，体积更大。内存紧张时使用单进程与 512 网格。只需要 PNG 和数值结果时加 `--no-viewer`。已有完整预览缓存时可用 `python -m cloudatlas --rebuild-viewer --out output/quick` 单独重建页面。压缩包内的图像样本不含该缓存。

合并到已经调整过的 CloudStreets 工程时，只复制整个 `cloudatlas/` 目录，保留原工程的 `street3d/labels.py`、`cloudsim_v5/` 和 `street3d/morph/`。依赖接口为 `trace_sun(beta, meta, elevation, azimuth)`。独立运行时使用包内随附的原版 `street3d/labels.py`。本模块沿用 v5 场景命名与配方思路，形态和可见光部分采用独立 NumPy 实现，无 v4 或 PyTorch 依赖。

## 选择形态

| 组别 | 可传给 --types 的预设，按图谱从左到右排列 |
|---|---|
| 近地雾霾 | `mist` 斑块薄雾、`fog` 贴地雾海、`advection` 平流雾带、`valley` 河谷薄雾、`haze` 区域性霾 |
| 积云与胞状云 | `cumulus` 散积云、`floccus` 絮状积云、`streets` 积云云街、`cellular_cumulus` 密集胞状积云、`open_cell` 开放胞状云 |
| 云幕与云带 | `thin` 薄幕云、`stratus` 破碎层云、`cirrus` 羽状卷云、`wispy` 丝缕碎云、`waves` 波状云列 |
| 多层混合 | `veil_cumulus`、`thin_cumulus`、`haze_cumulus_cirrus`、`haze_stratus_cirrus`、`wispy_thin_cirrus` |

薄雾由大尺度湿区、风向羽流与微弱细丝共同控制，软阈值使低浓度过渡连续。霾以范围更广的背景光学厚度梯度为主。河谷采用理想化主谷与支谷，未读取红河 DEM，海岸底图只用来展示遮挡。积云以成组热泡控制尺度，弯曲的湿区和邻近云头形成关联，云缘混合宽度受局部湿度和细丝影响。密集胞状云采用同一层内的相邻云头，开放胞状云把凝结集中到胞壁。丝缕、卷云和波状云分别通过变向的各向异性场、曲线拉伸和具有局部相位差的波峰生成。

## 换图、调参和自定义混合

```powershell
python -m cloudatlas --image "D:\data\clear.png" --types mist advection valley --strength 0.72 --edge 1.1 --seed 82 --out output/land
python -m cloudatlas --types "mist=0.7+streets+cirrus=0.45" "valley=0.6+floccus" --size 384 --labels --volumes --out output/mixed
```

自定义配方按高度从低到高用加号连接 2 至 5 个基本层，等号后的数为消光载荷倍率，省略时为 1，可取大于 0 且不超过 3 的数。允许的名字和高度见 `fields.GEOMETRY`，例如密集胞状基本层写成 `cellular`，薄云带写成 `ribbon`。高度区间重叠会报错。调整同一配方的倍率时保持噪声种子不变，各预设使用不同的随机子序列。

| 参数 | 含义 |
|---|---|
| `--image` | 读取 RGB 图，按 EXIF 纠正方向，中心裁方再缩放。多光谱、地理配准或非方形原幅需另行适配。 |
| `--width` 与 `--size` | 物理边长 2000 至 45000 m，方形网格边长 64 至 3072。改变网格会影响最小可分辨结构。 |
| `--strength` | 所有层消光倍率，0 至 5。0 可验证清晰图复原。 |
| `--edge` | 边缘混合程度，0 至 1.5，默认 0.8。增加会拓宽部分过渡带，也可能填充细缝。 |
| `--wind` | 主方向角，东为 0°，逆时针增加。各高度层还会附加方向偏移。 |
| `--elevation` 与 `--azimuth` | 太阳高度角 10° 至 90°，默认 48°。方位角自北顺时针，默认 308°。 |

网页更换底图仅在正俯视详情中生效。页面在线性颜色空间里用新旧底图差乘地表贡献系数来更新预览。JPEG 压缩、过曝裁切和 8 位权重会带来近似误差。生成训练样本时请直接传 `--image`。三维视图按高度排列降采样切片，在画布上合成，使用原始地表和预计算光源。它可以展示层间间距和视差，不能当作任意方向的定量辐射解。

## 监督、轴向与可复现性

`--labels` 写出每个场景的 `labels.npz`，以 float32 保存。`--volumes` 额外导出 `volume.npz` 的 `beta_0`、`beta_1` 等，单位 m⁻¹，维序为 `[z,y,x]`。层号从低到高。高度网格中心为 `base + (k + 0.5) × dz`。读取层参数用同目录的 `scene.json`。物理数组 y 从南向北递增，图像行从北到南排列。完整标签与 PNG 对齐须对 y 轴翻转一次。

- `tau` 为垂直光学厚度，`tau_sun` 为从地面到太阳方向的光学厚度。`t_up = exp(-tau)` 与 `t_down = exp(-tau_sun)` 只监督直射路径。各层沿路径累加，太阳方向由原工程的中点斜程积分和双线性插值计算。水平边界以外按无云处理，低太阳角或高层云下的阴影会被截断。
- `base_m`、`top_m` 为消光超过 0.0001 m⁻¹ 的最低与最高体素边界，无有效体素时取 NaN。多层场景两者之间可能有晴空，差值不等于实际云厚。
- `t_detail` 是渲染所用的有效透过系数，`irradiance` 是地表直接与间接照明的近似倍率，`path` 为线性 RGB 的散射贡献。有效参数含经验补偿，不能用 `t_up` 直接替代。可见光部分没有闭合的多次散射、地物反射方向性、气溶胶谱和传感器响应建模。
- 压缩包中的 `examples/labels_sample/*.npz` 已经朝北对齐，取完整标签翻转后的 `[2::4, 2::4]`，即 256 × 256 个离散格点。四个直射量均保存为 float32。抽样值未做块平均，对应 PNG 同样下标。可运行 `python -m cloudatlas.check output/atlas2035 --sample-dir output/samples` 复现。

```python
import numpy as np
from PIL import Image
from cloudatlas.transfer import linear, display
root = "output/atlas2035"
a = np.load(root + "/mist/labels.npz")
clear = np.asarray(Image.open(root + "/clear.png").convert("RGB"))
surface = linear(clear[::-1]) * (a["t_detail"] * a["irradiance"])[..., None]
rendered = display(surface + a["path"])[::-1]
np.testing.assert_array_equal(rendered, np.asarray(Image.open(root + "/mist/nadir.png")))
```

## 接手修改

形态在 `fields.py`，从 `condensate` 调整平面组织、`volume` 调整云缘和高度，`recipe` 负责多层配方。沿用已有预设时保持 `TYPES` 和 `GEOMETRY` 顺序，新增类型追加到末尾，以免随机子序列变化。`transfer.py` 处理直射和可见光积分。`export.py`、`viewer.html` 和 `overview.py` 分别负责预览资源、离线交互和图谱排版。图谱排版使用固定 20 个预设，Windows 可运行 `python -m cloudatlas.overview output/atlas2035 atlas.jpg --font C:\Windows\Fonts\msyh.ttc`。

回归测试覆盖固定种子、强度线性、晴空、太阳方位、多层高度和 RGB 重合成。实测记录放在 `checks/`。下一步可按相同地面采样距离选取真实影像，分类型核对云团面积分布、空隙率、主方向和云缘过渡宽度。薄雾可在有原始清晰参考的区域检查局部对比度衰减。河谷应用需先用配准的高程与湿度场替代理想谷线。

