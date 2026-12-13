# 在 Windows 上复现当前云雾合成（v4）

这个独立包源自服务器上的 `cloud_sim/cloudsim`。Windows 版更新了积云云街、多层混合和低云量雾霾的生成方式。把整个文件夹拷到 Windows 后，按下面的顺序即可跑通当前 10 类云雾合成。

开发机上核对过的环境是：Python 3.10.18、PyTorch 2.6.0+cu124、NumPy 2.2.6、Pillow 10.4.0。Windows 上建议对齐这套版本。CPU 和 GPU 都能算。随机场是在所选设备上生成的，所以**同一张图、同一个种子，CPU 和 CUDA 会得到不同的云形**。要和服务器上某次 CUDA 结果对齐，Windows 上也需要 NVIDIA 显卡和 CUDA 版 PyTorch，并使用相同的 `device`。

## 1. 目录里有什么

```text
cloudsim_windows/
├── README.md                          本说明
├── requirements.txt                   torch 以外的 Python 依赖
├── run_demo.py                        单图 / 十类 / 3×3 对照，Windows 主入口
├── cloudsim/                          合成器本体
│   ├── __init__.py                    synthesize() 入口
│   ├── presets.py                     10 类预设、云量、地面分辨率尺度
│   ├── fields.py                      光学厚度场
│   ├── couple.py                      混合场景中的水汽分布和层间过渡
│   ├── render.py                      辐射合成、云影、光照
│   ├── noise.py                       幂律谱随机场
│   └── ops.py                         色彩空间、模糊、扭曲
├── scripts/
│   ├── synthesize_datasetxl.py        批量合成，输出 cloud_0 .. cloud_9
│   └── preview.py                     旧的拼图脚本，一般不用
├── docs/
│   ├── fog_synthesis.md               算法说明（文中的配图没有打进这个包）
│   └── research.md                    早期调研笔记
└── examples/clear/                    4 张 2048×2048 清晰参考图
    ├── j4c7_0.png                     默认演示图
    ├── 10seg550595_0.png              城区 / 厂房
    ├── 10sfg045295_0.png              绿地 / 社区
    └── k10a7_0.png
```

没有打进来的内容：历史版本备份、旧的 SatelliteCloudGenerator、服务器上约 4.5 GB 的 `cloud_sim/data`、已经生成的配图和 PDF、以及写死了 Linux 路径的 `run_sim8_v4.sh`。当前合成算法都在 `cloudsim/` 里。

十类云和批量脚本目录的对应关系：

| 目录 | 预设名 | 含义 |
|---|---|---|
| `cloud_0` | `haze` | 细粒子气溶胶霾，低云量时集中在局部湿区 |
| `cloud_1` | `fog` | 局部湿区形成的辐射雾。云量控制湿区面积和雾心厚度，外围逐渐消散至晴空 |
| `cloud_2` | `thin` | 中低空薄层云 |
| `cloud_3` | `cirrus` | 高空冰晶卷云 |
| `cloud_4` | `cumulus` | 浓密淡积云 |
| `cloud_5` | `wispy` | 消散态碎积云 |
| `cloud_6` | `stratus` | 成片层积云 |
| `cloud_7` | `mixed` | 六种配方，各层共用大尺度湿区，上层云参与低层云顶光照。两种散积云配方还区分发育云边和脱离云体的薄云。 |
| `cloud_8` | `floccus` | 絮状薄云，小团棉絮、光学厚度低、云影很淡 |
| `cloud_9` | `streets` | 大尺度湿区内混合紧凑团块、沿风向延伸的云带、松散碎云和弥散薄云。成熟团块的云心厚而连续，向边缘逐渐变薄，碎云间可见地表。云顶明暗与地表云影由同一云柱计算。 |

积云云街的 `--amount` 控制整幅影像的云量。云簇可延伸至图外，四角也可以自然留空。`--street-shading` 独立控制厚云云心的明暗对比，范围为 0 到 1，默认 0.85。固定种子后，可以单独调低这个值来减淡灰面，同时保留云的位置和云影。Python 接口使用同名参数 `street_shading`。

厚云内部保留大小两级的圆钝云顶。两个云顶相接时，交界处形成较暗的浅槽；云瓣密集的地方还会分出较小的云顶。这些沟槽只改变厚云内部的相对厚度和受光，不把云底挖穿，也不会给外围薄云加上圆斑。

外围灰云由厚云的局部边缘向外延伸。较湿的一侧形成短小的半透明云瓣，云瓣与厚云之间逐渐过渡；两个厚云之间即使都有湿气，也不会仅因湿度高而铺满灰云。远离厚云的地方可以留下零散碎云。修改只作用于外围光学厚度，未改变厚云顶的生成方式。相同云量参数下，薄云之间露出的空隙可能使测得的覆盖率低于旧版。

```powershell
.\.venv\Scripts\python.exe run_demo.py --types streets --seed 2035 --amount medium --street-shading 0.85 --out output/organized_streets_v7
```

### 两种散积云混合配方

`veil_cumulus` 的高层由连续薄幕、局部起伏和弱絮纹组成，低层散积云从云心向碎云瓣和半透明外缘逐渐变薄。`cellular_cumulus` 的低层絮团沿弯曲的湿区成簇发展，较湿处相邻云瓣并合，较干处保留深浅不一的窄缝。部分亮积云出现在云簇的肩部或内部。发育云边与低层絮团重叠时，从低层扣除的光学厚度等量加入上层。

两者都使用生成亮云时的局地抬升强度，而不是根据风向指定发育端。云核附近有抬升和湿气时，薄云在该侧贴着云体增厚；弱抬升处的云边混入干空气后变薄。一部分边缘凝结物先从原云柱扣除，再按相对气流输送，沿途逐步蒸发。输出光照、阴影和遮挡率使用调整后的同一组光学厚度。

这是二维光学厚度的参数化，不反演风速、真实相对湿度或云龄，也不求解三维热力学。云边混合与下切变侧湿区的物理背景见 [Heus & Jonker (2008)](https://journals.ametsoc.org/view/journals/atsc/65/3/2007jas2322.1.xml)；湿润空气本身不作为可见云水叠加。

```powershell
.\.venv\Scripts\python.exe run_demo.py --recipe veil_cumulus --seed 2035 --out output/mixed_edge_coupling
.\.venv\Scripts\python.exe run_demo.py --recipe cellular_cumulus --seed 2035 --out output/mixed_edge_coupling
```

对照实验：保持配方、种子、云量和尺度相同，用不同的 `--out` 保存各组。只改 `--edge-humidity`（0 到 1，默认 0.55）可比较干湿；只改 `--outflow-cells DX DY` 可比较拖尾方向。`0.85 0` 向右、`-0.85 0` 向左，`0 0` 关闭定向输送但保留混合。向量表示最长输送位移，单位为云胞尺度，长度不超过 1.5。这两个参数仅适用于上述两种显式配方；Python 名称为 `edge_humidity` 和 `outflow_cells`。重放非默认对照组时，把 JSON 中 `scattered_heads` 层 `extra` 下的这两项一并传给 `synthesize`。

## 2. 拷到 Windows

在服务器上打包（已经放在本目录上一级时可以跳过，直接拷文件夹）：

```bash
cd /mnt/HDD/yxy/Dehazexlv2/new/DehazeXLv2
zip -r cloudsim_windows.zip cloudsim_windows -x 'cloudsim_windows/output/*'
```

用 U 盘、网盘或 `scp` 把 `cloudsim_windows.zip` 拷到 Windows，解压到一个**路径里不要有中文、也不要有空格**的位置，例如：

```text
D:\cloudsim_windows
```

后面的命令都假设当前目录是这个文件夹。

## 3. 安装 Python

1. 打开 https://www.python.org/downloads/windows/ ，下载 **Windows installer (64-bit)**，选 3.10 或 3.11。
2. 安装时勾选 **Add python.exe to PATH**。
3. 装完后新开一个终端，确认不是 Microsoft Store 的那个 Python：

```bat
py -3.10 --version
```

应看到 `Python 3.10.x`。如果没有 `py` 启动器，就用安装时勾选 PATH 后的 `python --version`，后面命令里的 `py -3.10` 改成 `python`。

终端用「命令提示符」或 PowerShell 都可以。下面统一写成在 `D:\cloudsim_windows` 里执行。PowerShell 如果禁止运行脚本，不必激活虚拟环境，直接调用 `.venv\Scripts\python.exe` 即可，本说明全程用这种写法。

```bat
cd /d D:\cloudsim_windows
```

## 4. 建虚拟环境并安装依赖

```bat
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -U pip
```

PyTorch 要按机器单独装，**不要**和 `requirements.txt` 混在一次默认源安装里。

### 4.1 有 NVIDIA 显卡

先在同一个终端运行 `nvidia-smi`，能看到显卡和驱动版本再装 CUDA 版。驱动较新（支持 CUDA 12.x）时，安装和开发机相同的 2.6.0 + CUDA 12.4：

```bat
.\.venv\Scripts\python.exe -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

这一步会下载约 2 GB。如果 `torch==2.6.0` 已经从该索引下架，打开 https://pytorch.org/get-started/locally/ ，选 Windows / Pip / 你的 CUDA 版本，用网页给出的命令代替上面第一行，然后再执行 `pip install -r requirements.txt`。

### 4.2 没有 NVIDIA 显卡，或只要 CPU

AMD、Intel 核显走这一条。2048 图可以跑，速度比 GPU 慢一个数量级左右。

```bat
.\.venv\Scripts\python.exe -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 4.3 确认安装

```bat
.\.venv\Scripts\python.exe run_demo.py --check
```

有 NVIDIA 且装对 CUDA 版时，类似：

```text
python 3.10.x
torch 2.6.0+cu124  cuda_available=True
gpu NVIDIA GeForce ...
```

CPU 版则是 `cuda_available=False`，后面所有命令加上 `--device cpu`。`auto` 会在有 GPU 时用 CUDA，否则用 CPU。

## 5. 先跑通一张参考图

默认图是 `examples\clear\j4c7_0.png`，云量 `medium`（0.50），尺度 `medium`（1.00），种子 2026。十种云各一张，并拼一张对照图。演示关闭了传感器噪声，方便和参数对上。

```bat
.\.venv\Scripts\python.exe run_demo.py --device auto
```

输出：

```text
output\j4c7_0\haze.png
output\j4c7_0\fog.png
output\j4c7_0\thin.png
output\j4c7_0\cirrus.png
output\j4c7_0\cumulus.png
output\j4c7_0\wispy.png
output\j4c7_0\stratus.png
output\j4c7_0\mixed.png
output\j4c7_0\floccus.png
output\j4c7_0\streets.png
output\j4c7_0\sheet.jpg          清晰图 + 10 类的缩略拼图
output\j4c7_0\<类型>.json        该张图实际用到的全部参数
```

2048 图在 GPU 上通常每种几秒到十几秒；CPU 上每种大约几十秒。第一次跑会把 FFT 计划建起来，稍慢一点。

只跑一种、换图、改云量和尺度：

```bat
.\.venv\Scripts\python.exe run_demo.py --types cumulus --amount low --scale large --image examples\clear\10seg550595_0.png
.\.venv\Scripts\python.exe run_demo.py --types stratus --amount 0.2 --scale 1.6 --seed 7
```

`--amount` 可以是 `0` 到 `1` 的小数，或 `low` / `medium` / `high` / `random`。  
`--scale` 可以是 `0.30` 到 `2.50` 的小数，或 `small`(0.55) / `medium`(1.00) / `large`(2.00) / `random`。

四张参考图都跑（10 类 × 4 张 = 40 次合成）：

```bat
.\.venv\Scripts\python.exe run_demo.py --all-images --device auto
```

## 6. 每种云的 3×3 对照

行是云量少 / 中 / 多（`low` 0.15、`medium` 0.50、`high` 0.85），列是尺度 0.55× / 1.00× / 2.00×。

```bat
.\.venv\Scripts\python.exe run_demo.py --grid cumulus --image examples\clear\j4c7_0.png
```

把 `cumulus` 换成 `haze`、`fog`、`thin`、`cirrus`、`wispy`、`stratus`、`mixed`、`floccus`、`streets` 即可。结果在：

```text
output\grid_cumulus.jpg
output\grid_cumulus\low_small.png
output\grid_cumulus\medium_medium.png
...
```

每种 9 张，共 9 次合成。

## 7. 用自己的清晰图做批量数据集

准备一个文件夹，里面全是 RGB 的 PNG（或先转成 PNG）。文件名会原样用作输出名。图像可以不是 2048，程序按短边计算云的像素尺度；越大越慢，显存和内存也越高。合成时画布每边会多出约 `0.42 × 短边` 的边，用来放云影，所以一张 4096 图的实际计算尺寸大约是 7500。

```bat
.\.venv\Scripts\python.exe scripts\synthesize_datasetxl.py ^
  --clear_dir D:\data\clear ^
  --out_dir D:\data\cloudy_v4 ^
  --device cuda:0 ^
  --seed 2026 ^
  --strength 1.0 ^
  --amount_mode continuous ^
  --amount_range 0.0 1.0 ^
  --scale_mode continuous ^
  --scale_range 0.55 2.00
```

PowerShell 里把换行用的 `^` 换成反引号 `` ` ``，或者把命令写成一行。

没有 GPU 时把 `--device cuda:0` 改成 `--device cpu`。

输出布局：

```text
D:\data\cloudy_v4\
├── clear\                 清晰图副本（同一磁盘上会尽量做硬链接）
├── cloud_0\ ... cloud_9\  十类退化图，文件名与清晰图相同
├── cloud_map.json         这次运行的采样设置
└── meta\cloud_0.jsonl ... 每张图的种子、云量、尺度、各层参数
```

已经写好的 PNG 会跳过，中断后用同一条命令再跑即可续上。先看两张：

```bat
.\.venv\Scripts\python.exe scripts\synthesize_datasetxl.py --clear_dir examples\clear --out_dir output\dataset_demo --device cpu --limit 2
```

云量和尺度也可以改成三档附近抽样，而不是全区间连续抽样：

```bat
--amount_mode tiered --scale_mode tiered
```

`tiered` 会在 0.15 / 0.50 / 0.85 和 0.55 / 1.00 / 2.00 上各抽一档，再加一点小抖动。

两块 NVIDIA 显卡可以开两个终端，分别：

```bat
.\.venv\Scripts\python.exe scripts\synthesize_datasetxl.py --clear_dir D:\data\clear --out_dir D:\data\cloudy_v4 --device cuda:0 --rank 0 --world_size 2
.\.venv\Scripts\python.exe scripts\synthesize_datasetxl.py --clear_dir D:\data\clear --out_dir D:\data\cloudy_v4 --device cuda:1 --rank 1 --world_size 2
```

两个进程写同一个 `out_dir`。元数据会分成 `meta\cloud_0.rank0.jsonl` 和 `meta\cloud_0.rank1.jsonl`。

批量脚本和 `run_demo.py` 的差别：批量脚本会给每张图抽 0.5–1.5 DN 的传感器噪声，并且云量、尺度由「文件名 + 云类 + `--seed`」决定，不是固定的 medium。`run_demo.py` 为了对照方便，把噪声设成 0，云量和尺度用你在命令行里给的值。

## 8. 按元数据重放一张图

`output\...\cumulus.json` 或 `meta\cloud_4.jsonl` 里有 `seed`、`cloud_amount`、`scale_factor`、`cloud_type`。在 `D:\cloudsim_windows` 里执行：

```bat
.\.venv\Scripts\python.exe -c "import json,numpy as np; from PIL import Image; from cloudsim import synthesize; clear=np.asarray(Image.open(r'examples\clear\j4c7_0.png').convert('RGB')); meta=json.load(open(r'output\j4c7_0\cumulus.json',encoding='utf-8')); cloudy,_,new=synthesize(clear, meta['cloud_type'], seed=meta['seed'], strength=meta['strength'], noise_dn=meta['noise_dn'], device='cpu', cloud_amount=meta['cloud_amount'], scale_factor=meta['scale_factor'], recipe=meta.get('recipe')); Image.fromarray(cloudy).save(r'output\replay_cumulus.png'); print(new['stats'])"
```

`mixed` 必须把 json 里的 `recipe` 传回去，否则会重新抽一个配方。`device` 要和当时生成那张图的设备一致（服务器批量结果是 CUDA）。CPU 重放只会复现算法和参数，云的形状会和 CUDA 那张不同。

## 9. 在 Python 里直接调用

```python
import numpy as np
from PIL import Image
from cloudsim import synthesize

clear = np.asarray(Image.open(r"examples\clear\j4c7_0.png").convert("RGB"))
cloudy, aux, meta = synthesize(
    clear,
    "cumulus",          # haze fog thin cirrus cumulus wispy stratus mixed floccus streets
    seed=2026,
    strength=1.0,       # 整体光学厚度倍率
    noise_dn=0.0,       # None 则随机 0.5–1.5 DN
    device="cpu",       # 或 "cuda"、"cuda:0"
    cloud_amount=0.35,  # 或 "low" / "medium" / "high"
    scale_factor=1.25,  # 或 "small" / "medium" / "large"
    # recipe="thin_cumulus",  # 仅 mixed 需要；不写就在六个配方里随机
)
Image.fromarray(cloudy).save(r"output\cumulus.png")
# aux["opacity"], aux["shadow"], aux["tau"] 为 float32 的 H×W 数组
print(meta["stats"])
```

运行这段之前，当前工作目录要是 `D:\cloudsim_windows`，或者把该目录加进 `sys.path`。`run_demo.py` 已经自己处理好了。

## 10. 常见问题

**`No module named torch` / `No module named cloudsim`**  
用的不是虚拟环境里的解释器。命令写成 `.\.venv\Scripts\python.exe ...`，并且当前目录是 `D:\cloudsim_windows`。

**`cuda_available=False`，但机器有 NVIDIA 显卡**  
装成了 CPU 版 PyTorch，或驱动太旧。`nvidia-smi` 能看到卡之后，按第 4.1 节重装 CUDA 版。装之前可以先 `.\.venv\Scripts\python.exe -m pip uninstall -y torch`。

**显存不够**  
4096 及以上的图改用 `--device cpu`，或先把图缩到 2048。批量时减小同时进行的任务即可，脚本本身是一张一张算的；显存峰值来自单张大图的频谱场和画布。

**跑得很慢**  
CPU 跑 2048 的积云、层积云要做多次大 FFT，一张一分钟以内是正常的。确认 `--check` 里 `cuda_available=True` 后再用 GPU。

**中文乱码**  
命令提示符先执行 `chcp 65001`。输出文件名全是英文，不影响结果。

**`shadow offset exceeds margin`**  
预设里的云高已经被限制在边距内。只有在 Python 里手改 `altitude_px` 把云抬得过高时才会出现。把云高降低，或让太阳天顶角不要接近 90°。

**和服务器上某张已生成图对不上**  
先核对两端的合成代码版本，再核对预设名、`seed`、`cloud_amount`、`scale_factor`、`noise_dn` 和 `device`。`mixed` 还要核对 `recipe`。批量脚本的实际云量记录在 `meta\*.jsonl` 中。
