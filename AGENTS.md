# CloudSim 三维积云云街交接

这份说明面向 `street3d/` 与 `cloudsim_v5/` 的后续开发。详细的运行命令、数据约定、对照结果和待改问题见 [交接手册](docs/CloudStreets_HANDOFF.md)。

## 先确定任务

当前研究重点是**云雾形态的真实性**，以海上积云云街为首个三维案例。参考真实素材中云团的空间组织、受光面和碎云过渡，不要求复刻特定照片。辐射传输需要可检查的监督量。沿用独立的 v5 路线，不引入 v4 依赖。完整工作区的 `cloudsim/`、`run_demo.py` 与旧版说明属于 v4。

| 任务 | 从这里开始 |
|---|---|
| 看场景或比较角度 | 打开 `output/street3d/CloudStreets_3D.html`，操作见 [查看器说明](street3d/README.md) |
| 改云街排列、云顶和碎云 | `street3d/build.py` 中的 `RollWeather.drivers` 与 `generate`，共用湿过程见 `cloudsim_v5/weather.py` |
| 改相机、交互、光照 | `street3d/viewer.html`、`app.js`、`volume.glsl`，改后用 `--from-npz` 重打包 |
| 改三维案例的直射标签 | `street3d/labels.py`，数据源为 float32 的 `streets.npz` |
| 改遥感 RGB 合成与训练损失 | [v5 说明](cloudsim_v5/README.md)、`transport.py` 与 `supervision.py`。这里的 RGB 标签与云街的二维直射标签不能直接互换 |

## 开始和交付

从含本文件的目录运行 `python -m street3d.check`。检查随附基线只需 NumPy。若使用原 Windows 项目的虚拟环境，可将 `python` 换为 `.\.venv\Scripts\python.exe`。默认构建会覆盖同名文件，新实验建议指定独立的 `--out`。修改打包前的源码，生成的 HTML 会在下次打包时被替换。

先固定种子 2035 复现，再用留出种子检查。修改云体后重算标签和网页，修改公共物理代码后运行 `python -m unittest cloudsim_v5.test_physics -v`。比较形态时保留相同视角、太阳方向、消光倍率和云缘微结构设置。交付时注明改动、命令、覆盖率、云厚、同视角结果与未验证项。显示用细节和截图不能作为物理真值。
