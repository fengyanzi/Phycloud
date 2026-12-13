# PhyCloud 开发与交接规范

这份说明面向 `street3d/` 与 `cloudsim_v5/` 的后续开发。详细的运行命令、数据约定、对照结果和待改问题见 [交接手册](docs/CloudStreets_HANDOFF.md) 与 [迭代记录](docs/NEXT_VERSION_NOTES.md)。

## 先确定任务

当前研究重点是**多云型三维云雾形态的真实性与物理一致监督**。参考真实素材中云团的空间组织、受光面和碎云过渡，不要求复刻特定照片。辐射传输需要可检查的监督量。全仓库统一基于 `cloudsim_v5/` 三维物理底座与 `street3d/` 元数据驱动三维管线。

| 任务 | 从这里开始 |
|---|---|
| 看场景或比较角度 | 打开生成的 `CloudStreets_3D.html` / `PhyCloud3D_*.html`，操作见 [查看器说明](street3d/README.md) |
| 改三维云形、卷轴解耦与多云型构建 | `street3d/build.py` 中的 `RollWeather`、`_sculpt_convective` 与 `generate`，共用湿过程见 `cloudsim_v5/weather.py` |
| 改相机、交互、底图与体积着色器 | `street3d/viewer.html`、`app.js`、`volume.glsl`，改后用 `--from-npz` 重打包 |
| 改三维案例的直射标签 | `street3d/labels.py`，数据源为 float32 的 `streets.npz` |
| 改遥感 RGB 合成、多云型先验与训练损失 | [v5 说明](cloudsim_v5/README.md)、`config.py`、`weather.py`、`transport.py` 与 `supervision.py` |

## 开始和交付

修改云体后重算标签和网页并运行 `python -m street3d.check <dir>`；修改公共物理代码后运行 `python -m unittest cloudsim_v5.test_physics -v`。默认构建会覆盖同名文件，新实验建议指定独立的 `--out`。修改打包前的源码，生成的 HTML 会在下次打包时被替换。

先固定种子 2035 复现，再用留出种子检查。比较形态时保留相同视角、太阳方向、消光倍率和云缘微结构设置。交付时注明改动、命令、覆盖率、云厚、同视角结果与未验证项。显示用细节和截图不能作为物理真值。
