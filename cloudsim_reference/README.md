# CloudSim

Physically motivated cloud and haze synthesis for a single clear RGB image.
Fifteen presets cover haze, fog, thin cloud, cirrus, cumulus, wispy cloud,
stratocumulus, floccus, cloud streets, and six multi-layer combinations.

The same seed on CPU and CUDA can draw different cloud shapes, because the
random fields are generated on the selected device.

## Install

Install PyTorch for your platform first, then:

```bash
pip install -r requirements.txt
```

## Run on one image

The repository includes one small clear image. With no arguments the demo uses it:

```bash
python run.py
```

Use your own clear RGB image instead:

```bash
python run.py --image path/to/clear.png
```

One preset, with amount and scale:

```bash
python run.py --image path/to/clear.png --types cumulus --amount 0.4 --scale 1.0 --seed 0
```

`--amount` is a number in `[0, 1]`, or `low` / `medium` / `high` / `random`.
`--scale` is a positive multiplier (`small` = 0.30, `medium` = 1.00, `large` = 3.00), or `random`.
`--device` is `auto`, `cpu`, or `cuda`.

Outputs are written to `output/<image-name>/`:

- `<preset>.png` — cloudy image
- `<preset>.json` — seed, amount, scale, and layer parameters
- `sheet.jpg` — contact sheet of the clear image and every preset you requested

## Presets

| name | description |
|---|---|
| `haze` | fine aerosol haze |
| `fog` | broad, nearly uniform fog |
| `thin` | semi-transparent mid-level cloud |
| `cirrus` | high fibrous ice cloud |
| `cumulus` | dense fair-weather cumulus |
| `wispy` | dissipating semi-transparent cumulus |
| `stratus` | coalesced stratocumulus deck |
| `floccus` | small optically thin tufts |
| `streets` | boundary-layer cloud streets |
| `haze_cumulus_cirrus` | haze, cumulus, and cirrus |
| `thin_cumulus` | thin cloud over cumulus |
| `haze_stratus_cirrus` | haze, stratocumulus, and cirrus |
| `wispy_thin_cirrus` | wispy cumulus, thin cloud, and cirrus |
| `veil_cumulus` | mottled mist veil with a few flocculent cumulus |
| `cellular_cumulus` | a cellular cloud sheet with a dense end and a dissipating edge |

## Call from Python

Run this from the repository directory, or add that directory to `sys.path`.

```python
import numpy as np
from PIL import Image
from cloudsim import synthesize

clear = np.asarray(Image.open("examples/clear.png").convert("RGB"))
cloudy, aux, meta = synthesize(
    clear,
    "cumulus",
    seed=0,
    device="cpu",       # or "cuda"
    cloud_amount=0.55,  # or "low" / "medium" / "high"
    scale_factor=1.0,   # or "small" / "medium" / "large"
    noise_dn=0.0,
)
Image.fromarray(cloudy).save("cumulus.png")
```

`aux` contains float maps named `opacity`, `shadow`, and `tau`.
Replay a result by passing the `seed`, `cloud_amount`, `scale_factor`, and `noise_dn` stored in the JSON, on the same kind of device.
