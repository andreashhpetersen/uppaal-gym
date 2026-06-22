# UPPAAL Models

This directory contains the original UPPAAL model files (`.xml`) corresponding to each Gymnasium environment in `uppaal-gym`.

[UPPAAL](https://uppaal.org/) is a toolbox for modelling and verification of real-time systems. The models here were used as reference designs for the environments implemented in this package.

## Structure

```
models/
├── bouncing_ball/       # BouncingBall-v0
├── cruise_control/      # CruiseControl-v0
├── dcdc_boost/          # DCDCBoostConverter-v0
├── oil_pump/            # OilPump-v0
├── random_walk/         # RandomWalk-v0
└── spiral/              # Spiral-v0
```

Each subdirectory contains the `.xml` model file(s) that can be opened directly in UPPAAL.

## Opening the models

1. Download UPPAAL from [uppaal.org](https://uppaal.org/)
2. Open UPPAAL and load a `.xml` file via **File → Open System**
