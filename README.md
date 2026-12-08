# RD-GNN

Official inference repository for **"Observation-driven joint forecasts of urban weather and air pollution across China"**.

RD-GNN (Residual Decomposition Graph Neural Network) couples meteorological and air-quality station networks to jointly forecast **14 variables** at **2,092 stations** across China for the next **24 hours** from a 48-hour observational input window.

![RD-GNN Overview](model.png)

## Forecast Variables

| Category                  | Variables                                                                                                                                                                                                                            |
| :------------------------ | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Meteorology (7)** | `PRS_Sea` (sea-level pressure), `TEM` (air temperature), `DPT` (dew point temperature), `RHU` (relative humidity), `U_wind` (10 m zonal wind), `V_wind` (10 m meridional wind), `VIS_HOR_10MI` (horizontal visibility) |
| **Air Quality (7)** | `AQI`, `PM2.5`, `PM10`, `SO2`, `NO2`, `O3`, `CO`                                                                                                                                                                       |

## Repository Structure

```text
RD-GNN/
├── example/                # Sample 48h input window and station metadata
├── weights/                # Model weights directory
│   └── rdgnn_full.pth      # Released TorchScript model (download from Releases)
├── outputs/                # Default directory for forecast outputs (forecast.csv)
├── inference.py            # Main inference script
├── preprocess.py           # Data alignment, QC, feature engineering, and masking
├── requirements.txt        # Python dependencies
├── model.png               # Model overview figure
└── README.md
```

## System Requirements

- **OS**: Linux/Windows (tested on Linux)
- **Python**: 3.10+ (tested on 3.12)
- **Dependencies**: PyTorch `2.6.0`, NumPy `>=1.24`, Pandas `>=2.0`
- **Hardware**: CPU or NVIDIA GPU with CUDA support (optional)
- **Storage**: ~500 MB free disk space for model weights and sample data

## Installation

1. Clone the repository:

   ```bash
   git clone https://github.com/ZhouYang2025/RD-GNN.git
   cd RD-GNN
   ```
2. Create a Python environment and install dependencies (`torch==2.6.0`, `numpy>=1.24`, `pandas>=2.0`):

   ```bash
   conda create -n rdgnn python=3.12 -y
   conda activate rdgnn
   pip install -r requirements.txt
   ```

## Model Weights

You can download the trained model weights (`rdgnn_full.pth`) from the **GitHub Releases** page and place the file at `weights/rdgnn_full.pth`. If you place the file elsewhere, pass its path via `--weights`.

## Usage

### 1. Run the Example

```bash
python inference.py
```

The bundled `example/` window is initialized at **2026-12-07 00:00 UTC (08:00 BJT)** using 48 hourly inputs starting at `2026-12-05 01:00 UTC`. The script writes `outputs/forecast.csv` (50,208 station-hour rows covering lead hours `+1` to `+24` from `2026-12-07 01:00 UTC` to `2026-12-08 00:00 UTC`).

### 2. Run on Custom Data

Prepare a directory containing `meteo.csv`, `aqi.csv`, `stations.csv`, `matches.json`, and `stats.json` following the schema in `example/` (all timestamps in UTC). `preprocess.py` handles station/hour alignment, quality control, wind-component and calendar feature computation, and missing-value masking.

```bash
python inference.py \
  --data-dir /path/to/window \
  --init-time 2026-12-07T00:00:00Z \
  --output outputs/forecast.csv
```

By default, inference runs on CPU. To run on GPU with a CUDA-enabled PyTorch installation:

```bash
python inference.py --device cuda:0
```

## Citation

TBD
