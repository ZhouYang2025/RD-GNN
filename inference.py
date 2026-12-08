"""Run the released RDGNN forecast on an hourly station CSV window."""
import argparse
import hashlib
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from preprocess import TARGETS, prepare_inputs


warnings.filterwarnings("ignore")


ROOT = Path(__file__).resolve().parent
STATION_ORDER_SHA256 = "0faa2bfccfb607fd0ea0688437e29b4b6f7c0e84e547ecb6e66e645722870d71"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "example")
    parser.add_argument("--init-time", default="2026-12-07T00:00:00Z")
    parser.add_argument("--weights", type=Path, default=ROOT / "weights/rdgnn_full.pth")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, default=Path("outputs/forecast.csv"))
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(8, torch.get_num_threads()))
    init = pd.to_datetime(args.init_time, utc=True)
    if pd.isna(init) or init != init.floor("h"):
        parser.error("Choose a valid initialization time on the hour")
    print("=" * 57)
    print(" RD-GNN Forecast".center(57))
    print("=" * 57)
    print(f"  Init Time : {init.strftime('%Y-%m-%d %H:%M UTC')}")
    print(f"  Data Dir  : {args.data_dir}")
    print(f"  Device    : {device}")
    print("-" * 57)
    print("[1/4] Preparing 48h station inputs...", flush=True)
    x, mask, ids, stats = prepare_inputs(args.data_dir, init, 48)
    if hashlib.sha256("\n".join(ids).encode()).hexdigest() != STATION_ORDER_SHA256:
        raise ValueError("Station IDs and order must match the trained network")
    print(f"[2/4] Loading model weights ({args.weights.name})...", flush=True)
    model = torch.jit.load(str(args.weights), map_location=device).eval()
    print(f"[3/4] Running 24h forecast inference ({len(ids):,} stations)...", flush=True)
    with torch.inference_mode():
        output = model(x.to(device), mask.to(device))
        forecast = output * output.new_tensor([stats[k]["std"] for k in TARGETS])
        forecast += output.new_tensor([stats[k]["mean"] for k in TARGETS])
        values = forecast.squeeze(0).cpu().numpy()
    if values.shape != (24, len(ids), len(TARGETS)) or not np.isfinite(values).all():
        raise ValueError("Unexpected forecast shape or non-finite forecast")
    hours = pd.date_range(init + pd.Timedelta(hours=1), periods=len(values), freq="h")
    index = pd.MultiIndex.from_product([hours, ids], names=["valid_time_utc", "station_id"])
    frame = pd.DataFrame(values.reshape(-1, len(TARGETS)), index=index, columns=TARGETS).reset_index()
    frame.insert(0, "init_time_utc", init)
    frame.insert(2, "lead_hour", np.repeat(np.arange(1, len(hours) + 1), len(ids)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    print(f"[4/4] Saving forecast to {args.output}...", flush=True)
    frame.to_csv(args.output, index=False)
    print("-" * 57)
    print(
        f"Done! Wrote {len(frame):,} rows "
        f"({hours[0].strftime('%Y-%m-%d %H:%M')} ~ {hours[-1].strftime('%Y-%m-%d %H:%M UTC')})"
    )
    print("=" * 57)


if __name__ == "__main__":
    main()
