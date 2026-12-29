# Reference values of the makers' own program for the forecast model (ROADMAP item 95). For a machine of the CI or of the lead only: nobody needs it to build or
# run Buriti. It was written and never run. It needs the package of the makers at the commit the Rust code was read from:
#   pip install "chronos-forecasting @ git+https://github.com/amazon-science/chronos-forecasting@4d9f563ed54305dd3e9398bfbe543be57f05f5ca"
#   python tools/ci-forecast-reference.py <folder with model.safetensors and config.json> reference.json
# Then the ignored test of src/forecast/real_tests.rs reads it through BURITI_FORECAST_REF.
import json
import math
import sys

import torch
from chronos import Chronos3Pipeline


def main():
    folder, out = sys.argv[1], sys.argv[2]
    pipe = Chronos3Pipeline.from_pretrained(folder, device_map="cpu", dtype=torch.float32)
    q = [pipe.quantiles.index(v) for v in (0.1, 0.5, 0.9)]
    nan = float("nan")
    months = [200 + 1.5 * i + 40 * math.sin(i * 2 * math.pi / 12) + (i * 7919 % 13) * 0.5 for i in range(120)]
    week = [30.25 + 6 * math.sin(i * 2 * math.pi / 7) + (i * 31 % 9) * 0.5 for i in range(90)]
    gaps = [nan if i in (5, 6, 40) or 48 <= i < 70 else v for i, v in enumerate(week)]
    long = [80.5 + 20 * math.sin(i * 2 * math.pi / 24) + (i * 37 % 17) * 0.25 for i in range(1500)]
    total = [float(sum((k * 5) % 4 for k in range(i + 1))) + 3 for i in range(60)]
    cases = []
    for name, ctx, steps in [("months", months, 12), ("week", week, 14), ("gaps", gaps, 14), ("long", long, 48), ("total", total, 10), ("below zero", [v - 40 for v in week], 20)]:
        x = [torch.tensor(ctx, dtype=torch.float32)]
        off = dict(symmetric_averaging=False, trend_differencing=False, context_upsampling=False, clip_nonnegative=False, snap_integers=False)
        raw = pipe.predict(x, prediction_length=steps, cross_learning=False, **off)[0][0]
        # what predict_df does for a series of days or longer steps
        full = pipe.predict(x, prediction_length=steps, cross_learning=False, trend_differencing=True)[0][0]
        case = {"name": name, "context": [None if v != v else v for v in ctx], "steps": steps}
        for key, i in zip(("low", "mid", "high"), q):
            case["raw_" + key], case[key] = raw[i].tolist(), full[i].tolist()
        cases.append(case)
    with open(out, "w") as f:
        json.dump({"cases": cases}, f)
    print("wrote", len(cases), "cases to", out)


main()
