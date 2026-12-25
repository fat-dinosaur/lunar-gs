"""Post-seal closed-form cross-check; standard library only, no authors' code."""
import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def predict():
    alpha = 1/(1+2*math.exp(-.5/.6**2))
    slope = 2*alpha*(1-alpha)*math.tanh(.25)
    result = dict(center_weight=alpha, contrast_derivative_per_cell=slope)
    weights = [math.exp(-.5*(j/.8)**2) for j in range(-4, 5)]
    attenuation = sum(x*y for x, y in zip(weights, (1, 0, -1, 0, 1, 0, -1, 0, 1)))/sum(weights)
    for blur, factor in enumerate([1., attenuation]):
        amp = .15*factor
        pred = dict(psf_factor=factor,
                    rms_dI_per_m=amp*slope/2/math.sqrt(2),
                    d_loss_per_m=(alpha-1)*amp**2*slope/4)
        result[str(blur)] = pred
    # Full optimizer, first step on the infinite periodic interior, not the FD diagnostic loss.
    amp = .125
    e = (alpha-1)*amp
    grad = e*slope*amp/2/math.sqrt(1+(e/.045)**2)
    preconditioner = 1.8*amp**2/2*.4**2+.00020+.00065*4**2
    result.update(gradient_per_grid_unit=grad, denominator=preconditioner,
                  first_step_mode_m=-2*.42*grad/preconditioner)
    return result


def check():
    result = predict()
    with (HERE/"probes.csv").open(encoding="ascii") as f:
        probes = [x for x in csv.DictReader(f) if x["texture"] == "A" and x["renderer"] == "forward"]
    for x in probes:
        pred = result[x["psf"]]
        for field in ("rms_dI_per_m", "d_loss_per_m"):
            pred[field+"_abs_diff"] = abs(pred[field]-float(x[field]))
    with (HERE/"metrics.csv").open(encoding="ascii") as f:
        row = next(x for x in csv.DictReader(f) if x["case"] == "C12" and x["method"] == "first_step")
    result["first_step_abs_diff_m"] = abs(result["first_step_mode_m"]-float(row["core_mode_m"]))
    return result


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
