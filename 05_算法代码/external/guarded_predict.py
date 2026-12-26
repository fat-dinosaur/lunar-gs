"""Apply the R017 pre-test vetoes, keeping the original predictor as a control."""
import argparse

from guarded import solve_pair
from phantom_predict import predict

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["dev", "test"])
    parser.add_argument("--name", choices=["guarded", "guarded_replay"], default="guarded")
    args = parser.parse_args()
    predict(args.split, args.name, solver=solve_pair)
