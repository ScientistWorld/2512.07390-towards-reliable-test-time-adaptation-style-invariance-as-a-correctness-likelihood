import argparse
import json

from eval.metrics import evaluate_prediction_files


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        nargs="+",
        default=["outputs/sicl_cifar10c_gaussian_tent/predictions.npz"],
        help="One or more prediction artifacts produced by a method run.",
    )
    parser.add_argument("--output", default="scoring/scores.json")
    args = parser.parse_args()
    scores = evaluate_prediction_files(args.input, args.output)
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
