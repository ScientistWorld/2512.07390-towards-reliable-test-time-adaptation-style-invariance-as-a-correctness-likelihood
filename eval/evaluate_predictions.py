import argparse
import json

from eval.metrics import evaluate_predictions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="outputs/sicl_cifar10c_gaussian_tent/predictions.npz")
    parser.add_argument("--output", default="scoring/scores.json")
    args = parser.parse_args()
    scores = evaluate_predictions(args.input, args.output)
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
