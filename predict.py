"""CLI inference script for the trained Breast Cancer Classification pipeline.

Educational ML project — not a clinically validated diagnostic tool.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, List, Tuple

import joblib

from src.preprocessing import EXPECTED_FEATURE_COUNT, TARGET_LABELS, validate_features

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "model.joblib"


def load_trained_pipeline(model_path: Path = DEFAULT_MODEL_PATH) -> Any:
    """Load the serialized Scikit-learn preprocessing + classifier pipeline."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model file not found at '{model_path}'. Run 'python train.py' first."
        )
    return joblib.load(model_path)


def predict_from_features(
    raw_features: Any,
    model_path: Path = DEFAULT_MODEL_PATH,
    allow_numeric_strings: bool = False,
) -> Tuple[int, str, float, float]:
    """Validate 30 ordered features and return class prediction and probabilities."""
    features_df = validate_features(raw_features, allow_numeric_strings=allow_numeric_strings)
    pipeline = load_trained_pipeline(model_path)

    predicted_class = int(pipeline.predict(features_df)[0])
    probabilities = pipeline.predict_proba(features_df)[0]

    # Pipeline classes_ are [0, 1] -> [Malignant, Benign]
    class_to_idx = {int(cls): idx for idx, cls in enumerate(pipeline.classes_)}
    prob_malignant = float(probabilities[class_to_idx[0]])
    prob_benign = float(probabilities[class_to_idx[1]])
    predicted_label = TARGET_LABELS[predicted_class]

    return predicted_class, predicted_label, prob_malignant, prob_benign


def parse_input_arguments(args: argparse.Namespace) -> Tuple[Any, bool]:
    """Extract raw feature list from --input JSON, --csv string, --features, or positional args."""
    provided_sources = sum(
        [
            args.input is not None,
            args.csv is not None,
            args.features is not None,
            len(args.positional_features) > 0,
        ]
    )
    if provided_sources == 0:
        raise ValueError(
            f"No features provided. Supply exactly {EXPECTED_FEATURE_COUNT} ordered numerical "
            "values via --input <file.json>, --features <v1 ... v30>, --csv <v1,...,v30>, "
            "or positional arguments."
        )
    if provided_sources > 1:
        raise ValueError("Provide features using only one input method at a time.")

    if args.input is not None:
        input_path = Path(args.input)
        if not input_path.exists():
            raise FileNotFoundError(f"Input JSON file not found: '{input_path}'.")
        try:
            payload = json.loads(input_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in '{input_path}': {exc}") from exc

        if isinstance(payload, dict) and "features" in payload:
            return payload["features"], False
        if isinstance(payload, list):
            return payload, False
        raise ValueError(
            "JSON input must be a list of 30 numbers or an object with a 'features' list."
        )

    if args.csv is not None:
        raw_tokens = [token.strip() for token in args.csv.split(",")]
        return raw_tokens, True

    if args.features is not None:
        return args.features, True

    return args.positional_features, True


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Predict breast tissue class (Malignant=0, Benign=1) from 30 numerical features."
    )
    parser.add_argument(
        "positional_features",
        nargs="*",
        help="30 ordered numerical feature values.",
    )
    parser.add_argument(
        "--features",
        nargs="*",
        default=None,
        help="30 ordered numerical feature values.",
    )
    parser.add_argument(
        "--csv",
        type=str,
        default=None,
        help="Comma-separated string of 30 ordered numerical feature values.",
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path to a JSON file containing {'features': [30 numbers]} or a 30-element list.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=str(DEFAULT_MODEL_PATH),
        help=f"Path to saved joblib model pipeline (default: {DEFAULT_MODEL_PATH}).",
    )
    return parser


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()

    try:
        raw_features, allow_numeric_strings = parse_input_arguments(args)
        predicted_class, predicted_label, prob_malignant, prob_benign = predict_from_features(
            raw_features=raw_features,
            model_path=Path(args.model),
            allow_numeric_strings=allow_numeric_strings,
        )
    except (ValueError, FileNotFoundError) as exc:
        print(f"Validation/Input Error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Unexpected Inference Error: {exc}", file=sys.stderr)
        return 1

    print(f"Prediction: {predicted_label}")
    print(f"Class: {predicted_class}")
    print(f"Probability of Malignant: {prob_malignant:.4f}")
    print(f"Probability of Benign: {prob_benign:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

