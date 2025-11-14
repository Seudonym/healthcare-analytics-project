from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

pd.set_option('future.no_silent_downcasting', True) 

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "heart.csv"
MODEL_PATH = BASE_DIR / "final_random_forest_model.joblib"

NUMERIC_FEATURES = ["Age", "RestingBP", "MaxHR", "Oldpeak_log", "Cholesterol_log"]
SLOPE_MAPPING = {"Down": 0, "Flat": 1, "Up": 2}

SEX_OPTIONS = ("M", "F")
CHEST_PAIN_OPTIONS = ("TA", "ATA", "NAP", "ASY")
RESTING_ECG_OPTIONS = ("Normal", "ST", "LVH")
EXERCISE_ANGINA_OPTIONS = ("Y", "N")
ST_SLOPE_OPTIONS = tuple(SLOPE_MAPPING.keys())


@dataclass
class PreprocessingArtifacts:
    feature_columns: List[str]
    scaler: RobustScaler
    restingbp_median: float
    cholesterol_median: float


def main() -> None:
    print("Heart Disease Risk Prediction\n")
    if not DATA_PATH.exists():
        sys.exit(f"Dataset not found at {DATA_PATH}")
    if not MODEL_PATH.exists():
        sys.exit(f"Trained model not found at {MODEL_PATH}")

    artifacts = build_artifacts(DATA_PATH)
    model = joblib.load(MODEL_PATH)

    try:
        raw_inputs = collect_user_input()
    except KeyboardInterrupt:
        print("\nInput cancelled.")
        return

    features = transform_inputs(raw_inputs, artifacts)
    prediction = model.predict(features)[0]
    probability = model.predict_proba(features)[0, 1]

    label = "Heart disease likely" if prediction == 1 else "Heart disease unlikely"
    print("\nPrediction:", label)
    print(f"Probability of disease: {probability:.2%}")


def build_artifacts(data_path: Path) -> PreprocessingArtifacts:
    df = pd.read_csv(data_path)
    df_clean, restingbp_median, cholesterol_median = clean_invalid_values(df)
    df_encoded = encode_categoricals(df_clean)
    df_with_dummies = apply_dummies(df_encoded)
    df_transformed = add_log_features(df_with_dummies)

    scaler = RobustScaler()
    df_transformed[NUMERIC_FEATURES] = scaler.fit_transform(df_transformed[NUMERIC_FEATURES])

    feature_columns = [col for col in df_transformed.columns if col != "HeartDisease"]
    return PreprocessingArtifacts(
        feature_columns=feature_columns,
        scaler=scaler,
        restingbp_median=restingbp_median,
        cholesterol_median=cholesterol_median,
    )


def collect_user_input() -> Dict[str, object]:
    def prompt_float(name: str) -> float:
        while True:
            value = input(f"{name}: ").strip()
            try:
                return float(value)
            except ValueError:
                print("Please enter a numeric value.")

    def prompt_int(name: str, valid: Iterable[int] | None = None) -> int:
        while True:
            value = input(f"{name}: ").strip()
            try:
                numeric = int(value)
            except ValueError:
                print("Please enter an integer.")
                continue
            if valid is not None and numeric not in valid:
                print(f"Please enter one of: {sorted(valid)}")
                continue
            return numeric

    def prompt_category(name: str, options: Tuple[str, ...]) -> str:
        option_str = "/".join(options)
        lookup = {opt.lower(): opt for opt in options}
        while True:
            value = input(f"{name} ({option_str}): ").strip().lower()
            if value in lookup:
                return lookup[value]
            print("Invalid choice, try again.")

    print("Enter patient information (press Ctrl+C to abort):")
    return {
        "Age": prompt_float("Age (years)"),
        "Sex": prompt_category("Sex", SEX_OPTIONS),
        "RestingBP": prompt_float("Resting blood pressure (mm Hg)"),
        "Cholesterol": prompt_float("Cholesterol (mg/dl)"),
        "FastingBS": prompt_int("Fasting blood sugar > 120 mg/dl (0 = No, 1 = Yes)", valid={0, 1}),
        "RestingECG": prompt_category("Resting ECG", RESTING_ECG_OPTIONS),
        "MaxHR": prompt_float("Max heart rate achieved"),
        "ExerciseAngina": prompt_category("Exercise-induced angina", EXERCISE_ANGINA_OPTIONS),
        "Oldpeak": prompt_float("Oldpeak (ST depression)"),
        "ST_Slope": prompt_category("ST slope", ST_SLOPE_OPTIONS),
        "ChestPainType": prompt_category("Chest pain type", CHEST_PAIN_OPTIONS),
    }


def transform_inputs(raw_inputs: Dict[str, object], artifacts: PreprocessingArtifacts) -> pd.DataFrame:
    df = pd.DataFrame([raw_inputs])
    df = clean_invalid_values(
        df,
        restingbp_median=artifacts.restingbp_median,
        cholesterol_median=artifacts.cholesterol_median,
    )[0]
    df = encode_categoricals(df)
    df = apply_dummies(df)
    df = add_log_features(df)
    df_aligned = df.reindex(columns=artifacts.feature_columns, fill_value=0)

    df_aligned[NUMERIC_FEATURES] = artifacts.scaler.transform(df_aligned[NUMERIC_FEATURES])
    return df_aligned


def clean_invalid_values(
    df: pd.DataFrame,
    restingbp_median: float | None = None,
    cholesterol_median: float | None = None,
) -> Tuple[pd.DataFrame, float, float]:
    df_clean = df.copy()

    restingbp_median = restingbp_median or df_clean.loc[df_clean["RestingBP"] > 0, "RestingBP"].median()
    cholesterol_median = cholesterol_median or df_clean.loc[df_clean["Cholesterol"] > 0, "Cholesterol"].median()

    df_clean.loc[df_clean["RestingBP"] == 0, "RestingBP"] = restingbp_median
    df_clean.loc[df_clean["Cholesterol"] == 0, "Cholesterol"] = cholesterol_median
    df_clean.loc[df_clean["Oldpeak"] < 0, "Oldpeak"] = 0

    return df_clean, restingbp_median, cholesterol_median


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    encoded = df.copy()
    encoded["Sex"] = encoded["Sex"].replace({"M": 1, "F": 0})
    encoded["ExerciseAngina"] = encoded["ExerciseAngina"].replace({"Y": 1, "N": 0})
    encoded["ST_Slope"] = encoded["ST_Slope"].replace(SLOPE_MAPPING)
    return encoded


def apply_dummies(df: pd.DataFrame) -> pd.DataFrame:
    return pd.get_dummies(df, columns=["ChestPainType", "RestingECG"], drop_first=True)


def add_log_features(df: pd.DataFrame) -> pd.DataFrame:
    transformed = df.copy()
    transformed["Oldpeak_log"] = np.log1p(transformed["Oldpeak"])
    transformed["Cholesterol_log"] = np.log1p(transformed["Cholesterol"])
    transformed.drop(columns=["Oldpeak", "Cholesterol"], inplace=True, errors="ignore")
    return transformed


if __name__ == "__main__":
    main()
