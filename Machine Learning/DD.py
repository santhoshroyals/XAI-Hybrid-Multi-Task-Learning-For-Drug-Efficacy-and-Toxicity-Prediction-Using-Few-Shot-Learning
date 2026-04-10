import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

FEATURES = ["Molecular Weight", "LogP", "HBA", "HBD", "TPSA"]
TOXICITY_ENDPOINTS = ["NR-AR", "NR-ER", "SR-MMP"]
TOXICITY_TARGET = "Toxicity"
TARGETS = ["Efficacy", TOXICITY_TARGET]


def load_and_prepare_data(base_dir: Path) -> tuple[pd.DataFrame, LabelEncoder]:
    chembl_path = base_dir / "archive" / "molecule_classification_dataset.csv"
    tox21_path = base_dir / "archive (1)" / "tox21.csv"

    chembl = pd.read_csv(chembl_path)
    tox21 = pd.read_csv(tox21_path)

    chembl.columns = chembl.columns.str.strip()
    tox21.columns = tox21.columns.str.strip()

    chembl = chembl.rename(columns={"smiles": "SMILES"})
    tox21 = tox21.rename(columns={"smiles": "SMILES"})

    if "Unnamed: 0" in chembl.columns:
        chembl = chembl.drop(columns=["Unnamed: 0"])

    chembl["SMILES"] = chembl["SMILES"].astype(str).str.strip()
    tox21["SMILES"] = tox21["SMILES"].astype(str).str.strip()

    merged = pd.merge(chembl, tox21, on="SMILES", how="inner")

    for col in FEATURES:
        merged[col] = pd.to_numeric(merged[col], errors="coerce")
    merged = merged.dropna(subset=FEATURES)

    label_encoder = LabelEncoder()
    merged["Protein"] = merged["Protein"].astype(str).str.strip()
    merged["Efficacy"] = label_encoder.fit_transform(merged["Protein"])

    for tox_col in TOXICITY_ENDPOINTS:
        merged[tox_col] = pd.to_numeric(merged[tox_col], errors="coerce").fillna(0.0)
        merged[tox_col] = (merged[tox_col] > 0).astype(int)
    merged[TOXICITY_TARGET] = merged[TOXICITY_ENDPOINTS].max(axis=1).astype(int)

    return merged, label_encoder


def evaluate_model(name: str, y_true: pd.DataFrame, y_pred: np.ndarray) -> tuple[dict, float]:
    per_target = {}
    for idx, col in enumerate(y_true.columns):
        per_target[col] = accuracy_score(y_true.iloc[:, idx], y_pred[:, idx])

    avg_acc = float(np.mean(list(per_target.values())))
    print(f"\n{name} accuracy by target:")
    for target, score in per_target.items():
        print(f"  {target}: {score:.3f}")
    print(f"  Average: {avg_acc:.3f}")
    return per_target, avg_acc


def categorize_drug(efficacy_pred: int, toxicity_pred: int) -> str:
    if efficacy_pred > 0 and toxicity_pred == 0:
        return "Best candidate (high efficacy, low toxicity)"
    if efficacy_pred > 0 and toxicity_pred > 0:
        return "Effective but toxic"
    if efficacy_pred == 0 and toxicity_pred == 0:
        return "Safe but ineffective"
    return "Poor candidate"


def build_lime_explanation(
    model: MultiOutputClassifier,
    x_train: pd.DataFrame,
    x_instance: pd.Series,
    feature_names: list[str],
    target_name: str,
    target_index: int,
) -> list[tuple[str, float]]:
    estimator = model.estimators_[target_index]
    class_names = [f"{target_name}=0", f"{target_name}=1"] if target_name != "Efficacy" else None

    explainer = LimeTabularExplainer(
        training_data=x_train.values,
        feature_names=feature_names,
        class_names=class_names,
        mode="classification",
    )
    exp = explainer.explain_instance(
        data_row=x_instance.values,
        predict_fn=estimator.predict_proba,
        num_features=len(feature_names),
    )
    return exp.as_list()


def normalized_shap_importance(shap_values, n_features: int) -> np.ndarray:
    if isinstance(shap_values, list):
        arr = np.stack([np.asarray(sv) for sv in shap_values], axis=0)
        mean_abs = np.mean(np.abs(arr), axis=(0, 1))
    else:
        arr = np.asarray(shap_values)
        if arr.ndim == 2:
            mean_abs = np.mean(np.abs(arr), axis=0)
        elif arr.ndim == 3:
            if arr.shape[1] == n_features:
                mean_abs = np.mean(np.abs(arr), axis=(0, 2))
            elif arr.shape[2] == n_features:
                mean_abs = np.mean(np.abs(arr), axis=(0, 1))
            elif arr.shape[0] == n_features:
                mean_abs = np.mean(np.abs(arr), axis=(1, 2))
            else:
                raise ValueError("Unable to identify feature axis in SHAP output.")
        else:
            raise ValueError(f"Unsupported SHAP output shape: {arr.shape}")

    return mean_abs / (mean_abs.sum() + 1e-12)


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    merged, label_encoder = load_and_prepare_data(base_dir)

    print("Merged dataset shape:", merged.shape)
    print("Efficacy classes (Protein labels):", list(label_encoder.classes_))

    x = merged[FEATURES]
    y = merged[TARGETS]

    class_counts = y["Efficacy"].value_counts()
    stratify_col = y["Efficacy"] if class_counts.min() >= 2 else None

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=stratify_col
    )

    rf_model = MultiOutputClassifier(
        RandomForestClassifier(n_estimators=300, random_state=42, class_weight="balanced")
    )
    dt_model = MultiOutputClassifier(
        DecisionTreeClassifier(random_state=42, class_weight="balanced")
    )

    rf_model.fit(x_train, y_train)
    dt_model.fit(x_train, y_train)

    rf_pred = rf_model.predict(x_test)
    dt_pred = dt_model.predict(x_test)

    print("\n===== MODEL COMPARISON =====")
    _, rf_avg = evaluate_model("Random Forest", y_test, rf_pred)
    _, dt_avg = evaluate_model("Decision Tree", y_test, dt_pred)

    best_model_name = "Random Forest" if rf_avg >= dt_avg else "Decision Tree"
    print(f"\nBest model by average accuracy: {best_model_name}")

    sample = x_test.iloc[[0]]
    sample_pred = rf_model.predict(sample)[0]

    efficacy_pred = int(sample_pred[0])
    toxicity_pred = int(sample_pred[1])
    drug_score = int(efficacy_pred - toxicity_pred)
    category = categorize_drug(efficacy_pred, toxicity_pred)

    print("\n===== SAMPLE DRUG BENEFIT-RISK =====")
    print("Sample descriptors:\n", sample.to_string(index=False))
    print("Predicted [Efficacy, Toxicity]:", sample_pred.tolist())
    print("Drug Score = Efficacy - Toxicity =", drug_score)
    print("Category:", category)

    print("\n===== RANDOM FOREST FEATURE IMPORTANCE (EFFICACY) =====")
    rf_importance = rf_model.estimators_[0].feature_importances_
    for feature, imp in zip(FEATURES, rf_importance):
        print(f"{feature}: {imp:.3f}")

    plt.figure(figsize=(8, 4))
    plt.bar(FEATURES, rf_importance)
    plt.title("Random Forest Feature Importance (Efficacy)")
    plt.tight_layout()
    plt.show()

    print("\n===== SHAP GLOBAL EXPLANATION (EFFICACY) =====")
    rf_efficacy_estimator = rf_model.estimators_[0]
    shap_explainer = shap.TreeExplainer(rf_efficacy_estimator)
    shap_values = shap_explainer.shap_values(x_test)
    try:
        shap.summary_plot(shap_values, x_test, feature_names=FEATURES)
    except Exception:
        # Fallback for environments where multiclass SHAP summary plotting can fail.
        shap.summary_plot(np.asarray(shap_values), x_test, feature_names=FEATURES)

    shap_norm = normalized_shap_importance(shap_values, len(FEATURES))

    print("Normalized SHAP contributions (sum=1):")
    for feature, val in zip(FEATURES, shap_norm):
        print(f"  {feature}: {val:.3f}")

    print("\n===== LIME LOCAL EXPLANATIONS =====")
    efficacy_lime = build_lime_explanation(
        model=rf_model,
        x_train=x_train,
        x_instance=x_test.iloc[0],
        feature_names=FEATURES,
        target_name="Efficacy",
        target_index=0,
    )
    toxicity_lime = build_lime_explanation(
        model=rf_model,
        x_train=x_train,
        x_instance=x_test.iloc[0],
        feature_names=FEATURES,
        target_name=TOXICITY_TARGET,
        target_index=1,
    )

    print("LIME (Efficacy) feature effects:")
    for rule, weight in efficacy_lime:
        direction = "increases" if weight > 0 else "decreases"
        print(f"  {rule}: {direction} prediction ({weight:.3f})")

    print("LIME (Toxicity) feature effects:")
    for rule, weight in toxicity_lime:
        direction = "increases" if weight > 0 else "decreases"
        print(f"  {rule}: {direction} prediction ({weight:.3f})")

    print("\n===== SHAP vs LIME =====")
    print("SHAP: global feature influence across test data.")
    print("LIME: local feature influence for one drug instance.")
    print("Together: global trust + instance-level interpretation.")


if __name__ == "__main__":
    main()
