import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import os
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, mean_absolute_error,
    mean_squared_error, r2_score
)


def evaluate(df, target, problem_type):
    df = df.dropna(subset=[target])
    df = df.sample(min(len(df), 10000), random_state=42)

    X = df.drop(columns=[target])
    y = df[target]

    # Convert categorical → numeric
    X = pd.get_dummies(X)

    # Fix: force any remaining object columns to numeric
    for col in X.select_dtypes(include='object').columns:
        X[col] = pd.to_numeric(X[col], errors='coerce')
    X = X.fillna(0)

    if problem_type == "classification":
        le = LabelEncoder()
        y = le.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # --- Define all 3 models ---
    if problem_type == "classification":
        models = {
            "Random Forest":       RandomForestClassifier(n_estimators=30, max_depth=10, random_state=42, n_jobs=-1),
            "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
            "KNN":                 KNeighborsClassifier(n_neighbors=5),
        }
        score_key = "accuracy"   # ✅ BUG FIX 1: define score_key BEFORE the loop
    else:
        models = {
            "Random Forest":   RandomForestRegressor(n_estimators=30, max_depth=10, random_state=42, n_jobs=-1),
            "Linear Regression": LinearRegression(),
            "KNN":             KNeighborsRegressor(n_neighbors=5),
        }
        score_key = "r2"         # ✅ BUG FIX 1: define score_key BEFORE the loop

    # --- Train & evaluate all models ---
    comparison = []
    best_model = None
    best_score = -999
    best_name  = ""
    best_pred  = None

    for name, model in models.items():
        try:
            model.fit(X_train, y_train)
            y_pred      = model.predict(X_test)
            train_score = round(model.score(X_train, y_train), 4)
            test_score  = round(model.score(X_test,  y_test),  4)

            row = {
                "name":        name,
                "train_score": train_score,
                "test_score":  test_score,
            }

            if problem_type == "classification":
                row.update({
                    "accuracy":  round(accuracy_score(y_test, y_pred), 4),
                    "precision": round(precision_score(y_test, y_pred, average="weighted", zero_division=0), 4),
                    "recall":    round(recall_score(y_test, y_pred,    average="weighted", zero_division=0), 4),
                    "f1":        round(f1_score(y_test, y_pred,        average="weighted", zero_division=0), 4),
                })
            else:
                row.update({
                    "mae":  round(mean_absolute_error(y_test, y_pred), 4),
                    "mse":  round(mean_squared_error(y_test,  y_pred), 4),
                    "rmse": round(np.sqrt(mean_squared_error(y_test, y_pred)), 4),
                    "r2":   round(r2_score(y_test, y_pred), 4),
                })

            comparison.append(row)

            if row[score_key] > best_score:
                best_score = row[score_key]
                best_model = model
                best_name  = name
                best_pred  = y_pred

        except Exception as e:
            comparison.append({"name": name, "error": str(e)})

    # ✅ BUG FIX 2: if ALL models failed, return a safe error dict instead of
    # crashing on best_model.score(...) with best_model = None
    if best_model is None:
        errors = "; ".join(r.get("error", "") for r in comparison)
        return {
            "model":       "None",
            "train_score": 0,
            "test_score":  0,
            "n_samples":   len(df),
            "n_features":  X.shape[1],
            "comparison":  comparison,
            "error":       f"All models failed: {errors}",
        }

    # --- Results dict (best model as the "main" result) ---
    results = {
        "model":       best_name,
        "train_score": round(best_model.score(X_train, y_train), 4),
        "test_score":  round(best_model.score(X_test,  y_test),  4),
        "n_samples":   len(df),
        "n_features":  X.shape[1],
        "comparison":  comparison,
    }

    if problem_type == "classification":
        cm = confusion_matrix(y_test, best_pred)
        results.update({
            "accuracy":         round(accuracy_score(y_test,  best_pred), 4),
            "precision":        round(precision_score(y_test, best_pred, average="weighted", zero_division=0), 4),
            "recall":           round(recall_score(y_test,    best_pred, average="weighted", zero_division=0), 4),
            "f1":               round(f1_score(y_test,        best_pred, average="weighted", zero_division=0), 4),
            "confusion_matrix": cm.tolist(),
        })
        save_confusion_matrix(cm)

    else:
        results.update({
            "mae":  round(mean_absolute_error(y_test, best_pred), 4),
            "mse":  round(mean_squared_error(y_test,  best_pred), 4),
            "rmse": round(np.sqrt(mean_squared_error(y_test, best_pred)), 4),
            "r2":   round(r2_score(y_test, best_pred), 4),
        })

    # --- Save comparison bar chart ---
    save_comparison_chart(comparison, problem_type)

    return results


def save_confusion_matrix(cm):
    os.makedirs("static", exist_ok=True)
    plt.figure(figsize=(5, 4))
    plt.imshow(cm, cmap="Blues")
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.colorbar()
    plt.tight_layout()
    plt.savefig("static/confusion_matrix.png")
    plt.close()


def save_comparison_chart(comparison, problem_type):
    os.makedirs("static", exist_ok=True)
    metric = "accuracy" if problem_type == "classification" else "r2"
    label  = "Accuracy" if problem_type == "classification" else "R² Score"

    # ✅ BUG FIX 3: models that errored have no metric key — filter them out
    # correctly so the chart still renders with however many succeeded
    valid  = [r for r in comparison if metric in r]
    names  = [r["name"]  for r in valid]
    scores = [r[metric]  for r in valid]
    colors = ["#2563eb", "#7c3aed", "#059669"]

    if not names:   # nothing to chart (all models failed)
        return

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(names, scores, color=colors[:len(names)], width=0.5, zorder=3)

    # ✅ BUG FIX 3b: regression R² can be negative — don't clamp y-axis to 0..1.05
    if problem_type == "regression":
        margin = max(abs(min(scores)) * 0.15, 0.1)
        ax.set_ylim(min(0, min(scores)) - margin, max(scores) + margin)
    else:
        ax.set_ylim(0, 1.05)

    ax.set_ylabel(label, fontsize=11)
    ax.set_title(f"Model Comparison — {label}", fontsize=13, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)

    for bar, score in zip(bars, scores):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{score:.4f}", ha="center", va="bottom", fontsize=10, fontweight="bold")

    plt.tight_layout()
    plt.savefig("static/comparison_chart.png", dpi=120)
    plt.close()