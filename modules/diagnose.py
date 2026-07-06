def diagnose(df, target, problem_type, results):
    issues = []

    train_score = results.get("train_score", 0)
    test_score = results.get("test_score", 0)
    gap = train_score - test_score

    if gap > 0.15:
        issues.append(f"⚠️ Overfitting: train={train_score}, test={test_score}")

    if test_score < 0.6:
        issues.append(f"❌ Low performance: test score {test_score}")

    if results["n_samples"] < 100:
        issues.append("⚠️ Too few samples")

    if df.isnull().mean().max() > 0.05:
        issues.append("⚠️ Missing values detected")

    if problem_type == "classification":
        if df[target].value_counts(normalize=True).max() > 0.8:
            issues.append("⚠️ Class imbalance detected")
    if results["n_features"] > 50:
       issues.append("⚠️ High number of features — may cause overfitting")

    if not issues:
        issues.append("✅ No major issues")

    return issues