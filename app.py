from flask import Flask, render_template, request, redirect, session
from modules.evaluator import evaluate
from modules.diagnose import diagnose
import os
import uuid
from modules.loader import load_dataset
from modules.ai import get_explanation

app = Flask(__name__)
app.secret_key = "dev-secret"

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

def build_prompt(results, issues, problem_type):
    issue_text = "\n".join(issues)
    metrics = "\n".join([f"{k}: {v}" for k, v in results.items() if k not in ("confusion_matrix", "comparison")])

    return f"""
You are an expert ML engineer.

Problem type: {problem_type}

Metrics:
{metrics}

Issues:
{issue_text}

Explain in two parts:

1. Beginner (2-3 lines)
2. Technical (bullet points with fixes)

Keep it short and specific.
"""







@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        file = request.files["dataset"]

        if not file or file.filename == "":
            return "No file uploaded"

        file_id = str(uuid.uuid4())[:8]
        filepath = os.path.join(UPLOAD_FOLDER, f"{file_id}_{file.filename}")
        file.save(filepath)

        session["dataset_path"] = filepath

        df = load_dataset(filepath)

        return render_template("configure.html", columns=df.columns.tolist())

    return render_template("index.html")


@app.route("/evaluate", methods=["POST"])
def evaluate_route():
    target = request.form["target"]
    problem_type = request.form["problem_type"]

    dataset_path = session["dataset_path"]
    df = load_dataset(dataset_path)

    results = evaluate(df, target, problem_type)
    issues = diagnose(df, target, problem_type, results)

    prompt = build_prompt(results, issues, problem_type)
    explanation = get_explanation(prompt)

    return render_template(
        "results.html",
        results=results,
        issues=issues,
        explanation=explanation,
        problem_type=problem_type
    )


if __name__ == "__main__":
    app.run(debug=True)