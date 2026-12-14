"""
app.py
------
Main Flask application for the Beginner-Level AI-Based Smart Todo Management System.
Connects the frontend HTML templates with the SQLite DatabaseManager and
the Scikit-learn TaskPredictor.
"""

import os
from flask import Flask, render_template, request, redirect, url_for, flash, session
from database import DatabaseManager
from ml_model import TaskPredictor

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "templates"),
    static_folder=os.path.join(BASE_DIR, "static"),
)
app.secret_key = "smart_todo_beginner_secret_key"

# On Vercel serverless functions, only /tmp is writable for SQLite
if os.environ.get("VERCEL"):
    DB_PATH = "/tmp/todo.db"
else:
    DB_PATH = os.path.join(BASE_DIR, "todo.db")

DATASET_PATH = os.path.join(BASE_DIR, "data", "tasks_dataset.csv")

# Initialize SQLite database manager and ML predictor
db = DatabaseManager(DB_PATH)
predictor = TaskPredictor(DATASET_PATH)


@app.route("/")
def index():
    """
    Home / View Tasks page.
    Supports simple filtering by status (All/Pending/Completed) and category.
    Also displays the latest ML prediction result when a task was just added.
    """
    try:
        status_filter = request.args.get("status", "All")
        category_filter = request.args.get("category", "All")

        tasks = db.get_all_tasks(
            status_filter=status_filter, category_filter=category_filter
        )
        categories = db.get_all_categories()

        # Simple counts for plain-text summary
        all_tasks = db.get_all_tasks()
        total_count = len(all_tasks)
        pending_count = sum(1 for t in all_tasks if t["status"] == "Pending")
        completed_count = sum(1 for t in all_tasks if t["status"] == "Completed")

        # Retrieve and clear any recent ML prediction result from session
        last_ml_result = session.pop("last_ml_result", None)

        return render_template(
            "index.html",
            tasks=tasks,
            categories=categories,
            status_filter=status_filter,
            category_filter=category_filter,
            total_count=total_count,
            pending_count=pending_count,
            completed_count=completed_count,
            last_ml_result=last_ml_result,
            ml_metrics=predictor.metrics,
        )
    except Exception as exc:
        flash(f"Error loading tasks: {exc}", "error")
        return render_template(
            "index.html",
            tasks=[],
            categories=[],
            status_filter="All",
            category_filter="All",
            total_count=0,
            pending_count=0,
            completed_count=0,
            last_ml_result=None,
            ml_metrics=predictor.metrics,
        )


@app.route("/add", methods=["GET", "POST"])
def add_task():
    """
    Add Task page.
    - Clicking 'Predict with AI' runs the ML models and previews Priority & Category.
    - Clicking 'Add Task' saves the task along with ML predictions to SQLite.
    """
    categories = db.get_all_categories()
    form_data = {
        "title": "",
        "description": "",
        "due_date": "",
        "priority": "Auto",
        "category": "Auto",
    }
    prediction_preview = None

    if request.method == "POST":
        try:
            action = request.form.get("action", "save")
            title = request.form.get("title", "").strip()
            description = request.form.get("description", "").strip()
            due_date = request.form.get("due_date", "").strip()
            selected_priority = request.form.get("priority", "Auto")
            selected_category = request.form.get("category", "Auto")

            form_data = {
                "title": title,
                "description": description,
                "due_date": due_date,
                "priority": selected_priority,
                "category": selected_category,
            }

            if not title or not description:
                flash("Please enter both a Task Title and a Task Description.", "error")
                return render_template(
                    "add_task.html",
                    categories=categories,
                    form_data=form_data,
                    prediction_preview=prediction_preview,
                    ml_metrics=predictor.metrics,
                )

            # Run ML models on the task title and description
            ml_result = predictor.predict_task(title, description)

            if action == "predict":
                # Preview prediction results and pre-fill dropdowns with AI suggestions
                prediction_preview = ml_result
                form_data["priority"] = ml_result["predicted_priority"]
                form_data["category"] = ml_result["predicted_category"]
                flash("AI prediction generated! Review the results below and click 'Add Task' to save.", "info")
                return render_template(
                    "add_task.html",
                    categories=categories,
                    form_data=form_data,
                    prediction_preview=prediction_preview,
                    ml_metrics=predictor.metrics,
                )

            # Determine final Priority and Category (use ML prediction if 'Auto' is chosen)
            final_priority = (
                ml_result["predicted_priority"]
                if selected_priority == "Auto"
                else selected_priority
            )
            final_category = (
                ml_result["predicted_category"]
                if selected_category == "Auto"
                else selected_category
            )

            # Ensure the predicted category exists in categories table (if Auto was used)
            if not db.get_category_by_name(final_category):
                db.add_category(final_category, "Auto-created from ML prediction")

            success, message, _ = db.add_task(
                title=title,
                description=description,
                priority=final_priority,
                category_name=final_category,
                ml_predicted_priority=ml_result["predicted_priority"],
                ml_predicted_category=ml_result["predicted_category"],
                due_date=due_date,
            )

            if success:
                # Store ML prediction result in session to display on the Home page
                session["last_ml_result"] = {
                    "title": title,
                    "predicted_priority": ml_result["predicted_priority"],
                    "priority_confidence": ml_result["priority_confidence"],
                    "predicted_category": ml_result["predicted_category"],
                    "category_confidence": ml_result["category_confidence"],
                    "final_priority": final_priority,
                    "final_category": final_category,
                }
                flash(message, "success")
                return redirect(url_for("index"))

            flash(message, "error")
        except Exception as exc:
            flash(f"An error occurred while adding the task: {exc}", "error")

    return render_template(
        "add_task.html",
        categories=categories,
        form_data=form_data,
        prediction_preview=prediction_preview,
        ml_metrics=predictor.metrics,
    )


@app.route("/edit/<int:task_id>", methods=["GET", "POST"])
def edit_task(task_id):
    """Update Task page for editing task details, priority, category, or status."""
    try:
        task = db.get_task_by_id(task_id)
        if not task:
            flash("Task not found.", "error")
            return redirect(url_for("index"))

        categories = db.get_all_categories()
        prediction_preview = None

        if request.method == "POST":
            action = request.form.get("action", "save")
            title = request.form.get("title", "").strip()
            description = request.form.get("description", "").strip()
            priority = request.form.get("priority", task["priority"])
            category = request.form.get("category", task["category_name"])
            status = request.form.get("status", task["status"])
            due_date = request.form.get("due_date", "").strip()

            if action == "predict":
                ml_result = predictor.predict_task(title, description)
                prediction_preview = ml_result
                task["title"] = title
                task["description"] = description
                task["priority"] = ml_result["predicted_priority"]
                task["category_name"] = ml_result["predicted_category"]
                task["status"] = status
                task["due_date"] = due_date
                flash("AI prediction updated based on your edited description.", "info")
                return render_template(
                    "edit_task.html",
                    task=task,
                    categories=categories,
                    prediction_preview=prediction_preview,
                )

            success, message = db.update_task(
                task_id=task_id,
                title=title,
                description=description,
                priority=priority,
                category_name=category,
                status=status,
                due_date=due_date,
            )
            flash(message, "success" if success else "error")
            if success:
                return redirect(url_for("index"))

        return render_template(
            "edit_task.html",
            task=task,
            categories=categories,
            prediction_preview=prediction_preview,
        )
    except Exception as exc:
        flash(f"Error updating task: {exc}", "error")
        return redirect(url_for("index"))


@app.route("/complete/<int:task_id>", methods=["POST"])
def complete_task(task_id):
    """Mark a task as Completed."""
    try:
        success, message = db.mark_task_completed(task_id)
        flash(message, "success" if success else "error")
    except Exception as exc:
        flash(f"Error completing task: {exc}", "error")
    return redirect(url_for("index"))


@app.route("/reopen/<int:task_id>", methods=["POST"])
def reopen_task(task_id):
    """Reopen a Completed task back to Pending."""
    try:
        success, message = db.reopen_task(task_id)
        flash(message, "success" if success else "error")
    except Exception as exc:
        flash(f"Error reopening task: {exc}", "error")
    return redirect(url_for("index"))


@app.route("/delete/<int:task_id>", methods=["POST"])
def delete_task(task_id):
    """Delete a task permanently."""
    try:
        success, message = db.delete_task(task_id)
        flash(message, "success" if success else "error")
    except Exception as exc:
        flash(f"Error deleting task: {exc}", "error")
    return redirect(url_for("index"))


@app.route("/categories", methods=["GET", "POST"])
def categories():
    """Add and Manage Categories page."""
    try:
        if request.method == "POST":
            name = request.form.get("name", "")
            description = request.form.get("description", "")
            success, message = db.add_category(name, description)
            flash(message, "success" if success else "error")
            return redirect(url_for("categories"))

        all_categories = db.get_all_categories()
        return render_template("categories.html", categories=all_categories)
    except Exception as exc:
        flash(f"Error loading categories: {exc}", "error")
        return render_template("categories.html", categories=[])


@app.route("/categories/edit/<int:category_id>", methods=["GET", "POST"])
def edit_category(category_id):
    """Edit an existing category."""
    try:
        category = db.get_category_by_id(category_id)
        if not category:
            flash("Category not found.", "error")
            return redirect(url_for("categories"))

        if request.method == "POST":
            name = request.form.get("name", "")
            description = request.form.get("description", "")
            success, message = db.update_category(category_id, name, description)
            flash(message, "success" if success else "error")
            if success:
                return redirect(url_for("categories"))

        return render_template("edit_category.html", category=category)
    except Exception as exc:
        flash(f"Error editing category: {exc}", "error")
        return redirect(url_for("categories"))


@app.route("/categories/delete/<int:category_id>", methods=["POST"])
def delete_category(category_id):
    """Delete a category."""
    try:
        success, message = db.delete_category(category_id)
        flash(message, "success" if success else "error")
    except Exception as exc:
        flash(f"Error deleting category: {exc}", "error")
    return redirect(url_for("categories"))


@app.route("/history")
def history():
    """View Task History page (Completed Tasks + Activity Log)."""
    try:
        completed_tasks = db.get_completed_tasks()
        history_logs = db.get_task_history()
        return render_template(
            "history.html",
            completed_tasks=completed_tasks,
            history_logs=history_logs,
        )
    except Exception as exc:
        flash(f"Error loading task history: {exc}", "error")
        return render_template("history.html", completed_tasks=[], history_logs=[])


@app.route("/ml-info")
def ml_info():
    """Display ML Model Accuracy, Dataset Preview, and Explanation."""
    try:
        return render_template(
            "ml_info.html",
            metrics=predictor.metrics,
            dataset_preview=predictor.dataset_preview,
        )
    except Exception as exc:
        flash(f"Error loading ML model information: {exc}", "error")
        return render_template(
            "ml_info.html", metrics=predictor.metrics, dataset_preview=[]
        )


@app.route("/ml-info/retrain", methods=["POST"])
def retrain_model():
    """Retrain the ML models from the CSV dataset."""
    try:
        predictor.load_and_train()
        if predictor.is_trained:
            flash("Machine Learning models retrained successfully.", "success")
        else:
            flash(predictor.metrics.get("error", "Model training failed."), "error")
    except Exception as exc:
        flash(f"Error retraining ML model: {exc}", "error")
    return redirect(url_for("ml_info"))


if __name__ == "__main__":
    app.run(debug=True)
