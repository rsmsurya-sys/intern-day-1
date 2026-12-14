"""
database.py
-----------
This file manages all SQLite database operations for the Smart Todo System.
It uses a beginner-friendly DatabaseManager class with try-except error handling.

Tables created:
1. categories   - Stores task categories (Study, Work, Personal, Project, etc.)
2. tasks        - Stores task details and the AI/ML predictions
3. task_history - Logs task actions (Created, Updated, Completed, Reopened, Deleted)
"""

import sqlite3
from datetime import datetime


class DatabaseManager:
    """Handles SQLite connection, table creation, and CRUD operations."""

    def __init__(self, db_path="todo.db"):
        """Store database file path and initialize tables."""
        self.db_path = db_path
        self.initialize_database()

    def get_connection(self):
        """Create and return a SQLite database connection with Row access."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _current_timestamp(self):
        """Return the current date and time formatted as a readable string."""
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def initialize_database(self):
        """Create required tables and insert default categories if needed."""
        conn = self.get_connection()
        try:
            cursor = conn.cursor()

            # Table 1: Categories
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS categories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL UNIQUE,
                    description TEXT DEFAULT '',
                    created_at TEXT NOT NULL
                )
                """
            )

            # Table 2: Tasks (includes ML predicted priority and category)
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS tasks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    description TEXT NOT NULL,
                    priority TEXT NOT NULL,
                    category_id INTEGER,
                    category_name TEXT NOT NULL,
                    ml_predicted_priority TEXT NOT NULL,
                    ml_predicted_category TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'Pending',
                    due_date TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    completed_at TEXT DEFAULT '',
                    FOREIGN KEY (category_id) REFERENCES categories(id) ON DELETE SET NULL
                )
                """
            )

            # Table 3: Task History Log
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS task_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id INTEGER,
                    task_title TEXT NOT NULL,
                    action TEXT NOT NULL,
                    details TEXT DEFAULT '',
                    timestamp TEXT NOT NULL
                )
                """
            )

            # Seed default categories if the categories table is empty
            cursor.execute("SELECT COUNT(*) FROM categories")
            count = cursor.fetchone()[0]
            if count == 0:
                now = self._current_timestamp()
                default_categories = [
                    ("Study", "Exams, assignments, lectures, and reading", now),
                    ("Work", "Office tasks, meetings, and job deliverables", now),
                    ("Personal", "Errands, health, home, and daily life", now),
                    ("Project", "Coding, building apps, and capstone work", now),
                ]
                cursor.executemany(
                    "INSERT INTO categories (name, description, created_at) VALUES (?, ?, ?)",
                    default_categories,
                )

            conn.commit()
        except sqlite3.Error as exc:
            print(f"[Database Init Error] {exc}")
            raise
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # CATEGORY CRUD OPERATIONS
    # ------------------------------------------------------------------

    def get_all_categories(self):
        """Return all categories ordered alphabetically."""
        conn = self.get_connection()
        try:
            rows = conn.execute(
                "SELECT * FROM categories ORDER BY name ASC"
            ).fetchall()
            return [dict(row) for row in rows]
        except sqlite3.Error as exc:
            print(f"[Get Categories Error] {exc}")
            return []
        finally:
            conn.close()

    def get_category_by_id(self, category_id):
        """Fetch a single category by its ID."""
        conn = self.get_connection()
        try:
            row = conn.execute(
                "SELECT * FROM categories WHERE id = ?", (category_id,)
            ).fetchone()
            return dict(row) if row else None
        except sqlite3.Error as exc:
            print(f"[Get Category Error] {exc}")
            return None
        finally:
            conn.close()

    def get_category_by_name(self, name):
        """Fetch a single category by its name (case-insensitive)."""
        conn = self.get_connection()
        try:
            row = conn.execute(
                "SELECT * FROM categories WHERE LOWER(name) = LOWER(?)",
                (name.strip(),),
            ).fetchone()
            return dict(row) if row else None
        except sqlite3.Error as exc:
            print(f"[Get Category By Name Error] {exc}")
            return None
        finally:
            conn.close()

    def add_category(self, name, description=""):
        """Insert a new category. Returns (True, message) or (False, error_message)."""
        conn = self.get_connection()
        try:
            clean_name = name.strip()
            if not clean_name:
                return False, "Category name cannot be empty."

            now = self._current_timestamp()
            conn.execute(
                "INSERT INTO categories (name, description, created_at) VALUES (?, ?, ?)",
                (clean_name, description.strip(), now),
            )
            conn.commit()
            return True, f"Category '{clean_name}' added successfully."
        except sqlite3.IntegrityError:
            return False, f"Category '{name.strip()}' already exists."
        except sqlite3.Error as exc:
            return False, f"Database error while adding category: {exc}"
        finally:
            conn.close()

    def update_category(self, category_id, name, description=""):
        """Update an existing category's name and description."""
        conn = self.get_connection()
        try:
            clean_name = name.strip()
            if not clean_name:
                return False, "Category name cannot be empty."

            conn.execute(
                "UPDATE categories SET name = ?, description = ? WHERE id = ?",
                (clean_name, description.strip(), category_id),
            )
            # Keep existing tasks in sync with the renamed category
            conn.execute(
                "UPDATE tasks SET category_name = ? WHERE category_id = ?",
                (clean_name, category_id),
            )
            conn.commit()
            return True, f"Category updated to '{clean_name}'."
        except sqlite3.IntegrityError:
            return False, f"Another category with name '{name.strip()}' already exists."
        except sqlite3.Error as exc:
            return False, f"Database error while updating category: {exc}"
        finally:
            conn.close()

    def delete_category(self, category_id):
        """Delete a category by ID. Existing tasks keep their category_name text."""
        category = self.get_category_by_id(category_id)
        if not category:
            return False, "Category not found."
        conn = self.get_connection()
        try:
            conn.execute("DELETE FROM categories WHERE id = ?", (category_id,))
            conn.commit()
            return True, f"Category '{category['name']}' deleted."
        except sqlite3.Error as exc:
            return False, f"Database error while deleting category: {exc}"
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # TASK CRUD OPERATIONS
    # ------------------------------------------------------------------

    def get_all_tasks(self, status_filter=None, category_filter=None):
        """Return tasks filtered optionally by status or category_name."""
        conn = self.get_connection()
        try:
            query = "SELECT * FROM tasks WHERE 1=1"
            params = []

            if status_filter and status_filter != "All":
                query += " AND status = ?"
                params.append(status_filter)

            if category_filter and category_filter != "All":
                query += " AND category_name = ?"
                params.append(category_filter)

            query += " ORDER BY id DESC"

            rows = conn.execute(query, params).fetchall()
            return [dict(row) for row in rows]
        except sqlite3.Error as exc:
            print(f"[Get Tasks Error] {exc}")
            return []
        finally:
            conn.close()

    def get_task_by_id(self, task_id):
        """Return a single task dictionary by ID, or None if not found."""
        conn = self.get_connection()
        try:
            row = conn.execute(
                "SELECT * FROM tasks WHERE id = ?", (task_id,)
            ).fetchone()
            return dict(row) if row else None
        except sqlite3.Error as exc:
            print(f"[Get Task Error] {exc}")
            return None
        finally:
            conn.close()

    def add_task(
        self,
        title,
        description,
        priority,
        category_name,
        ml_predicted_priority,
        ml_predicted_category,
        due_date="",
    ):
        """Create a new task and record its creation in task_history."""
        clean_title = title.strip()
        clean_desc = description.strip()
        if not clean_title or not clean_desc:
            return False, "Both task title and description are required.", None

        now = self._current_timestamp()
        cat_record = self.get_category_by_name(category_name)
        category_id = cat_record["id"] if cat_record else None
        resolved_cat_name = cat_record["name"] if cat_record else category_name

        conn = self.get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO tasks (
                    title, description, priority, category_id, category_name,
                    ml_predicted_priority, ml_predicted_category,
                    status, due_date, created_at, updated_at, completed_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, 'Pending', ?, ?, ?, '')
                """,
                (
                    clean_title,
                    clean_desc,
                    priority,
                    category_id,
                    resolved_cat_name,
                    ml_predicted_priority,
                    ml_predicted_category,
                    due_date.strip(),
                    now,
                    now,
                ),
            )
            task_id = cursor.lastrowid
            conn.commit()
        except sqlite3.Error as exc:
            return False, f"Database error while adding task: {exc}", None
        finally:
            conn.close()

        self.log_history(
            task_id=task_id,
            task_title=clean_title,
            action="Created",
            details=(
                f"Priority: {priority} (ML: {ml_predicted_priority}), "
                f"Category: {resolved_cat_name} (ML: {ml_predicted_category})"
            ),
        )
        return True, "Task added successfully.", task_id

    def update_task(self, task_id, title, description, priority, category_name, status, due_date=""):
        """Update an existing task and log the change in task_history."""
        existing = self.get_task_by_id(task_id)
        if not existing:
            return False, "Task not found."

        clean_title = title.strip()
        clean_desc = description.strip()
        if not clean_title or not clean_desc:
            return False, "Both task title and description are required."

        now = self._current_timestamp()
        cat_record = self.get_category_by_name(category_name)
        category_id = cat_record["id"] if cat_record else None
        resolved_cat_name = cat_record["name"] if cat_record else category_name

        completed_at = existing["completed_at"]
        if status == "Completed" and not completed_at:
            completed_at = now
        elif status == "Pending":
            completed_at = ""

        conn = self.get_connection()
        try:
            conn.execute(
                """
                UPDATE tasks
                SET title = ?, description = ?, priority = ?,
                    category_id = ?, category_name = ?, status = ?,
                    due_date = ?, updated_at = ?, completed_at = ?
                WHERE id = ?
                """,
                (
                    clean_title,
                    clean_desc,
                    priority,
                    category_id,
                    resolved_cat_name,
                    status,
                    due_date.strip(),
                    now,
                    completed_at,
                    task_id,
                ),
            )
            conn.commit()
        except sqlite3.Error as exc:
            return False, f"Database error while updating task: {exc}"
        finally:
            conn.close()

        self.log_history(
            task_id=task_id,
            task_title=clean_title,
            action="Updated",
            details=f"Priority: {priority}, Category: {resolved_cat_name}, Status: {status}",
        )
        return True, "Task updated successfully."

    def mark_task_completed(self, task_id):
        """Mark a task as Completed and log it in task_history."""
        task = self.get_task_by_id(task_id)
        if not task:
            return False, "Task not found."

        now = self._current_timestamp()
        conn = self.get_connection()
        try:
            conn.execute(
                """
                UPDATE tasks
                SET status = 'Completed', updated_at = ?, completed_at = ?
                WHERE id = ?
                """,
                (now, now, task_id),
            )
            conn.commit()
        except sqlite3.Error as exc:
            return False, f"Database error while completing task: {exc}"
        finally:
            conn.close()

        self.log_history(
            task_id=task_id,
            task_title=task["title"],
            action="Completed",
            details=f"Completed task in category '{task['category_name']}'",
        )
        return True, f"Task '{task['title']}' marked as completed."

    def reopen_task(self, task_id):
        """Reopen a completed task back to Pending status."""
        task = self.get_task_by_id(task_id)
        if not task:
            return False, "Task not found."

        now = self._current_timestamp()
        conn = self.get_connection()
        try:
            conn.execute(
                """
                UPDATE tasks
                SET status = 'Pending', updated_at = ?, completed_at = ''
                WHERE id = ?
                """,
                (now, task_id),
            )
            conn.commit()
        except sqlite3.Error as exc:
            return False, f"Database error while reopening task: {exc}"
        finally:
            conn.close()

        self.log_history(
            task_id=task_id,
            task_title=task["title"],
            action="Reopened",
            details="Task status changed back to Pending",
        )
        return True, f"Task '{task['title']}' reopened."

    def delete_task(self, task_id):
        """Delete a task from the database and record the deletion in history."""
        task = self.get_task_by_id(task_id)
        if not task:
            return False, "Task not found."

        conn = self.get_connection()
        try:
            conn.execute("DELETE FROM tasks WHERE id = ?", (task_id,))
            conn.commit()
        except sqlite3.Error as exc:
            return False, f"Database error while deleting task: {exc}"
        finally:
            conn.close()

        self.log_history(
            task_id=task_id,
            task_title=task["title"],
            action="Deleted",
            details=f"Deleted task (Priority: {task['priority']}, Category: {task['category_name']})",
        )
        return True, f"Task '{task['title']}' deleted."

    # ------------------------------------------------------------------
    # TASK HISTORY OPERATIONS
    # ------------------------------------------------------------------

    def log_history(self, task_id, task_title, action, details=""):
        """Insert a history event into task_history."""
        conn = self.get_connection()
        try:
            now = self._current_timestamp()
            conn.execute(
                """
                INSERT INTO task_history (task_id, task_title, action, details, timestamp)
                VALUES (?, ?, ?, ?, ?)
                """,
                (task_id, task_title, action, details, now),
            )
            conn.commit()
        except sqlite3.Error as exc:
            print(f"[History Log Error] {exc}")
        finally:
            conn.close()

    def get_task_history(self):
        """Return all task history logs ordered from newest to oldest."""
        conn = self.get_connection()
        try:
            rows = conn.execute(
                "SELECT * FROM task_history ORDER BY id DESC"
            ).fetchall()
            return [dict(row) for row in rows]
        except sqlite3.Error as exc:
            print(f"[Get History Error] {exc}")
            return []
        finally:
            conn.close()

    def get_completed_tasks(self):
        """Return all tasks currently marked as Completed."""
        return self.get_all_tasks(status_filter="Completed")
