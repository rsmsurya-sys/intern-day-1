"""
ml_model.py
-----------
This file handles all Machine Learning logic for the Smart Todo Management System.
It uses:
- Pandas to load and inspect the sample CSV dataset.
- Scikit-learn (TfidfVectorizer and MultinomialNB) to train two simple
  text classification models:
    1. Priority Prediction Model (Low, Medium, High)
    2. Category Prediction Model (Study, Work, Personal, Project)
"""

import os
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


class TaskPredictor:
    """
    A beginner-friendly Machine Learning class that trains and runs
    Priority and Category prediction models on task text.
    """

    def __init__(self, dataset_path="data/tasks_dataset.csv"):
        """Initialize the predictor with the dataset file path and train models."""
        self.dataset_path = dataset_path

        # Vectorizers convert text descriptions into numerical word-importance features
        self.priority_vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.category_vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))

        # Naive Bayes classifiers (simple, fast, and great for small text datasets)
        self.priority_model = MultinomialNB()
        self.category_model = MultinomialNB()

        # Store training/testing results and accuracy metrics
        self.is_trained = False
        self.metrics = {
            "total_samples": 0,
            "train_samples": 0,
            "test_samples": 0,
            "priority_accuracy": 0.0,
            "category_accuracy": 0.0,
            "algorithm": "TF-IDF Vectorizer + Multinomial Naive Bayes",
            "explanation": "",
            "error": None,
        }
        self.dataset_preview = []

        # Train immediately when the object is created
        self.load_and_train()

    def load_and_train(self):
        """
        Load the CSV dataset using Pandas, split into training and testing sets,
        train both ML models, and calculate their accuracy scores.
        """
        try:
            if not os.path.exists(self.dataset_path):
                raise FileNotFoundError(
                    f"Dataset file not found at: {self.dataset_path}"
                )

            # 1. Load dataset with Pandas
            df = pd.read_csv(self.dataset_path)
            df = df.dropna(subset=["description", "priority", "category"])

            # Save a small preview (first 8 rows) to display in the ML Info page
            self.dataset_preview = df.head(8).to_dict(orient="records")

            X = df["description"].astype(str)
            y_priority = df["priority"].astype(str)
            y_category = df["category"].astype(str)

            # 2. Train-Test Split (80% for training, 20% for testing)
            X_train_p, X_test_p, y_train_p, y_test_p = train_test_split(
                X, y_priority, test_size=0.2, random_state=42, stratify=y_priority
            )
            X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
                X, y_category, test_size=0.2, random_state=42, stratify=y_category
            )

            # 3. Convert text into numeric vectors and train Priority model
            X_train_p_vec = self.priority_vectorizer.fit_transform(X_train_p)
            X_test_p_vec = self.priority_vectorizer.transform(X_test_p)
            self.priority_model.fit(X_train_p_vec, y_train_p)

            # Test Priority model and measure accuracy
            priority_preds = self.priority_model.predict(X_test_p_vec)
            priority_acc = accuracy_score(y_test_p, priority_preds) * 100

            # 4. Convert text into numeric vectors and train Category model
            X_train_c_vec = self.category_vectorizer.fit_transform(X_train_c)
            X_test_c_vec = self.category_vectorizer.transform(X_test_c)
            self.category_model.fit(X_train_c_vec, y_train_c)

            # Test Category model and measure accuracy
            category_preds = self.category_model.predict(X_test_c_vec)
            category_acc = accuracy_score(y_test_c, category_preds) * 100

            # 5. Re-fit on the full dataset? No, keep the train/test split models or
            #    keep metrics honest: here we keep the trained models and record the exact
            #    test-set accuracy so evaluation matches the active model.
            self.is_trained = True
            self.metrics = {
                "total_samples": len(df),
                "train_samples": len(X_train_p),
                "test_samples": len(X_test_p),
                "priority_accuracy": round(priority_acc, 2),
                "category_accuracy": round(category_acc, 2),
                "algorithm": "TF-IDF Vectorizer + Multinomial Naive Bayes",
                "explanation": (
                    "The dataset is split into 80% training data and 20% testing data. "
                    "TfidfVectorizer converts task descriptions into numerical word scores, "
                    "and MultinomialNB learns which words correspond to each priority "
                    "(Low, Medium, High) and category (Study, Work, Personal, Project). "
                    "Accuracy shows the percentage of unseen test tasks predicted correctly."
                ),
                "error": None,
            }
        except Exception as exc:
            self.is_trained = False
            self.metrics["error"] = f"ML Training Error: {str(exc)}"
            print(f"[ML Error] {exc}")

    def predict_priority(self, text):
        """
        Predict priority ('Low', 'Medium', or 'High') for a given task text.
        Returns a tuple: (predicted_label, confidence_percentage).
        """
        try:
            if not self.is_trained or not text or not text.strip():
                return "Medium", 0.0

            text_vec = self.priority_vectorizer.transform([text])
            prediction = self.priority_model.predict(text_vec)[0]
            probabilities = self.priority_model.predict_proba(text_vec)[0]
            confidence = round(float(max(probabilities)) * 100, 1)
            return str(prediction), confidence
        except Exception as exc:
            print(f"[ML Priority Prediction Error] {exc}")
            return "Medium", 0.0

    def predict_category(self, text):
        """
        Predict category ('Study', 'Work', 'Personal', or 'Project') for a task text.
        Returns a tuple: (predicted_label, confidence_percentage).
        """
        try:
            if not self.is_trained or not text or not text.strip():
                return "Personal", 0.0

            text_vec = self.category_vectorizer.transform([text])
            prediction = self.category_model.predict(text_vec)[0]
            probabilities = self.category_model.predict_proba(text_vec)[0]
            confidence = round(float(max(probabilities)) * 100, 1)
            return str(prediction), confidence
        except Exception as exc:
            print(f"[ML Category Prediction Error] {exc}")
            return "Personal", 0.0

    def predict_task(self, title, description):
        """
        Combine title and description to predict both Priority and Category.
        Returns a dictionary with prediction labels and confidence scores.
        """
        combined_text = f"{title or ''} {description or ''}".strip()
        predicted_priority, priority_conf = self.predict_priority(combined_text)
        predicted_category, category_conf = self.predict_category(combined_text)

        return {
            "predicted_priority": predicted_priority,
            "priority_confidence": priority_conf,
            "predicted_category": predicted_category,
            "category_confidence": category_conf,
        }
