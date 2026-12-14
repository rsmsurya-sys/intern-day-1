"""
api/index.py
------------
Vercel serverless entrypoint that exposes the Flask app from the root directory.
"""

import os
import sys

# Ensure the project root is on sys.path so app.py, database.py, and ml_model.py import cleanly
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from app import app
