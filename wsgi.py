"""WSGI entry point for PythonAnywhere.

The whole application lives in the single file app.py next to this file.
In the PythonAnywhere Web tab set:
    Source code:   /home/YOURUSER/rvc-studio
    WSGI file:     point it at this module's ``application``
Then reload the web app. Easiest path: run `python app.py setup` first —
it prints the exact snippet to paste. See docs/DEPLOYMENT_PYTHONANYWHERE.md.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import create_app  # noqa: E402

application = create_app()
