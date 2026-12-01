"""Resolve the AI core independently of the process working directory."""

import sys
from app.config import MODEL_ROOT

if str(MODEL_ROOT) not in sys.path:
    sys.path.insert(0, str(MODEL_ROOT))
