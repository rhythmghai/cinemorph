"""
conftest.py — pytest path fix
Adds the project root (cinemorph/) to sys.path so `clip_rag` and `config`
are importable regardless of where pytest is invoked from.
"""
import sys
from pathlib import Path

# Insert project root at the front of sys.path
sys.path.insert(0, str(Path(__file__).parent))
