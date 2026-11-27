import sys
from pathlib import Path

# Append (not insert): src/streamlit.py would otherwise shadow the real `streamlit` package.
SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.append(str(SRC))
