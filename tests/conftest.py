"""Make modules in src/ and app/ importable; send all audit logging to a throw-away database."""
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "app"))

# Set before app/logger.py is imported, so tests (and AppTest runs) never write to logs/chatbot.db.
os.environ["ABC_LOG_DB"] = str(Path(tempfile.mkdtemp(prefix="abc_test_")) / "chatbot_test.db")
os.environ.setdefault("ABC_PII_SALT", "test-salt-not-used-in-production")
