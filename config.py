from pathlib import Path

ROOT = Path(__file__).parent
DATA = ROOT / "data"
STORAGE = ROOT / "storage"
CACHE = STORAGE / "cache"
INDEXES = STORAGE / "indexes"
MODELS = ROOT / "models"
LOGS = ROOT / "logs"
DB_PATH = STORAGE / "legalcortex.db"
