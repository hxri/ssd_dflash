import sys
from pathlib import Path

# Allow tests to import as `ddtree_ssd` and `utils` without `pip install -e .`
sys.path.insert(0, str(Path(__file__).parent / "src"))
