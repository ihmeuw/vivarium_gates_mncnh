"""Make the verification tools importable for their tests.

The tools are development scaffolding for MIC-7876 and are not part of the
vivarium_gates_mncnh package. Run these tests with:

    pytest verification/mic-7876/tests -p no:cacheprovider -n0
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
