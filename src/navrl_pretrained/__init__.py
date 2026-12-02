"""Upstream NavRL inference code, vendored unchanged.

The modules in this directory import each other by top-level name
(``from ppo import PPO`` in ``agent.py``), exactly as the upstream ``quick-demos``
folder was written. Putting this directory on ``sys.path`` keeps those imports
working without editing a single upstream line; see ``MODIFICATIONS.md``.
"""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
