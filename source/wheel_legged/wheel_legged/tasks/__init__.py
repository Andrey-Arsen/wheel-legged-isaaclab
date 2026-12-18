"""Package with the tasks.

import_packages imports every subpackage (currently only locomotion), and importing them
runs their gym.register(...) calls. The mdp and utils folders are skipped: they contain no tasks.
"""

from isaaclab_tasks.utils import import_packages

_BLACKLIST_PKGS = ["utils", ".mdp"]
import_packages(__name__, _BLACKLIST_PKGS)
