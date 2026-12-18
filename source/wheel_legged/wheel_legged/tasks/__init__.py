"""Пакет с задачами.

import_packages импортирует все подпакеты (сейчас это только locomotion), и при импорте
выполняются их вызовы gym.register(...). Папки mdp и utils пропускаются: задач в них нет.
"""

from isaaclab_tasks.utils import import_packages

_BLACKLIST_PKGS = ["utils", ".mdp"]
import_packages(__name__, _BLACKLIST_PKGS)
