"""Пакет с задачами. import_packages рекурсивно импортирует подпакеты -> выполняются их gym.register(...)."""

from isaaclab_tasks.utils import import_packages

_BLACKLIST_PKGS = ["utils", ".mdp"]
import_packages(__name__, _BLACKLIST_PKGS)
