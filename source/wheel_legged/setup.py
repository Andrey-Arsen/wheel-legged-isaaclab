"""pip install -e source/wheel_legged"""

import os

import toml
from setuptools import setup

EXTENSION_PATH = os.path.dirname(os.path.realpath(__file__))
EXTENSION_TOML_DATA = toml.load(os.path.join(EXTENSION_PATH, "config", "extension.toml"))

setup(
    name="wheel_legged",
    packages=["wheel_legged"],
    version=EXTENSION_TOML_DATA["package"]["version"],
    description=EXTENSION_TOML_DATA["package"]["description"],
    install_requires=["psutil"],
    include_package_data=True,
    package_data={"wheel_legged": ["assets/urdf/*.urdf", "assets/meshes/*.stl"]},
    python_requires=">=3.10",
    zip_safe=False,
)
