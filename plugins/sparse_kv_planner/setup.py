# SPDX-License-Identifier: MIT
import sys

from setuptools import Extension, setup

# The pure placement policy and the opt-out path also run without ROCm.
setup(
    ext_modules=[
        Extension(
            "mori_sparse_planner._aio",
            ["mori_sparse_planner/reader.cc"],
            extra_compile_args=["-std=c++17", "-O3", "-Wall", "-Wextra"],
        )
    ]
    if sys.platform.startswith("linux")
    else []
)
