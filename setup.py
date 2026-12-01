from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

ext = Pybind11Extension(
    "pead._fastar",
    ["cpp/fastar.cpp"],
    cxx_std=17,
    extra_compile_args=["-O3"],
)

setup(
    name="pead",
    version="0.1.0",
    packages=["pead"],
    ext_modules=[ext],
    cmdclass={"build_ext": build_ext},
)
