from setuptools import find_packages, setup

# Include namespace packages used by frozen Qwen3 worker imports.
setup(
    packages=[*find_packages("src"), "qwen3_int8", "backends.hygon_bw1000", "backends.mthreads_s5000"],
    package_dir={"": "src"},
)
