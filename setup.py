from setuptools import find_packages, setup

# Keep the original package importable by existing root-level replay scripts.
setup(
    packages=[*find_packages("src"), "qwen3_int8", "backends.hygon_bw1000", "backends.mthreads_s5000", "w4a8"],
    package_dir={"": "src", "w4a8": "w4a8"},
)
