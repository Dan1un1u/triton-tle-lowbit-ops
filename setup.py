from setuptools import find_packages, setup

# Keep the original package importable by existing root-level replay scripts.
setup(packages=[*find_packages("src"), "w4a8"], package_dir={"": "src", "w4a8": "w4a8"})
