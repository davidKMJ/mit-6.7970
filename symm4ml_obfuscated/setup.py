from setuptools import setup, find_packages
setup(
    name="symm4ml",
    version="2025.04.06",
    packages=find_packages(),
    package_data={"symm4ml": ["pyarmor_runtime_000000/*"]},
    include_package_data=True,
)
