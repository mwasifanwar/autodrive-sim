from setuptools import setup, find_packages

setup(
    name="autodrive-sim",
    version="1.0.0",
    author="mwasifanwar",
    description="Autonomous Vehicle Simulation with Reinforcement Learning",
    packages=find_packages(),
    install_requires=[
        "torch>=1.9.0",
        "numpy>=1.21.0",
        "pygame>=2.0.0",
        "matplotlib>=3.3.0",
        "scipy>=1.7.0",
        "pyyaml>=5.4.0",
    ],
    python_requires=">=3.8",
)