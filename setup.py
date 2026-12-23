from setuptools import setup, find_packages

setup(
    name="qstep",
    version="0.1.1",
    description="Step-by-step Symbolic Quantum Circuit Simulator using SymPy",
    packages=find_packages(),
    install_requires=[
        "sympy",
        "qiskit"
    ],
)
