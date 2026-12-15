from qiskit import QuantumCircuit
from qstep import QStep

qc = QuantumCircuit(2)
qc.h(0)
qc.cx(0, 1)

sim = QStep(qc)
print(sim.get_dirac_equation(2))
