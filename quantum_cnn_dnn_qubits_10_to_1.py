
import subprocess
import sys

SCRIPT = "quantum_yolo.py"

for qubits in range(10, 0, -1):
    print(f"\n{'=' * 55}")
    print(f"TRAINING MNIST: {qubits}-QUBIT MODELS")
    print(f"{'=' * 55}\n")

    command = [
        sys.executable, SCRIPT,
        "--datasets", "MNIST",
        "--qubits", str(qubits),
        "--quantum-layers", "4",
        "--head-epochs", "5",
        "--finetune-epochs", "30",
        "--models", "quantum", "classical_bottleneck",
        "--checkpoint-dir",
        f"quantum_checkpoints/pretrained_{qubits}q",
        "--output-dir",
        f"evaluation_results/pretrained_{qubits}q",
    ]

    result = subprocess.run(command, check=False)

    if result.returncode != 0:
        print(f"FAILED: MNIST {qubits} qubits")
        break
    else:
        print(f"COMPLETED: MNIST {qubits} qubits")
