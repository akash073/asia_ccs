
import subprocess
import sys

SCRIPT = "quantum_yolo.py"
datasets = "MNIST"
for qubits in range(10, 0, -1):
    print(f"\n{'=' * 55}")
    print(f"TRAINING {datasets}: {qubits}-QUBIT MODELS")
    print(f"{'=' * 55}\n")

    command = [
        sys.executable, SCRIPT,
        "--datasets", datasets,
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
        print(f"FAILED: {datasets} {qubits} qubits")
        break
    else:
        print(f"COMPLETED: {datasets} {qubits} qubits")
