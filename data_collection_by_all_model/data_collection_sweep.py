import os
import subprocess
import sys
from zipfile import Path
import hashlib
import os
import platform
import socket
import sys
import time
from pathlib import Path


os.environ["NUM_TEST_SAMPLES"] = "3" #000
os.environ["OTHER_VAR"] = "123"      # values must be strings

print(os.environ["NUM_TEST_SAMPLES"])          # value
print(os.environ.get("MISSING", "default"))



#subprocess.run([sys.executable, "classical_cnn.py"], check=True)
#subprocess.run([sys.executable, "classical_yolo.py"], check=True)

#subprocess.run([sys.executable, "quantum_cnn.py"], check=True)
subprocess.run([sys.executable, "quantum_yolo.py"], check=True)


