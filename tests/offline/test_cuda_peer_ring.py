"""Exercise the ring workload's topology verdict through a CPU CUDA library."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


class PeerRingTests(unittest.TestCase):
    def test_capability_is_distinct_from_driver_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            probe = Path(directory) / "ring"
            source = ROOT / "tools/cuda_p2p_cyclic_read_stress.c"
            stub = Path(__file__).with_name("cuda_peer_ring_stub.c")
            cc = os.environ.get("CC", "cc")
            subprocess.run([cc, "-O2", str(source), "-ldl", "-o", str(probe)], check=True)
            subprocess.run([cc, "-shared", "-fPIC", "-O2", str(stub), "-o", str(probe.parent / "libcuda.so.1")],
                           check=True)
            for flag, code in ((None, 0), ("MISSING_RETURN_LINK", 217), ("QUERY_ERROR", 101), ("ENABLE_ERROR", 704)):
                with self.subTest(flag=flag):
                    env = {"LD_LIBRARY_PATH": directory}
                    if flag:
                        env[flag] = "1"
                    result = subprocess.run([str(probe)], capture_output=True, text=True, env=env)
                    report = json.loads(result.stdout)
                    self.assertEqual(report["rc"], code)
                    self.assertEqual(report["passed"], code == 0)
                    self.assertEqual(result.returncode, int(code != 0))
                    self.assertEqual(result.stderr.count("ring kernel launched"), 16 if code == 0 else 0)
                    if flag == "MISSING_RETURN_LINK":
                        self.assertIn("GPU 1 to GPU 0", result.stderr)
