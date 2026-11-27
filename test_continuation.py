"""Exercise scheduled continuation, failure, retry caps and Jebel project attribution offline."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


class ContinuationTests(unittest.TestCase):
    def simulate(self, rc, stage="pilot", attempt=1, gate=0):
        release = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fake = {
                "timeout":f"exit {rc}",
                "flock":"exit 0",
                "scontrol":"echo 'JobId=183 Account=lab QOS=normal Comment=project-identification'",
                "sbatch":'echo "$@" >> "$ARXIV_WORK/sbatch.args"; echo 987',
                "squeue":"exit 0",
                "py":f'''echo "$@" >> "$ARXIV_WORK/py.args"
case "$1" in pilot_gate.py) exit {gate} ;; *) exit 0 ;; esac'''}
            for name,script in fake.items():
                path = root/name
                path.write_text("#!/bin/sh\n"+script+"\n")
                path.chmod(0o700)
            env = dict(os.environ,PATH=f"{d}:"+os.environ["PATH"],ARXIV_WORK=d,
                       SLURM_JOB_ID="183",SLURM_JOB_PARTITION="a100",SLURM_JOB_END_TIME="2100000000",
                       ARXIV_PYTHON=str(root/"py"),ARXIV_DATA=d,ARXIV_RELEASE=str(release),
                       ARXIV_LAUNCHER=str(root/"submit.sh"))
            result = subprocess.run(["bash",str(release/"continue_stage.sh"),stage,str(attempt)],env=env,
                                    text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
            return result.returncode, {p.name:p.read_text() for p in [root/"sbatch.args",root/"py.args",
                                                                      root/"chain/events.tsv"] if p.exists()}
    def test_timeout_schedules_next_with_accounting(self):
        rc,files = self.simulate(124)
        self.assertEqual(rc,0)
        args = files["sbatch.args"]
        self.assertIn("--dependency=afterok:183",args)
        self.assertIn("--comment=project-identification",args)
        self.assertIn("--account=lab",args)
        self.assertIn("submit.sh pilot 2",args)
        self.assertIn("as job 987",files["events.tsv"])
    def test_terminal_failure_or_exhaustion(self):
        for rc,attempt,expected in [(1,1,1),(124,4,75)]:
            result,files = self.simulate(rc,attempt=attempt)
            self.assertEqual(result,expected)
            self.assertNotIn("sbatch.args",files)
    def test_pilot_gate_and_bundles(self):
        rc,files = self.simulate(0)
        self.assertEqual(rc,0)
        self.assertIn("submit.sh main 1",files["sbatch.args"])
        self.assertIn("--stage pilot",files["py.args"])
        rc,files = self.simulate(0,gate=3)
        self.assertEqual(rc,3)
        self.assertNotIn("sbatch.args",files)
        rc,files = self.simulate(0,stage="main")
        self.assertEqual(rc,0)
        self.assertNotIn("sbatch.args",files)
        self.assertIn("--check-frozen",files["py.args"])
        self.assertIn("--stage main",files["py.args"])
