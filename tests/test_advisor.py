"""Advisor, linter and script generator against the synthetic cluster in tests/fake.py."""

import subprocess
import unittest

from truba_mcp.advisor import Request, detect_bad_nodes, parse_bad_node_markers
from truba_mcp.script import generate, lint, parse_sbatch_headers

from tests.fake import make_toolbox


def flag(option, name):
    for item in option.flags():
        if item.startswith("--%s=" % name):
            return item.split("=", 1)[1]
    return None


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        self.box = make_toolbox()
        self.snaps = self.box.slurm.snapshots()
        for snap in self.snaps.values():
            self.box.advisor.prepare(snap)

    def test_inventory(self):
        arf, cuda = self.snaps["arf"], self.snaps["cuda"]
        self.assertTrue(arf.ok and cuda.ok)
        self.assertEqual(len(cuda.nodes), 7)
        self.assertEqual(cuda.nodes["kolyoz4"].gpu_model, "H200")
        self.assertEqual(cuda.nodes["kolyoz2"].gpu_model, "H100")
        self.assertEqual(arf.nodes["akya3"].gpu_model, "V100")
        self.assertEqual(cuda.nodes["kolyoz2"].free_gpus, 2)
        self.assertFalse(arf.nodes["akya4"].in_service)
        self.assertEqual(arf.nodes["akya4"].free_gpus, 0)
        self.assertEqual(cuda.max_array_size, 100)

    def test_degraded_and_flaky_nodes_are_excluded(self):
        cuda = self.snaps["cuda"]
        self.assertTrue(cuda.nodes["kolyoz6"].degraded)       # 3 of 4 GPUs visible
        self.assertEqual(self.box.advisor.bad_nodes("cuda"), {"kolyoz7": self.box.advisor.bad_nodes("cuda")["kolyoz7"]})
        self.assertEqual(self.box.advisor.exclude_list(cuda, "kolyoz-cuda"), ["kolyoz6", "kolyoz7"])

    def test_stranded_gpus_are_not_counted_as_usable(self):
        rows = {r["gpu_model"]: r for r in self.box.advisor.inventory(self.snaps["arf"], "akya-cuda")}
        v100 = rows["V100"]
        # akya2 has 1 free GPU but 2 free cores (10 needed); akya3 has 2 GPUs and 20 cores
        self.assertEqual(v100["gpus_free"], 3)
        self.assertEqual(v100["gpus_free_usable"], 2)

    def test_account_limit(self):
        limit, used = self.box.advisor.cpu_limit(self.snaps["cuda"])
        self.assertEqual((limit, used), (32, 32))
        limit, _used = self.box.advisor.cpu_limit(self.snaps["arf"])
        self.assertEqual(limit, 224)


class RecommendTests(unittest.TestCase):
    def recommend(self, box=None, **kw):
        box = box or make_toolbox()
        kw.setdefault("time_s", 3600)
        result = box.advisor.recommend(Request(**kw), box.slurm.snapshots())
        return box, result

    def test_gpu_job_follows_partition_rules(self):
        _box, result = self.recommend(gpus=1)
        feasible = [o for o in result["options"] if o.feasible]
        self.assertTrue(feasible)
        best = feasible[0]
        self.assertEqual((best.cluster, best.partition), ("cuda", "kolyoz-cuda"))
        self.assertEqual(flag(best, "cpus-per-task"), "16")
        self.assertEqual(flag(best, "gres"), "gpu:1")
        self.assertEqual(flag(best, "nodes"), "1")
        self.assertEqual(flag(best, "exclude"), "kolyoz6,kolyoz7")
        self.assertFalse(any(f.startswith("--gpus") for f in best.flags()))
        akya = next(o for o in feasible if o.partition == "akya-cuda")
        self.assertEqual(flag(akya, "cpus-per-task"), "10")
        self.assertGreater(akya.time_s, 2.9 * 3600)          # scaled for the slower V100
        self.assertLessEqual(akya.time_s, 3.2 * 3600)
        self.assertIsNone(flag(akya, "exclude"))            # down nodes need no --exclude

    def test_scheduler_wait_drives_the_ranking(self):
        _box, fast = self.recommend(gpus=1)
        self.assertEqual(fast["options"][0].partition, "kolyoz-cuda")
        slow_box = make_toolbox(waits={"kolyoz-cuda": 3 * 86400, "debug": 60})
        _box, slow = self.recommend(slow_box, gpus=1)
        self.assertEqual(slow["options"][0].partition, "debug")
        self.assertEqual(slow["options"][0].wait_source, "scheduler")

    def test_min_gpu_memory_and_model_filters(self):
        _box, result = self.recommend(gpus=1, min_gpu_mem_gb=100)
        feasible = [o for o in result["options"] if o.feasible]
        self.assertTrue(feasible)
        self.assertTrue(all(o.gpu_model == "H200" for o in feasible))
        self.assertEqual(flag(feasible[0], "constraint"), "H200")
        _box, result = self.recommend(gpus=1, gpu_models=["V100"])
        self.assertTrue(all(o.gpu_model == "V100" for o in result["options"] if o.feasible))

    def test_request_beyond_account_limit_is_not_offered(self):
        _box, result = self.recommend(gpus=4)                 # 64 cores on kolyoz, account allows 32
        kolyoz = [o for o in result["options"] if o.partition == "kolyoz-cuda"]
        self.assertTrue(kolyoz)
        self.assertFalse(any(o.feasible for o in kolyoz))
        self.assertTrue(any("32" in " ".join(o.blockers) for o in kolyoz))

    def test_cpu_job(self):
        _box, result = self.recommend(cpus=8, mem_mb=16 * 1024)
        by_part = {o.partition: o for o in result["options"]}
        self.assertFalse(by_part["kolyoz-cuda"].feasible)     # GPU-only partition
        self.assertFalse(by_part["akya-cuda"].feasible)
        self.assertEqual(flag(by_part["orfoz"], "cpus-per-task"), "56")   # orfoz takes whole 56-core blocks
        self.assertEqual(flag(by_part["smp"], "cpus-per-task"), "8")
        self.assertEqual(next(o for o in result["options"] if o.feasible).partition, "smp")

    def test_long_job_needs_chaining_on_debug(self):
        _box, result = self.recommend(gpus=1, time_s=10 * 3600, partitions=["debug"])
        self.assertFalse(any(o.feasible for o in result["options"]))
        _box, result = self.recommend(gpus=1, time_s=10 * 3600, partitions=["debug"], allow_chain=True)
        chained = [o for o in result["options"] if o.feasible]
        self.assertTrue(chained)
        self.assertGreater(chained[0].segments, 1)
        self.assertLessEqual(chained[0].time_s, 4 * 3600)

    def test_objective_start_soonest(self):
        box = make_toolbox(waits={"kolyoz-cuda": 7200, "akya-cuda": 600})
        _box, result = self.recommend(box, gpus=1, objective="start_soonest", partitions=["kolyoz-cuda", "akya-cuda"])
        self.assertEqual(result["options"][0].partition, "akya-cuda")
        _box, result = self.recommend(box, gpus=1, objective="fastest_gpu", partitions=["kolyoz-cuda", "akya-cuda"])
        self.assertEqual(result["options"][0].partition, "kolyoz-cuda")

    def test_plan_spreads_jobs_and_respects_array_limit(self):
        box = make_toolbox(waits={"kolyoz-cuda": 600, "akya-cuda": 900, "debug": 900})
        _box, result = self.recommend(box, gpus=1, count=150)
        plan = result["plan"]
        self.assertEqual(sum(a["jobs"] for a in plan["assignments"]), 150)
        self.assertGreater(len(plan["assignments"]), 1)       # two concurrent GPUs on cuda are not enough
        for item in plan["assignments"]:
            if item["option"].cluster == "cuda":
                self.assertLessEqual(item["concurrent"], 2)   # 32 cores / 16 per GPU
            for array in item["array_flags"]:
                last = int(array.split("=")[1].split("%")[0].split("-")[-1])
                self.assertLess(last, 100)                      # MaxArraySize

    def test_time_sweep_finds_backfill_window(self):
        _box, result = self.recommend(gpus=1, partitions=["debug"])   # the fake scheduler backfills 30-minute jobs
        notes = " ".join(result["options"][0].notes)
        self.assertIn("backfill window", notes)
        self.assertIn("00:30:00", notes)
        box = make_toolbox(**{"advisor.time_sweep": False})
        _box, result = self.recommend(box, gpus=1, partitions=["debug"])
        self.assertNotIn("backfill window", " ".join(result["options"][0].notes))

    def test_without_scheduler_estimates_nothing_is_probed(self):
        box = make_toolbox(**{"advisor.use_test_only": False})
        _box, result = self.recommend(box, gpus=1)
        self.assertFalse([c for c in box.runner.calls if c[0] == "sbatch"])
        best = next(o for o in result["options"] if o.feasible)
        self.assertNotEqual(best.wait_source, "scheduler")

    def test_insight_about_own_queue(self):
        _box, result = self.recommend(gpus=1)
        self.assertTrue(any("32/32" in tip for tip in result["insights"]))


class BadNodeTests(unittest.TestCase):
    def test_marker_file(self):
        text = "cuda kolyoz9 77 2026-01-09T10:00:00 torch cannot use CUDA\ngarbage\narf akya9 78 2026-01-09T10:00:00 x\n"
        import datetime
        now = datetime.datetime(2026, 1, 10, 12, 0, 0)
        self.assertEqual(sorted(parse_bad_node_markers(text, "cuda", 7, now)), ["kolyoz9"])
        self.assertEqual(parse_bad_node_markers(text, "cuda", 0.5, now), {})   # older than the window

    def test_one_failure_is_not_enough(self):
        box = make_toolbox()
        jobs, _ = box.slurm.history("cuda", 7)
        found = detect_bad_nodes(jobs, {"quick_fail_seconds": 180, "min_failures": 2, "min_fail_ratio": 0.6})
        self.assertEqual(list(found), ["kolyoz7"])
        self.assertEqual(detect_bad_nodes(jobs, {"quick_fail_seconds": 180, "min_failures": 3, "min_fail_ratio": 0.6}), {})


BAD_SCRIPT = """#!/bin/bash
#SBATCH -p akya-cuda
#SBATCH -c 4
#SBATCH --gpus=1
#SBATCH --array=42,123,456
#SBATCH -o logs/%j.out
#SBATCH --exclude=kolyoz1
conda activate myenv
python train.py
"""

GOOD_SCRIPT = """#!/bin/bash
#SBATCH --partition=kolyoz-cuda
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --exclude=kolyoz6,kolyoz7
source /arf/sw/comp/python/miniconda3/etc/profile.d/conda.sh
conda activate /x/env
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
python -c "import torch; assert torch.cuda.is_available()"
python train.py
"""


class ScriptTests(unittest.TestCase):
    def setUp(self):
        self.box = make_toolbox()
        self.snaps = self.box.slurm.snapshots()

    def messages(self, text, level, workdir="/arf/scratch/tester/x"):
        report = lint(text, self.snaps, self.box.advisor, workdir)
        return report, " | ".join(f.message for f in report["findings"] if f.level == level)

    def test_header_parsing(self):
        options, _body = parse_sbatch_headers("#!/bin/bash\n#SBATCH -p a,b -c 4\n#SBATCH --time 1:00:00 # note\n"
                                              "#SBATCH -J 'my job'\necho hi\n#SBATCH --mem=9G\n")
        self.assertEqual(options["partition"], "a,b")
        self.assertEqual(options["cpus-per-task"], "4")
        self.assertEqual(options["time"], "1:00:00")
        self.assertEqual(options["job-name"], "my job")
        self.assertNotIn("mem", options)                      # #SBATCH after the first command is ignored by sbatch

    def test_bad_script(self):
        report, errors = self.messages(BAD_SCRIPT, "error", workdir="/home/tester/x")
        self.assertEqual(report["cluster"], "arf")
        for needle in ("--gpus", "no --time", "kolyoz1", "MaxArraySize", "/arf/scratch/", "10 cores"):
            self.assertIn(needle, errors)
        _report, warnings = self.messages(BAD_SCRIPT, "warning")
        self.assertIn("--nodes", warnings)
        self.assertIn("conda", warnings)

    def test_good_script(self):
        report, errors = self.messages(GOOD_SCRIPT, "error")
        self.assertEqual((report["cluster"], report["errors"], report["warnings"]), ("cuda", 0, 0), errors)

    def test_wrong_core_count_and_account_limit(self):
        _report, errors = self.messages(GOOD_SCRIPT.replace("--cpus-per-task=16", "--cpus-per-task=8"), "error")
        self.assertIn("16", errors)
        big = GOOD_SCRIPT.replace("--cpus-per-task=16", "--cpus-per-task=64").replace("gpu:1", "gpu:4")
        _report, errors = self.messages(big, "error")
        self.assertIn("32", errors)

    def test_unknown_partition_and_time_limit(self):
        report, errors = self.messages(GOOD_SCRIPT.replace("kolyoz-cuda", "palamut-cuda"), "error")
        self.assertIn("palamut-cuda", errors)
        self.assertIsNone(report["cluster"])
        _report, errors = self.messages(GOOD_SCRIPT.replace("02:00:00", "5-00:00:00"), "error")
        self.assertIn("3-00:00:00", errors)

    def generated(self, **spec):
        base = {"job_name": "t", "commands": ["python train.py"]}
        base.update(spec)
        flags = ["--partition=kolyoz-cuda", "--nodes=1", "--ntasks=1", "--cpus-per-task=16", "--gres=gpu:1",
                 "--time=01:00:00"]
        text = generate(base, dict(self.box.cfg.get("script")), flags, "cuda", "sbatch t.sh", [])
        proc = subprocess.run(["bash", "-n"], input=text.encode(), stderr=subprocess.PIPE)
        self.assertEqual(proc.returncode, 0, proc.stderr.decode())
        return text

    def test_generated_scripts_are_valid_bash_and_lint_clean(self):
        text = self.generated()
        self.assertTrue(text.startswith("#!/bin/bash\n#SBATCH"))
        self.assertIn("torch", text)                         # GPU sanity check is on for GPU jobs
        report = lint(text, self.snaps, self.box.advisor, "/arf/scratch/tester/x")
        self.assertEqual(report["errors"], 0, [f.message for f in report["findings"]])

    def test_generated_variants(self):
        text = self.generated(array_values=["a b", 7, "$(rm -rf x)"], array_throttle=2)
        self.assertIn("#SBATCH --array=0-2%2", text)
        self.assertIn("'$(rm -rf x)'", text)                 # values are quoted, never evaluated
        text = self.generated(commands=["python a.py", "python b.py", "python c.py"], pack=2)
        self.assertIn("CMDS=(", text)
        text = self.generated(requeue=True, signal_seconds=120)
        self.assertIn("#SBATCH --signal=B:USR1@120", text)
        self.assertIn("scontrol requeue", text)
        text = self.generated(gpu_sanity_check=False, env={"A_B": "it's"})
        self.assertNotIn("gpu_fail", text)
        self.assertIn("export A_B='it'\"'\"'s'", text)


if __name__ == "__main__":
    unittest.main()
