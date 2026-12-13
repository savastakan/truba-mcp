"""Parsing, configuration and command-runner tests (no SLURM needed)."""

import json
import os
import subprocess
import tempfile
import unittest

from truba_mcp import util
from truba_mcp.config import deep_merge, load_config, strip_json_comments
from truba_mcp.runner import Cmd, Runner, RunnerError, check_allowed
from truba_mcp.slurm import Estimate, parse_kv_line
from truba_mcp.runner import CmdResult
from truba_mcp.tools import parse_lfs_quota

from tests.fake import LFS, make_cfg


class UtilTests(unittest.TestCase):
    def test_parse_duration(self):
        cases = {
            "2h": 7200, "90m": 5400, "1d": 86400, "1-12:00:00": 129600, "02:30:00": 9000, "45": 2700,
            "1h30m": 5400, "10:00": 600, "3-0": 259200, 30: 1800, "1.5h": 5400,
        }
        for text, seconds in cases.items():
            self.assertEqual(util.parse_duration(text), seconds, text)
        for text in ("", None, "UNLIMITED"):
            self.assertIsNone(util.parse_duration(text), text)
        for text in ("soon", "1x", "-5"):
            with self.assertRaises(ValueError, msg=text):
                util.parse_duration(text)

    def test_slurm_time_round_trip(self):
        self.assertEqual(util.fmt_slurm_time(7200), "02:00:00")
        self.assertEqual(util.fmt_slurm_time(3 * 86400), "3-00:00:00")
        self.assertEqual(util.fmt_slurm_time(93784), "1-02:04:00")  # rounded up to the minute, like sbatch
        self.assertEqual(util.parse_duration(util.fmt_slurm_time(93840)), 93840)
        self.assertEqual(util.fmt_slurm_time(None), "UNLIMITED")

    def test_memory(self):
        self.assertEqual(util.parse_mem_mb("64G"), 65536)
        self.assertEqual(util.parse_mem_mb("224000M"), 224000)
        self.assertEqual(util.parse_mem_mb("9000000K"), 9000000 / 1024.0)
        self.assertEqual(util.parse_mem_mb("2", default_unit="G"), 2048)
        self.assertIn("GB", util.fmt_mem(65536))

    def test_hostlist(self):
        self.assertEqual(util.expand_hostlist("kolyoz[1-3,7],akya12"), ["kolyoz1", "kolyoz2", "kolyoz3", "kolyoz7", "akya12"])
        self.assertEqual(util.expand_hostlist("n[01-03]"), ["n01", "n02", "n03"])
        self.assertEqual(util.expand_hostlist("(null)"), [])
        self.assertEqual(sorted(["n10", "n2", "n1"], key=util.natural_key), ["n1", "n2", "n10"])

    def test_gres(self):
        self.assertEqual(sum(util.parse_gres_gpus("gpu:4").values()), 4)
        self.assertEqual(sum(util.parse_gres_gpus("gpu:tesla:2(IDX:0-1)").values()), 2)
        self.assertEqual(sum(util.parse_gres_gpus("gpu:a100:3(S:0-1),gpu:v100:1").values()), 4)
        self.assertEqual(util.parse_gres_gpus("(null)"), {})

    def test_tres_and_table(self):
        tres = util.parse_tres("cpu=16,mem=224000M,node=1,gres/gpu=1")
        self.assertEqual(util.tres_int(tres, "gres/gpu"), 1)
        self.assertEqual(util.tres_int(tres, "missing"), 0)
        text = util.table(["A", "NUM"], [["x", 1], ["long", 22]], right=(1,))
        self.assertEqual(len(set(len(line) for line in text.splitlines())), 1)
        self.assertTrue(util.truncate("x" * 500, 100).startswith("x"))
        self.assertLess(len(util.truncate("x" * 5000, 300)), 600)


class SlurmParseTests(unittest.TestCase):
    def test_kv_line_keeps_spaces_and_odd_keys(self):
        rec = parse_kv_line("JobId=7 JobName=my job AllocNode:Sid=ui1:99 CPUs/Task=4 Reason=reboot : Not responding [root@x]")
        self.assertEqual(rec["JobName"], "my job")
        self.assertEqual(rec["AllocNode:Sid"], "ui1:99")
        self.assertEqual(rec["CPUs/Task"], "4")
        self.assertTrue(rec["Reason"].startswith("reboot : Not"))

    def test_estimate(self):
        import datetime
        now = datetime.datetime(2026, 1, 10, 12, 0, 0)
        ok = Estimate(["--partition=x"], CmdResult(["sbatch"], 0, "", "sbatch: Job 12 to start at 2026-01-10T14:30:00 using "
                      "16 processors on nodes kolyoz4 in partition kolyoz-cuda\n", "cuda", "h"), now)
        self.assertTrue(ok.ok)
        self.assertEqual((ok.wait_s, ok.cpus, ok.nodes, ok.partition), (9000, 16, "kolyoz4", "kolyoz-cuda"))
        bad = Estimate([], CmdResult(["sbatch"], 1, "", "sbatch: error: kural ihlali\nallocation failure: Invalid\n", "c", "h"), now)
        self.assertFalse(bad.ok)
        self.assertIn("kural ihlali", bad.error)

    def test_lfs_quota(self):
        quota = parse_lfs_quota(LFS)
        self.assertEqual(quota["files"], 990000)
        self.assertEqual(quota["files_limit"], 1200000)
        self.assertIsNone(parse_lfs_quota("lfs: command failed"))


class ConfigTests(unittest.TestCase):
    def test_jsonc(self):
        text = '{\n // comment\n "a": "http://x//y", /* block */ "b": [1, 2,],\n}'
        self.assertEqual(json.loads(strip_json_comments(text)), {"a": "http://x//y", "b": [1, 2]})

    def test_deep_merge(self):
        extra = {"a": {"b": 9}, "l": [2]}
        merged = deep_merge({"a": {"b": 1, "c": 2}, "l": [1]}, extra)
        self.assertEqual(merged, {"a": {"b": 9, "c": 2}, "l": [2]})
        merged["l"].append(3)
        self.assertEqual(extra["l"], [2])  # values are copied, not shared

    def test_defaults_are_not_shared_between_configs(self):
        first = make_cfg()
        first.set("advisor.max_options", 99)
        first.cluster("cuda")["exclude_nodes"].append("x1")
        second = make_cfg()
        self.assertNotEqual(second.get("advisor.max_options"), 99)
        self.assertEqual(second.cluster("cuda")["exclude_nodes"], [])

    def test_file_env_and_overrides(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "c.json")
            with open(path, "w") as handle:
                handle.write('{"advisor": {"objective": "start_soonest"}, // x\n "output": {"max_rows": 7}}')
            cfg = load_config(path=path, env={
                "TRUBA_MCP__output__max_rows": "9",
                "TRUBA_MCP__clusters__cuda__exclude_nodes": '["kolyoz31"]',
                "TRUBA_MCP_ALLOW_SUBMIT": "true",
            }, overrides={"advisor.max_options": 2})
        self.assertEqual(cfg.get("advisor.objective"), "start_soonest")
        self.assertEqual(cfg.get("output.max_rows"), 9)
        self.assertEqual(cfg.cluster("cuda")["exclude_nodes"], ["kolyoz31"])
        self.assertIs(cfg.get("permissions.allow_submit"), True)
        self.assertEqual(cfg.get("advisor.max_options"), 2)
        self.assertEqual(cfg.get("no.such.key", "d"), "d")

    def test_example_config_documents_every_default(self):
        from truba_mcp.config import DEFAULTS
        here = os.path.dirname(os.path.abspath(__file__))
        with open(os.path.join(here, "..", "examples", "config.example.jsonc"), encoding="utf-8") as handle:
            example = json.loads(strip_json_comments(handle.read()))
        self.assertEqual(example, DEFAULTS)

    def test_defaults_are_safe(self):
        cfg = make_cfg()
        for key in ("allow_submit", "allow_cancel", "allow_write"):
            self.assertIs(cfg.get("permissions." + key), False)
        self.assertIs(cfg.get("permissions.require_confirm"), True)

    def test_bad_values_warn(self):
        cfg = load_config(path="/nonexistent.json", env={}, overrides={"advisor.objective": "banana"})
        self.assertTrue(any("objective" in w for w in cfg.warnings))
        self.assertEqual(cfg.get("advisor.objective"), "finish_soonest")

    def test_broken_file_falls_back(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "c.json")
            with open(path, "w") as handle:
                handle.write("{not json")
            cfg = load_config(path=path, env={})
        self.assertTrue(cfg.warnings)
        self.assertEqual(cfg.get("advisor.objective"), "finish_soonest")


class RunnerTests(unittest.TestCase):
    def test_allow_list(self):
        for argv in (["squeue", "-u", "x"], ["scontrol", "show", "job", "1"], ["scontrol", "-d", "show", "node", "-o"],
                     ["sbatch", "--test-only", "--wrap=true"], ["sacctmgr", "-n", "show", "qos"]):
            check_allowed(Cmd(argv))
        for argv in (["rm", "-rf", "/"], ["scancel", "1"], ["sbatch", "job.sh"], ["scontrol", "update", "job=1"],
                     ["scontrol", "requeue", "1"], ["sacctmgr", "modify", "user"], ["bash", "-c", "x"], []):
            with self.assertRaises(RunnerError, msg=argv):
                check_allowed(Cmd(argv))
        check_allowed(Cmd(["scancel", "1"], mutating=True))
        check_allowed(Cmd(["sbatch", "job.sh"], mutating=True))
        with self.assertRaises(RunnerError):
            check_allowed(Cmd(["rm", "x"], mutating=True))

    def test_remote_framing_survives_banners_and_odd_output(self):
        runner = Runner(make_cfg())
        cmds = [Cmd(["printf", "a\\n@@fake 0 0 0 0\\nb"]), Cmd(["sh", "-c", "echo out; echo err >&2; exit 3"]),
                Cmd(["printf", "no newline; $(echo not-run) 'quoted'"])]
        script = runner.build_remote_script(cmds, "tok123")
        proc = subprocess.run(["bash", "-s"], input=b"echo '*** login banner ***'\n" + script.encode(),
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        parsed = Runner.parse_remote_output(proc.stdout, "tok123", len(cmds))
        self.assertEqual(parsed[0], (0, "a\n@@fake 0 0 0 0\nb", ""))
        self.assertEqual(parsed[1], (3, "out\n", "err\n"))
        self.assertEqual(parsed[2], (0, "no newline; $(echo not-run) 'quoted'", ""))

    def test_truncated_remote_output_is_reported_as_missing(self):
        parsed = Runner.parse_remote_output(b"banner\n@@tok 0 0 2 0\nhi\n@@tok 1 0 50", "tok", 2)
        self.assertEqual(parsed[0][1], "hi")
        self.assertNotIn(1, parsed)


if __name__ == "__main__":
    unittest.main()
