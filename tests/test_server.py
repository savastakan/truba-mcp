"""Every tool end to end on the synthetic cluster, the safety gates, and the MCP protocol layer."""

import io
import json
import unittest

from truba_mcp import __version__
from truba_mcp.server import Server
from truba_mcp.tools import ToolError

from tests.fake import make_toolbox
from tests.test_advisor import BAD_SCRIPT, GOOD_SCRIPT

STATELESS = {"_meta": {"io.modelcontextprotocol/protocolVersion": "2026-07-28",
                       "io.modelcontextprotocol/clientCapabilities": {}}}


class ToolTests(unittest.TestCase):
    def setUp(self):
        self.box = make_toolbox()

    def test_read_only_tools_run(self):
        calls = {
            "truba_status": {},
            "truba_free": {"kind": "gpu", "min_gpus": 2},
            "truba_recommend": {"gpus": 1, "time": "2h", "count": 6},
            "truba_estimate": {"partition": "kolyoz-cuda", "gpus": 1, "times": [30, 120]},
            "truba_queue": {},
            "truba_history": {"days": 7},
            "truba_limits": {},
            "truba_nodes": {"cluster": "cuda"},
            "truba_script": {"gpus": 1, "time": "1h", "job_name": "demo", "commands": ["python train.py"]},
            "truba_validate": {"script": GOOD_SCRIPT, "workdir": "/arf/scratch/tester/x"},
            "truba_storage": {},
            "truba_config": {"action": "doctor"},
        }
        for name, args in calls.items():
            text, data = self.box.call(name, args)
            self.assertTrue(text.strip(), name)
            json.dumps(data, default=str)                     # structured result must be serialisable
        self.assertEqual(set(calls) | {"truba_job", "truba_logs"}, set(self.box.names()))

    def test_free_resources(self):
        text, data = self.box.call("truba_free", {"kind": "gpu"})
        self.assertIn("H200", text)
        rows = {(r["partition"], r["gpu_model"]): r for r in data["summary"]}
        self.assertEqual(rows[("kolyoz-cuda", "H200")]["gpus_free"], 8)   # two idle nodes; kolyoz6/7 are avoided
        self.assertEqual(rows[("kolyoz-cuda", "H100")]["gpus_free"], 5)

    def test_queue_explains_pending_reasons(self):
        text, data = self.box.call("truba_queue", {})
        self.assertIn("AssocGrpCpuLimit", text)
        self.assertIn("5003_[0-4%2]", text)
        self.assertEqual(len(data["jobs"]), 3)

    def test_recommend_text_has_ready_flags(self):
        text, data = self.box.call("truba_recommend", {"gpus": 1, "time": "2h"})
        self.assertIn("--partition=kolyoz-cuda", text)
        self.assertIn("--exclude=kolyoz6,kolyoz7", text)
        self.assertEqual(data["options"][0]["partition"], "kolyoz-cuda")

    def test_script_passes_its_own_lint_and_scheduler_check(self):
        _text, data = self.box.call("truba_script", {"gpus": 1, "time": "1h", "job_name": "demo",
                                                    "commands": ["python train.py"], "partition": "kolyoz-cuda"})
        self.assertTrue(data["scheduler_check"]["ok"])
        self.assertFalse([f for f in data["findings"] if f["level"] == "error"])
        self.assertIn("#SBATCH --cpus-per-task=16", data["script"])

    def test_validate_bad_script(self):
        text, data = self.box.call("truba_validate", {"script": BAD_SCRIPT, "workdir": "/arf/scratch/tester/x"})
        self.assertGreaterEqual(data["errors"], 4)
        self.assertNotIn("Ready to submit", text)

    def test_logs_and_job(self):
        def extra(cluster, argv):
            if argv[:3] == ["scontrol", "show", "job"] and cluster == "cuda":
                return 0, ("JobId=5001 JobName=train-a UserId=tester(1000) JobState=RUNNING Partition=kolyoz-cuda "
                           "RunTime=00:30:00 TimeLimit=02:00:00 NodeList=kolyoz2 StdOut=/arf/scratch/tester/exp/a.out "
                           "StdErr=/arf/scratch/tester/exp/a.out WorkDir=/arf/scratch/tester/exp"), ""
            return None
        box = make_toolbox(extra=extra)
        box.runner.files["/arf/scratch/tester/exp/a.out"] = "epoch 1\nepoch 2\n"
        text, _ = box.call("truba_logs", {"job_id": "5001"})
        self.assertIn("epoch 2", text)
        text, _ = box.call("truba_job", {"job_id": "5001"})
        self.assertIn("RUNNING", text)
        text, _ = box.call("truba_job", {"job_id": "4004"})  # finished job, from accounting
        self.assertIn("FAILED", text)

    def test_arguments_are_validated(self):
        for name, args in (
            ("truba_free", {"bogus": 1}),
            ("truba_recommend", {"gpus": 1, "time": "soon"}),
            ("truba_estimate", {}),
            ("truba_estimate", {"partition": "nope", "gpus": 1}),
            ("truba_job", {"job_id": "1; rm -rf /"}),
            ("truba_logs", {"path": "/etc/passwd"}),
            ("truba_logs", {"path": "/arf/../etc/passwd"}),
            ("truba_script", {"gpus": 1, "time": "1h", "job_name": "a b", "commands": ["x"]}),
            ("truba_nodes", {"cluster": "mars"}),
        ):
            with self.assertRaises(ToolError, msg="%s %s" % (name, args)):
                self.box.call(name, args)
        with self.assertRaises(KeyError):                         # the server turns this into -32602
            self.box.call("no_such_tool", {})

    def test_no_command_outside_the_allow_list_is_ever_run(self):
        from truba_mcp.runner import Cmd, check_allowed
        self.box.call("truba_recommend", {"gpus": 1, "time": "2h", "count": 3})
        self.box.call("truba_history", {})
        self.assertTrue(self.box.runner.calls)
        for argv in self.box.runner.calls:
            check_allowed(Cmd(argv))
            self.assertNotIn(argv[0], ("scancel", "mkdir"))
            if argv[0] == "sbatch":
                self.assertIn("--test-only", argv)


class GateTests(unittest.TestCase):
    def test_submit_and_cancel_are_off_by_default(self):
        box = make_toolbox()
        self.assertNotIn("truba_submit", box.names())
        self.assertNotIn("truba_cancel", box.names())
        for name, args in (("truba_submit", {"path": "/arf/scratch/tester/x/job.sh", "confirm": True}),
                           ("truba_cancel", {"job_ids": ["5001"], "cluster": "cuda", "confirm": True})):
            with self.assertRaises(ToolError) as ctx:
                box.call(name, args)
            self.assertIn("disabled", str(ctx.exception))
        self.assertFalse([c for c in box.runner.calls if c[0] in ("sbatch", "scancel")])

    def enabled(self):
        sent = []

        def extra(cluster, argv):
            if argv[0] == "sbatch" and "--test-only" not in argv:
                sent.append((cluster, argv))
                return 0, "777;cuda\n", ""
            if argv[0] == "scancel":
                sent.append((cluster, argv))
                return 0, "", ""
            return None
        box = make_toolbox(extra=extra, **{"permissions.allow_submit": True, "permissions.allow_cancel": True})
        box.runner.files["/arf/scratch/tester/x/good.sh"] = GOOD_SCRIPT
        box.runner.files["/arf/scratch/tester/x/bad.sh"] = BAD_SCRIPT
        return box, sent

    def test_submit_needs_confirmation_and_a_clean_script(self):
        box, sent = self.enabled()
        self.assertIn("truba_submit", box.names())
        with self.assertRaises(ToolError):
            box.call("truba_submit", {"path": "/arf/scratch/tester/x/good.sh"})
        with self.assertRaises(ToolError):
            box.call("truba_submit", {"path": "/arf/scratch/tester/x/good.sh", "confirm": "yes"})
        with self.assertRaises(ToolError) as ctx:
            box.call("truba_submit", {"path": "/arf/scratch/tester/x/bad.sh", "confirm": True})
        self.assertIn("not submitted", str(ctx.exception))
        with self.assertRaises(ToolError):
            box.call("truba_submit", {"path": "/arf/scratch/tester/x/good.sh", "confirm": True,
                                      "extra_flags": ["--wrap=rm -rf x"]})
        self.assertEqual(sent, [])
        text, data = box.call("truba_submit", {"path": "/arf/scratch/tester/x/good.sh", "confirm": True})
        self.assertEqual(data["job_id"], "777")
        self.assertEqual(sent, [("cuda", ["sbatch", "--parsable", "/arf/scratch/tester/x/good.sh"])])

    def test_cancel_only_touches_own_active_jobs(self):
        box, sent = self.enabled()
        with self.assertRaises(ToolError):
            box.call("truba_cancel", {"job_ids": ["5001"], "cluster": "cuda"})
        with self.assertRaises(ToolError):
            box.call("truba_cancel", {"job_ids": ["424242"], "cluster": "cuda", "confirm": True})
        with self.assertRaises(ToolError):
            box.call("truba_cancel", {"job_ids": ["5001 --user=other"], "cluster": "cuda", "confirm": True})
        self.assertEqual(sent, [])
        box.call("truba_cancel", {"job_ids": ["5001", "5003_2"], "cluster": "cuda", "confirm": True})
        self.assertEqual(sent, [("cuda", ["scancel", "-u", "tester", "5001", "5003_2"])])

    def test_tools_can_be_disabled(self):
        box = make_toolbox(**{"tools.disabled": ["truba_storage"]})
        self.assertNotIn("truba_storage", box.names())
        with self.assertRaises(ToolError):
            box.call("truba_storage", {})


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.box = make_toolbox()
        self.server = Server(self.box.cfg, self.box)

    def talk(self, *messages):
        stdin = io.StringIO("".join((m if isinstance(m, str) else json.dumps(m)) + "\n" for m in messages))
        stdout = io.StringIO()
        self.assertEqual(self.server.serve(stdin, stdout), 0)
        replies = [json.loads(line) for line in stdout.getvalue().splitlines()]
        return {reply.get("id"): reply for reply in replies}

    def test_handshake_and_tool_call(self):
        replies = self.talk(
            {"jsonrpc": "2.0", "id": 1, "method": "initialize",
             "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "0"}}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "truba_free", "arguments": {"kind": "gpu"}}},
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "truba_free", "arguments": {"x": 1}}},
            {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "nope"}},
            {"jsonrpc": "2.0", "id": 6, "method": "no/such"},
            {"jsonrpc": "2.0", "id": 7, "method": "ping"},
            "this is not json",
        )
        init = replies[1]["result"]
        self.assertEqual(init["protocolVersion"], "2025-06-18")
        self.assertEqual(init["serverInfo"]["version"], __version__)
        self.assertIn("tools", init["capabilities"])
        tools = replies[2]["result"]["tools"]
        self.assertEqual([t["name"] for t in tools], self.box.names())
        for tool in tools:
            self.assertEqual(tool["inputSchema"]["type"], "object")
            self.assertTrue(tool["description"])
            self.assertIs(tool["inputSchema"].get("additionalProperties"), False)
        self.assertIs(replies[3]["result"]["isError"], False)
        self.assertIn("H200", replies[3]["result"]["content"][0]["text"])
        self.assertIs(replies[4]["result"]["isError"], True)      # tool errors are results, not protocol errors
        self.assertEqual(replies[5]["error"]["code"], -32602)
        self.assertEqual(replies[6]["error"]["code"], -32601)
        self.assertEqual(replies[7]["result"], {})
        self.assertEqual(replies[None]["error"]["code"], -32700)
        self.assertEqual(len(replies), 8)                         # the notification got no reply

    def test_unknown_protocol_version_falls_back_to_latest_handshake(self):
        replies = self.talk({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                             "params": {"protocolVersion": "1999-01-01", "capabilities": {}}})
        self.assertEqual(replies[1]["result"]["protocolVersion"], "2025-11-25")

    def test_stateless_generation(self):
        replies = self.talk(
            {"jsonrpc": "2.0", "id": 1, "method": "server/discover", "params": STATELESS},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": STATELESS},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
             "params": dict(STATELESS, name="truba_limits", arguments={})},
            {"jsonrpc": "2.0", "id": 4, "method": "tools/list",
             "params": {"_meta": {"io.modelcontextprotocol/protocolVersion": "2031-01-01"}}},
        )
        discover = replies[1]["result"]
        self.assertEqual(discover["resultType"], "complete")
        self.assertIn("2026-07-28", discover["supportedVersions"])
        self.assertEqual(discover["_meta"]["io.modelcontextprotocol/serverInfo"]["name"], "truba-mcp")
        self.assertEqual(replies[2]["result"]["resultType"], "complete")
        self.assertIn("ttlMs", replies[2]["result"])
        self.assertEqual(replies[3]["result"]["resultType"], "complete")
        self.assertEqual(replies[4]["error"]["code"], -32022)
        self.assertEqual(replies[4]["error"]["data"]["requested"], "2031-01-01")

    def test_resources_and_prompts(self):
        replies = self.talk(
            {"jsonrpc": "2.0", "id": 1, "method": "resources/list"},
            {"jsonrpc": "2.0", "id": 2, "method": "resources/read", "params": {"uri": "truba://guide"}},
            {"jsonrpc": "2.0", "id": 3, "method": "resources/read", "params": {"uri": "truba://status"}},
            {"jsonrpc": "2.0", "id": 4, "method": "resources/read", "params": {"uri": "file:///etc/passwd"}},
            {"jsonrpc": "2.0", "id": 5, "method": "prompts/list"},
            {"jsonrpc": "2.0", "id": 6, "method": "prompts/get", "params": {"name": "why_pending"}},
            {"jsonrpc": "2.0", "id": 7, "method": "prompts/get", "params": {"name": "nope"}},
        )
        self.assertEqual(len(replies[1]["result"]["resources"]), 3)
        self.assertIn("truba_recommend", replies[2]["result"]["contents"][0]["text"])
        self.assertIn("kolyoz-cuda", replies[3]["result"]["contents"][0]["text"])
        self.assertEqual(replies[4]["error"]["code"], -32002)
        self.assertEqual(len(replies[5]["result"]["prompts"]), 3)
        self.assertEqual(replies[6]["result"]["messages"][0]["role"], "user")
        self.assertIn("error", replies[7])

    def test_output_format_and_structured_content(self):
        box = make_toolbox(**{"output.format": "json", "output.structured_content": True})
        result = Server(box.cfg, box).handle("tools/call", {"name": "truba_free", "arguments": {"kind": "gpu"}})
        self.assertIn("summary", json.loads(result["content"][0]["text"]))
        self.assertIn("summary", result["structuredContent"])

    def test_a_crashing_tool_does_not_kill_the_server(self):
        def extra(cluster, argv):
            if argv[0] == "scontrol":
                raise RuntimeError("boom")
            return None
        box = make_toolbox(extra=extra)
        server = Server(box.cfg, box)
        stdin = io.StringIO(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                        "params": {"name": "truba_status", "arguments": {}}}) + "\n" +
                            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "ping"}) + "\n")
        stdout = io.StringIO()
        with self.assertLogs("truba_mcp", level="ERROR"):
            server.serve(stdin, stdout)
        replies = {r["id"]: r for r in map(json.loads, stdout.getvalue().splitlines())}
        self.assertIn(2, replies)
        self.assertTrue(replies[1].get("error") or replies[1]["result"]["isError"])


if __name__ == "__main__":
    unittest.main()
