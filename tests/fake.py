"""A synthetic two-cluster TRUBA for tests: no SLURM, no SSH, no real user data."""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence

from truba_mcp.config import load_config
from truba_mcp.runner import Cmd, CmdResult, Runner
from truba_mcp.slurm import HIST_FIELDS, JOB_FIELDS, SEP

NOW = "2026-01-10T12:00:00"


def node(name: str, cpus: int, alloc: int, mem: int, amem: int, parts: str, feat: str, gres: str = "(null)",
         used: str = "gpu:0", state: str = "MIXED", reason: str = "") -> str:
    line = (
        "NodeName={n} Arch=x86_64 CoresPerSocket=20  CPUAlloc={a} CPUEfctv={c} CPUTot={c} CPULoad=1.50 "
        "AvailableFeatures={f} ActiveFeatures={f} Gres={g} GresDrain=N/A GresUsed={u} NodeAddr=10.0.0.9 "
        "NodeHostName={n} Version=23.02.5 OS=Linux 5.14.0-284.el9_2.x86_64 #1 SMP PREEMPT_DYNAMIC Tue May 9 "
        "17:09:15 UTC 2023  RealMemory={m} AllocMem={am} FreeMem=1000 Sockets=2 Boards=1 State={s} "
        "ThreadsPerCore=2 TmpDisk=0 Weight=1 Owner=N/A MCS_label=N/A Partitions={p}  "
        "BootTime=2026-01-01T00:00:00 SlurmdStartTime=2026-01-01T00:00:00 LastBusyTime=2026-01-09T00:00:00 "
        "ResumeAfterTime=None CfgTRES=cpu={c},mem={m}M,billing={c} AllocTRES=cpu={a} CapWatts=n/a"
    ).format(n=name, a=alloc, c=cpus, f=feat, g=gres, u=used, m=mem, am=amem, s=state, p=parts)
    if reason:
        line += " Reason=%s [root@2026-01-02T10:00:00]" % reason
    return line


def partition(name: str, nodes: str, max_time: str = "3-00:00:00", default: str = "NO", qos: str = "N/A",
              def_mem: int = 8500, max_mem: int = 9500, total_cpus: int = 100, total_nodes: int = 4) -> str:
    return (
        "PartitionName={n} AllowGroups=ALL AllowAccounts=ALL AllowQos=ALL AllocNodes=ALL Default={d} QoS={q} "
        "DefaultTime=00:02:00 DisableRootJobs=NO ExclusiveUser=NO GraceTime=0 Hidden=NO MaxNodes=UNLIMITED "
        "MaxTime={t} MinNodes=0 LLN=NO MaxCPUsPerNode=UNLIMITED MaxCPUsPerSocket=UNLIMITED Nodes={nodes} "
        "PriorityJobFactor=3000 PriorityTier=3000 RootOnly=NO ReqResv=NO OverSubscribe=NO OverTimeLimit=NONE "
        "PreemptMode=OFF State=UP TotalCPUs={tc} TotalNodes={tn} SelectTypeParameters=NONE JobDefaults=(null) "
        "DefMemPerCPU={dm} MaxMemPerCPU={mm} TRES=cpu={tc},mem=1000G,node={tn},billing={tc}"
    ).format(n=name, d=default, q=qos, t=max_time, nodes=nodes, tc=total_cpus, tn=total_nodes, dm=def_mem, mm=max_mem)


ARF_NODES = "\n".join([
    # akya: V100, 4 GPUs, 40 cores. akya1 full; akya2 has a free GPU but only 2 free cores (stranded)
    node("akya1", 40, 40, 384000, 340000, "debug,akya-cuda", "akya-cuda", "gpu:4", "gpu:4", "ALLOCATED"),
    node("akya2", 40, 38, 384000, 121536, "debug,akya-cuda", "akya-cuda", "gpu:4", "gpu:3"),
    node("akya3", 40, 20, 384000, 170000, "akya-cuda", "akya-cuda", "gpu:4", "gpu:2"),
    node("akya4", 40, 0, 384000, 0, "akya-cuda", "akya-cuda", "gpu:4", "gpu:0", "DOWN+DRAIN+NOT_RESPONDING",
         "reboot : Not responding"),
    node("orfoz1", 112, 112, 256000, 224000, "orfoz,debug", "orfoz,weka", state="ALLOCATED"),
    node("orfoz2", 112, 56, 256000, 112000, "orfoz,debug", "orfoz,weka"),
    node("orfoz3", 112, 0, 256000, 0, "orfoz,debug", "orfoz,weka", state="IDLE"),
    node("orkinos1", 224, 180, 4127980, 400000, "smp", "orkinos"),
])
ARF_PARTS = "\n".join([
    partition("orfoz", "orfoz[1-3]", default="YES", def_mem=2000, max_mem=2170, total_cpus=336, total_nodes=3),
    partition("debug", "akya[1-2],orfoz[1-3]", max_time="04:00:00", qos="debug", def_mem=2000, max_mem=2170),
    partition("smp", "orkinos1", def_mem=3400, max_mem=17000, total_cpus=224, total_nodes=1),
    partition("akya-cuda", "akya[1-4]", total_cpus=160),
])
CUDA_NODES = "\n".join([
    node("kolyoz1", 64, 64, 1031257, 896000, "kolyoz-cuda", "H100", "gpu:4", "gpu:4", "ALLOCATED"),
    node("kolyoz2", 64, 32, 1031257, 448000, "kolyoz-cuda", "H100", "gpu:4", "gpu:2"),
    node("kolyoz3", 64, 16, 1031257, 224000, "kolyoz-cuda", "H100", "gpu:4", "gpu:1"),
    node("kolyoz4", 64, 0, 1031257, 0, "kolyoz-cuda", "H200", "gpu:4", "gpu:0", "IDLE"),
    node("kolyoz5", 64, 0, 1031257, 0, "kolyoz-cuda", "H200", "gpu:4", "gpu:0", "IDLE"),
    node("kolyoz6", 64, 48, 1031257, 672000, "kolyoz-cuda", "H200", "gpu:3", "gpu:3"),  # degraded: 3 of 4 GPUs
    node("kolyoz7", 64, 32, 1031257, 448000, "kolyoz-cuda", "H200", "gpu:4", "gpu:2"),
])
CUDA_PARTS = partition("kolyoz-cuda", "kolyoz[1-7]", def_mem=14000, max_mem=16000, total_cpus=448, total_nodes=7)

CONFIG = """Configuration data as of 2026-01-10T12:00:00
AccountingStorageTRES   = cpu,mem,energy,node,billing,fs/disk,vmem,pages{gpu}
ClusterName             = {name}
MaxArraySize            = 100
PriorityWeightAge       = 1000
PriorityWeightFairShare = 0
PriorityWeightPartition = 100000
SchedulerParameters     = defer,bf_continue,bf_window=4320,bf_resolution=300
SLURM_VERSION           = 23.02.5
"""

QOS = "\n".join([
    "normal|0||||100||||||",
    "debug|0|||40|||||||",
    "akya-cuda|0|||8|||||||",
    "short|50|03:00:00|||||||||",
])


def squeue_line(**kw: str) -> str:
    base = {name: "" for name in JOB_FIELDS}
    base.update({"NumNodes": "1", "QOS": "normal", "Account": "proj1", "ArrayTaskID": "N/A", "StartTime": "N/A",
                 "EndTime": "N/A", "NodeList": "", "Feature": "(null)", "Dependency": "(null)"})
    base.update(kw)
    base.setdefault("ArrayJobID", base["JobID"])
    return SEP.join(base[name] for name in JOB_FIELDS)


CUDA_JOBS = "\n".join([
    squeue_line(JobID="5001", ArrayJobID="5001", Partition="kolyoz-cuda", State="RUNNING", TimeLimit="2:00:00",
                TimeUsed="30:00", TimeLeft="1:30:00", NumCPUs="16", **{"tres-per-node": "gres:gpu:1",
                "tres-alloc": "cpu=16,mem=224000M,node=1,billing=16,gres/gpu=1"}, Reason="None",
                StartTime="2026-01-10T11:30:00", SubmitTime="2026-01-10T11:00:00", EndTime="2026-01-10T13:30:00",
                NodeList="kolyoz2", WorkDir="/arf/scratch/tester/exp", Name="train-a", PriorityLong="200010"),
    squeue_line(JobID="5002", ArrayJobID="5002", Partition="kolyoz-cuda", State="RUNNING", TimeLimit="2:00:00",
                TimeUsed="10:00", TimeLeft="1:50:00", NumCPUs="16", **{"tres-per-node": "gres:gpu:1",
                "tres-alloc": "cpu=16,mem=224000M,node=1,billing=16,gres/gpu=1"}, Reason="None",
                StartTime="2026-01-10T11:50:00", SubmitTime="2026-01-10T11:00:00", EndTime="2026-01-10T13:50:00",
                NodeList="kolyoz3", WorkDir="/arf/scratch/tester/exp", Name="train-b", PriorityLong="200009"),
    squeue_line(JobID="5003", ArrayJobID="5003", ArrayTaskID="0-4%2", Partition="kolyoz-cuda", State="PENDING",
                TimeLimit="1:00:00", TimeUsed="0:00", TimeLeft="1:00:00", NumCPUs="16",
                **{"tres-per-node": "gres:gpu:1", "tres-alloc": "cpu=16,mem=224000M,node=1,billing=16,gres/gpu=1"},
                Reason="AssocGrpCpuLimit", SubmitTime="2026-01-10T11:05:00", WorkDir="/arf/scratch/tester/exp",
                Name="sweep", PriorityLong="200005"),
])

ASSOC_MGR_CUDA = """Current Association Manager state

Association Records

ClusterName=cuda Account=proj1 UserName= Partition= Priority=0 ID=9
    SharesRaw/Norm/Level/Factor=1/0.00/356/0.00
    ParentAccount=root(1) Lft=2364 DefAssoc=No
    GrpJobs=N(2) GrpJobsAccrue=N(1)
    GrpSubmitJobs=N(7) GrpWall=N(100.00)
    GrpTRES=cpu=32(32),mem=N(448000),energy=N(0),node=N(2),billing=N(32),gres/gpu=N(2)
    MaxJobs= MaxJobsAccrue= MaxSubmitJobs= MaxWallPJ=
    MaxTRESPJ=
ClusterName=cuda Account=proj1 UserName=tester(1000) Partition= Priority=0 ID=10
    ParentAccount= Lft=2365 DefAssoc=Yes
    GrpJobs=N(2) GrpJobsAccrue=N(1)
    GrpSubmitJobs=N(7) GrpWall=N(100.00)
    GrpTRES=cpu=N(32),mem=N(448000)
    MaxJobs= MaxJobsAccrue= MaxSubmitJobs= MaxWallPJ=
"""


def sacct_line(**kw: str) -> str:
    base = {name: "" for name in HIST_FIELDS}
    base.update({"ExitCode": "0:0", "QOS": "normal", "WorkDir": "/arf/scratch/tester/exp"})
    base.update(kw)
    base.setdefault("JobIDRaw", base["JobID"])
    return SEP.join(base[name] for name in HIST_FIELDS)


def hist_job(job_id: str, name: str, state: str, elapsed: int, limit_min: int, node: str, rss: str = "9000000K",
             cpu: str = "01:00:00", start: str = "2026-01-09T10:10:00", partition: str = "kolyoz-cuda") -> str:
    tres = "billing=16,cpu=16,gres/gpu=1,mem=224000M,node=1"
    rows = [sacct_line(JobID=job_id, JobName=name, Partition=partition, State=state, Submit="2026-01-09T10:00:00",
                       Start=start, End="2026-01-09T11:00:00", ElapsedRaw=str(elapsed), TimelimitRaw=str(limit_min),
                       AllocCPUS="16", ReqMem="224000M", AllocTRES=tres, ReqTRES=tres, NodeList=node, TotalCPU=cpu)]
    rows.append(sacct_line(JobID=job_id + ".batch", JobName="batch", State=state, ElapsedRaw=str(elapsed),
                           AllocCPUS="16", MaxRSS=rss, TotalCPU=cpu,
                           TRESUsageInAve="cpu=01:00:00,energy=0,mem=%s" % rss))
    return "\n".join(rows)


CUDA_HISTORY = "\n".join([
    hist_job("4001", "train", "COMPLETED", 1200, 480, "kolyoz2"),
    hist_job("4002", "train", "COMPLETED", 1500, 480, "kolyoz3"),
    hist_job("4003", "train", "COMPLETED", 1300, 480, "kolyoz4"),
    hist_job("4004", "probe", "FAILED", 20, 60, "kolyoz7"),
    hist_job("4005", "probe", "FAILED", 25, 60, "kolyoz7"),
    hist_job("4006", "probe", "COMPLETED", 900, 60, "kolyoz5"),
    hist_job("4007", "long", "TIMEOUT", 3600, 60, "kolyoz5"),
])

LFS = """Disk quotas for grp tester (gid 1000):
     Filesystem  kbytes   quota   limit   grace   files   quota   limit   grace
           /arf 341617212  2097152000 2147483648       -  990000  1000000 1200000       -
"""


class FakeRunner(Runner):
    """Runner whose clusters are 'local' and whose commands return canned text."""

    def __init__(self, cfg, waits: Optional[Dict[str, int]] = None, extra: Optional[Callable] = None):
        super().__init__(cfg)
        self.calls: List[List[str]] = []
        self.files: Dict[str, str] = {}
        # seconds until start, per partition, as reported by the fake scheduler
        self.waits = {"kolyoz-cuda": 600, "akya-cuda": 30 * 86400, "debug": 4 * 3600, "orfoz": 5 * 86400,
                      "smp": 3600}
        self.waits.update(waits or {})
        self.extra = extra

    def is_local(self, cluster: str) -> bool:
        return True

    def user(self, cluster: str) -> str:
        return "tester"

    def home(self, cluster: str) -> str:
        return "/home/tester"

    def _run_local(self, cluster: str, cmds: Sequence[Cmd]) -> List[CmdResult]:
        return [self._one(cluster, cmd) for cmd in cmds]

    def _one(self, cluster: str, cmd: Cmd) -> CmdResult:
        argv = cmd.argv
        self.calls.append(argv)
        rc, out, err = self.answer(cluster, argv)
        return CmdResult(argv, rc, out, err, cluster, "fake")

    def answer(self, cluster: str, argv: List[str]):
        if self.extra:
            hit = self.extra(cluster, argv)
            if hit is not None:
                return hit
        joined = " ".join(argv)
        if argv[0] == "date":
            return 0, NOW + "\n", ""
        if joined.startswith("scontrol -d show node"):
            return 0, ARF_NODES if cluster == "arf" else CUDA_NODES, ""
        if joined.startswith("scontrol show partition"):
            return 0, ARF_PARTS if cluster == "arf" else CUDA_PARTS, ""
        if joined.startswith("scontrol show config"):
            return 0, CONFIG.format(name=cluster, gpu=",gres/gpu" if cluster == "cuda" else ""), ""
        if joined.startswith("scontrol show reservation"):
            return 0, "No reservations in the system\n", ""
        if joined.startswith("scontrol show assoc_mgr"):
            return 0, ASSOC_MGR_CUDA if cluster == "cuda" else "", ""
        if joined.startswith("scontrol show job"):
            return 1, "", "slurm_load_jobs error: Invalid job id specified"
        if argv[0] == "squeue":
            return 0, CUDA_JOBS if cluster == "cuda" else "", ""
        if joined.startswith("sacctmgr -n -P show qos"):
            return 0, QOS, ""
        if argv[0] == "sacctmgr" and "user=tester" in argv:
            return 0, "proj1\n", ""
        if argv[0] == "sacctmgr":
            limit = "cpu=224" if cluster == "arf" else "cpu=32"
            return 0, "%s|proj1||%s||100||||\n%s|proj1|tester|||||||\n" % (cluster, limit, cluster), ""
        if argv[0] == "sacct":
            return 0, CUDA_HISTORY if cluster == "cuda" else "", ""
        if argv[0] == "sbatch" and "--test-only" in argv:
            return self.test_only(cluster, argv)
        if argv[0] == "tail":
            path = argv[-1]
            if path in self.files:
                return 0, self.files[path], ""
            return 1, "", "tail: cannot open '%s' for reading: No such file or directory" % path
        if argv[0] == "lfs":
            return 0, LFS, ""
        if argv[0] == "id":
            return 0, "tester\n", ""
        return 127, "", "fake: unhandled %s" % joined

    def test_only(self, cluster: str, argv: List[str]):
        opts = dict(a[2:].split("=", 1) for a in argv if a.startswith("--") and "=" in a)
        part = opts.get("partition", "orfoz").split(",")[0]
        cpus = int(opts.get("cpus-per-task", "1"))
        gpus = int(opts["gres"].split(":")[-1]) if "gres" in opts else 0
        per_gpu = {"kolyoz-cuda": 16, "akya-cuda": 10}.get(part)
        if per_gpu and gpus == 0:
            return 1, "", ("sbatch: error: %s kuyruguna sadece GPU talebi olan isler gonderilebilir.\n"
                           "allocation failure: Invalid generic resource (gres) specification\n" % part)
        if per_gpu and cpus != per_gpu * gpus:
            return 1, "", ("sbatch: error: %s kuyruguna gonderilen islerin cekirdek sayisi %d ve katlari olmalidir\n"
                           "allocation failure: CPU count specification invalid\n" % (part, per_gpu))
        wait = self.waits.get(part, 3600)
        if part == "debug" and "akya" in opts.get("constraint", "") and opts.get("time", "").startswith("00:30"):
            wait = 600  # a backfill window for short jobs
        import datetime
        start = datetime.datetime.strptime(NOW, "%Y-%m-%dT%H:%M:%S") + datetime.timedelta(seconds=wait)
        node_name = {"kolyoz-cuda": "kolyoz4", "akya-cuda": "akya3", "debug": "akya2", "smp": "orkinos1"}.get(part, "orfoz3")
        return 0, "", "sbatch: Job 9001 to start at %s using %d processors on nodes %s in partition %s\n" % (
            start.strftime("%Y-%m-%dT%H:%M:%S"), cpus, node_name, part)


def make_cfg(**overrides):
    return load_config(path="/nonexistent/truba-mcp.json", env={}, overrides=overrides or None)


def make_toolbox(waits: Optional[Dict[str, int]] = None, extra: Optional[Callable] = None, **overrides):
    from truba_mcp.advisor import Advisor
    from truba_mcp.slurm import Slurm
    from truba_mcp.tools import Toolbox

    cfg = make_cfg(**overrides)
    cfg.warnings[:] = []
    box = Toolbox(cfg)
    box.runner = FakeRunner(cfg, waits, extra)
    box.slurm = Slurm(cfg, box.runner)
    box.advisor = Advisor(cfg, box.slurm)
    return box
