"""Static knowledge: what SLURM states/reasons mean on TRUBA and what to do about them."""

from __future__ import annotations

from typing import Dict, Tuple

# reason -> (meaning, advice)
PENDING_REASONS: Dict[str, Tuple[str, str]] = {
    "Priority": (
        "Higher-priority jobs are ahead in the queue.",
        "Shorter --time and smaller requests get backfilled sooner; truba_recommend compares partitions.",
    ),
    "Resources": (
        "The job is next in line but the requested resources are not free yet.",
        "Check truba_free for a shape that fits right now (fewer GPUs/CPUs, shorter --time, other partition).",
    ),
    "AssocGrpCpuLimit": (
        "Your account's CPU limit (GrpTRES cpu) is fully used by your own running jobs.",
        "It starts automatically when one of your jobs ends. On GPU partitions the CPU limit caps concurrent "
        "GPUs (cores-per-GPU is fixed), so use the other cluster for extra parallelism or pack several runs "
        "onto one GPU (truba_script pack=N).",
    ),
    "AssocGrpGRES": ("Your account's GPU (GRES) limit is fully used.", "Wait for a running job or use another cluster."),
    "AssocGrpJobsLimit": ("Your account's running-job limit is reached.", "Wait, or merge work into fewer jobs."),
    "AssocGrpSubmitJobsLimit": ("Your account's submitted-job limit is reached.", "Use job arrays with %throttle or wait."),
    "AssocMaxJobsLimit": ("Your per-user running-job limit is reached.", "Wait, or pack work into fewer jobs."),
    "QOSMaxJobsPerUserLimit": (
        "The QoS per-user running-job cap is reached (8 on arf GPU partitions).",
        "Send the overflow to the other cluster, or pack several runs per job.",
    ),
    "QOSMaxSubmitJobPerUserLimit": ("The QoS per-user submit cap is reached.", "Use arrays with %throttle or wait."),
    "QOSMaxCpuPerUserLimit": ("The QoS per-user CPU cap is reached.", "Wait for a running job to finish."),
    "QOSGrpCpuLimit": ("The QoS group CPU cap is reached.", "Wait, or use another partition/QoS."),
    "QOSMaxWallDurationPerJobLimit": ("--time exceeds the QoS limit.", "Lower --time (scancel + resubmit)."),
    "PartitionTimeLimit": ("--time exceeds the partition limit.", "Lower --time; debug allows 4h, others 3 days."),
    "PartitionNodeLimit": ("The node count is outside the partition limits.", "Change --nodes."),
    "Dependency": ("Waiting for the job(s) it depends on.", "Nothing to do; it is released when they finish."),
    "DependencyNeverSatisfied": (
        "The dependency failed, so this job can never start.",
        "scancel it and resubmit after fixing the parent job.",
    ),
    "JobArrayTaskLimit": ("The array's %throttle limits how many tasks run at once.", "Raise the throttle with "
                          "`scontrol update JobId=<id> ArrayTaskThrottle=<n>` if limits allow."),
    "BeginTime": ("The job has a future --begin time (or was just requeued).", "It becomes eligible automatically."),
    "JobHeldUser": ("You (or a failed launch) put the job on hold.", "`scontrol release <id>`; if that fails, scancel and resubmit."),
    "JobHeldAdmin": ("An administrator holds the job.", "Contact TRUBA support."),
    "launch failed requeued held": (
        "The node failed to launch the job; SLURM requeued it and holds it.",
        "scancel and resubmit (release often fails); exclude the node if it repeats (truba_nodes view=problems).",
    ),
    "ReqNodeNotAvail": ("A requested node is down/drained/reserved.", "Drop --nodelist or wait; see truba_nodes."),
    "Reservation": ("Waiting for its reservation to start.", "Nothing to do."),
    "BadConstraints": ("No node satisfies the --constraint.", "Fix the constraint; truba_free lists node features."),
    "InvalidQOS": ("The QoS is not allowed for you/this partition.", "Remove --qos or pick a valid one (truba_limits)."),
    "InvalidAccount": ("The account is not valid on this cluster.", "Remove --account or fix it (truba_limits)."),
    "Nodes required for job are DOWN, DRAINED or reserved for jobs in higher priority partitions": (
        "The nodes this job needs are down or kept for higher-priority work.",
        "Remove node pinning or choose another partition.",
    ),
    "None": ("No blocking reason reported yet (the scheduler has not evaluated it).", "Check again in a minute."),
}

JOB_STATES: Dict[str, str] = {
    "OUT_OF_MEMORY": "The job exceeded its memory request; raise --mem (or CPUs, since memory is per-CPU capped).",
    "TIMEOUT": "The job hit its --time limit; raise --time or checkpoint and chain jobs.",
    "NODE_FAIL": "The node died; resubmit (jobs are requeued automatically only with --requeue).",
    "BOOT_FAIL": "The node failed to boot the job; resubmit and consider excluding the node.",
    "FAILED": "The job script exited non-zero; check the job log (truba_logs).",
    "CANCELLED": "Cancelled by the user or an administrator.",
    "PREEMPTED": "Preempted by a higher-priority job.",
    "DEADLINE": "The job could not finish before its --deadline.",
}


def explain_reason(reason: str) -> Tuple[str, str]:
    reason = (reason or "").strip()
    if reason in PENDING_REASONS:
        return PENDING_REASONS[reason]
    for key, value in PENDING_REASONS.items():
        if key.lower() in reason.lower():
            return value
    if reason.startswith("Assoc") or reason.startswith("QOS"):
        return ("An account/QoS limit blocks this job (%s)." % reason, "See truba_limits for the limit and your usage.")
    return ("SLURM reports: %s" % (reason or "no reason"), "See `scontrol show job <id>` via truba_job for details.")


SERVER_INSTRUCTIONS = """\
truba-mcp gives you live, read-only insight into TRUBA's SLURM clusters (arf: V100/P100 + CPU
partitions; cuda: H100/H200) and works out the best way to use them.

How to use it well:
- Start with truba_status for the big picture, or go straight to truba_recommend when the user
  describes a job (GPUs, walltime, how many runs). It asks the scheduler itself
  (sbatch --test-only, nothing is submitted) and ranks partitions by expected finish time.
- truba_free answers "what is free right now"; truba_queue explains why jobs are pending.
- truba_script writes a correct sbatch script for a chosen option; truba_validate lints an
  existing script against the partition rules before the user wastes a submission.
- truba_history turns past jobs into right-sizing advice (walltime, memory, bad nodes).
- Partition rules are strict (fixed cores per GPU, whole-socket CPU counts, /arf/scratch
  working dir on arf); always take flags from truba_recommend/truba_script, do not guess.
- Start estimates come from the scheduler's current plan: they are upper bounds that shrink
  when other jobs finish early. Say so when you quote them.
- truba_submit and truba_cancel exist only when the user enabled them in the config. Never
  submit or cancel jobs without the user's explicit approval in the conversation.
"""
