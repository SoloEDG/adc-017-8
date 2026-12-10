#!/usr/bin/env python3
"""Acceptance verification for resumable segmented sequence training.

Implements the fixed acceptance load from the task:

  seed 17, 180 frames, 29 targets, 8 feature columns (vocab 9),
  the completed tail [73, 180) is confirmed and its frames released,
  recovery happens at the frame-73 boundary with only the 73-frame prefix.

The script drives the real ``python -m alignlab resume-*`` lifecycle in fresh
subprocesses (process replacement), injects interruption before and after a
segment publication, replays the same position from a second process, changes
the partition on resume, and checks every recovered model/report against an
uninterrupted full-frame training run item by item (in fact the checkpoint
bytes are identical). The numerical continuation of the remaining prefix is
timed over exactly five rounds; its median must be under 3 ms (persistence
I/O and process startup are excluded from that measurement).

Exit status is 0 only when every check passes.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from alignlab.data import Sample, encode_samples, read_samples  # noqa: E402
from alignlab.fixtures import long_sequence  # noqa: E402
from alignlab.train import Model, read_checkpoint, step, write_checkpoint  # noqa: E402
from alignlab import resume as R  # noqa: E402

SEED = 17
FRAMES = 180
TARGETS = 29
WIDTH = 8
VOCAB = 9
BOUNDARY = 73
RATE = 0.05
MOMENTUM = 0.8
TIMING_LIMIT_NS = 3_000_000  # 3 ms


class Report:
    def __init__(self):
        self.checks: list[dict] = []
        self.failures: list[str] = []

    def check(self, name: str, ok: bool, detail: str = "") -> bool:
        self.checks.append({"name": name, "ok": bool(ok), "detail": detail})
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {name}" + (f" -- {detail}" if detail else ""), flush=True)
        if not ok:
            self.failures.append(name)
        return ok


def ensure_native_lib() -> Path:
    lib = ROOT / "build" / "libctc.so"
    if not lib.exists():
        print(f"building native kernel at {lib} ...", flush=True)
        subprocess.run(["make", "-C", str(ROOT), "build/libctc.so"], check=True)
    return lib


def make_cli_runner(lib: Path):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["ALIGNLAB_CTC_LIB"] = str(lib)

    def cli(*args: str) -> dict:
        result = subprocess.run(
            [sys.executable, "-m", "alignlab", *args],
            cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=300,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"CLI failed: alignlab {' '.join(args)}\n"
                f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
            )
        lines = [line for line in result.stdout.strip().splitlines() if line.strip()]
        return json.loads(lines[-1])

    return cli


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", default=str(ROOT / "build" / "resume-verify"))
    args = parser.parse_args()

    report = Report()
    work = Path(args.work_dir)
    shutil.rmtree(work, ignore_errors=True)
    source_dir = work / "source"
    source_dir.mkdir(parents=True)

    lib = ensure_native_lib()
    cli = make_cli_runner(lib)

    # ------------------------------------------------------------------ load
    sample = long_sequence(SEED, FRAMES, TARGETS, WIDTH, VOCAB)
    report.check(
        "fixed workload dimensions",
        len(sample.frames) == FRAMES and len(sample.labels) == TARGETS
        and len(sample.frames[0]) == WIDTH and max(sample.labels) < VOCAB
        and all(len(row) == WIDTH for row in sample.frames),
        f"frames={len(sample.frames)} targets={len(sample.labels)} "
        f"width={len(sample.frames[0])} vocab={VOCAB} seed={SEED}",
    )

    full_path = work / "full.ndjson"
    full_path.write_bytes(encode_samples([sample]))
    full_source = source_dir / "sequence-full.ndjson"
    shutil.copyfile(full_path, full_source)

    front_sample = Sample(
        sample.key, tuple(sample.frames[:BOUNDARY]), sample.labels,
        sample.weight, sample.cohort,
    )
    front_bytes = encode_samples([front_sample])
    front_source = source_dir / "sequence-front73.ndjson"
    front_source.write_bytes(front_bytes)

    # The live source starts with all frames; the orchestrator releases the
    # tail after the ack is published (see scenario A below).
    live_source = source_dir / "sequence.ndjson"
    shutil.copyfile(full_source, live_source)

    # --------------------------------------------- continuous reference run
    state_a = work / "state-after-publish"
    init = cli(
        "resume-init", "--state-dir", str(state_a), "--dataset", str(full_path),
        "--seed", str(SEED), "--width", str(WIDTH), "--vocab", str(VOCAB),
        "--rate", str(RATE), "--momentum", str(MOMENTUM),
        "--boundary", str(BOUNDARY),
    )
    base_model = read_checkpoint(state_a / R.BASE_MODEL_NAME)
    report.check(
        "ticket binds parameter version and boundary",
        init["model_fingerprint"] == R.model_fingerprint(base_model)
        and init["partition"] == [{"lo": 0, "hi": BOUNDARY},
                                  {"lo": BOUNDARY, "hi": FRAMES}]
        and init["boundaries"] == [BOUNDARY],
        f"fingerprint={init['model_fingerprint'][:16]}...",
    )

    ref_model, ref_report = step(base_model, [sample], 1, RATE, MOMENTUM)
    ref_path = work / "ref-continuous-model.json"
    write_checkpoint(ref_path, ref_model)
    report.check(
        "continuous reference is feasible and advances one iteration",
        ref_model.iteration == 1 and ref_report["used"] == [sample.key]
        and ref_report["unreachable"] == [],
        f"loss={ref_report['loss']:.12f}",
    )

    # ============================ Scenario A: interruption AFTER publish ==
    print("\n== Scenario A: tail [73,180) published, then process replaced ==", flush=True)

    # Original worker process computes the tail envelope from the full source.
    ack_a_env = work / "ack-worker-A.json"
    emit_a = cli(
        "resume-confirm", "--state-dir", str(state_a),
        "--dataset", str(live_source), "--range", f"{BOUNDARY}:{FRAMES}",
        "--producer", "worker-A", "--emit", str(ack_a_env),
    )
    ack_id = emit_a["ack_id"]
    report.check("worker-A produced deterministic position ack",
                 ack_id == R.ack_identity(
                     sequence_id=sample.key,
                     model_fingerprint=R.model_fingerprint(base_model),
                     target_fingerprint=R.target_fingerprint(sample, VOCAB),
                     lo=BOUNDARY, hi=FRAMES),
                 ack_id)

    # Publication point: the confirmation becomes durable.
    sent_a = cli("resume-send", "--state-dir", str(state_a), "--ack-file", str(ack_a_env))
    report.check("segment successfully published (new ack)",
                 sent_a["new"] is True and sent_a["duplicate"] is False
                 and sent_a["ack_id"] == ack_id,
                 json.dumps(sent_a, ensure_ascii=False))
    ack_files = list((state_a / R.ACKS_DIRNAME).glob("ack-*.json"))
    report.check("exactly one durable confirmation file", len(ack_files) == 1,
                 str([p.name for p in ack_files]))

    # Same position reassigned to a DIFFERENT process (worker-B): it recomputes
    # the same deterministic result and sends it; ingestion must dedupe.
    ack_b_env = work / "ack-worker-B.json"
    cli(
        "resume-confirm", "--state-dir", str(state_a),
        "--dataset", str(live_source), "--range", f"{BOUNDARY}:{FRAMES}",
        "--producer", "worker-B", "--emit", str(ack_b_env),
    )
    sent_b = cli("resume-send", "--state-dir", str(state_a), "--ack-file", str(ack_b_env))
    report.check(
        "same position sent by replacement process is a duplicate",
        sent_b["duplicate"] is True and sent_b["new"] is False
        and sent_b["producer"] == "worker-A",
        json.dumps(sent_b, ensure_ascii=False),
    )
    replay_a = cli("resume-send", "--state-dir", str(state_a), "--ack-file", str(ack_a_env))
    report.check("replayed original confirmation is a duplicate",
                 replay_a["duplicate"] is True and replay_a["new"] is False)
    ack_files_after = list((state_a / R.ACKS_DIRNAME).glob("ack-*.json"))
    store = R.ConfirmationStore(state_a)
    report.check(
        "accumulated confirmation set unchanged after repeated sends",
        len(ack_files_after) == 1 and store.applied_ids() == [ack_id],
        f"applied={store.applied_ids()}",
    )

    # Source-side release of the completed tail: model the contract in-process
    # and physically replace the live source with the 73-frame prefix.
    partition_source = R.FramePartitionSource(sample)
    partition_source.release(BOUNDARY, FRAMES)
    try:
        partition_source.frames_for(BOUNDARY, FRAMES)
        released_unreadable = False
    except R.ReleasedFramesError:
        released_unreadable = True
    report.check("released tail frames are unreadable at the source",
                 released_unreadable)
    with open(live_source, "wb") as handle:
        handle.write(front_bytes)
    reread = next(read_samples(open(live_source, "rb")))
    report.check(
        "live source now retains only the unprocessed front segment",
        reread.key == sample.key and len(reread.frames) == BOUNDARY
        and list(reread.labels) == list(sample.labels),
        f"frames={len(reread.frames)} (boundary {BOUNDARY})",
    )

    # Replacement process resumes with only the front file + durable ack.
    final_default = work / "resumed-model.json"
    report_default = work / "resumed-report.json"
    summary_default = work / "resume-summary.json"
    run_default = cli(
        "resume-run", "--state-dir", str(state_a), "--source", str(live_source),
        "--save", str(final_default), "--report", str(report_default),
        "--summary", str(summary_default),
    )
    recovered_default = read_checkpoint(final_default)
    report.check("replacement process advances to iteration 1",
                 run_default["iteration"] == 1)
    report.check("resume used exactly the confirmed ack",
                 run_default["used_acks"] == [ack_id],
                 json.dumps(run_default["used_acks"]))
    report.check(
        "resume recomputed the [0,73) prefix with the segment chain",
        run_default["recomputed"] == [
            {"lo": 0, "hi": BOUNDARY, "partition": [0, BOUNDARY],
             "chain": "segment-kernel"}
        ],
        json.dumps(run_default["recomputed"], ensure_ascii=False),
    )
    report.check(
        "recovered parameters match continuous training item by item (==)",
        recovered_default == ref_model,
        f"max weight diff="
        f"{max(abs(a - b) for ra, rb in zip(recovered_default.weights, ref_model.weights) for a, b in zip(ra, rb))}",
    )
    report.check(
        "recovered report matches continuous report item by item",
        json.loads(report_default.read_text(encoding="utf-8")) == ref_report,
    )
    report.check(
        "resumed checkpoint bytes equal the continuous checkpoint bytes",
        final_default.read_bytes() == ref_path.read_bytes(),
    )

    # A further redelivery after release still cannot move the accumulator.
    post_release_replay = cli(
        "resume-send", "--state-dir", str(state_a), "--ack-file", str(ack_a_env)
    )
    report.check("post-release redelivery stays idempotent",
                 post_release_replay["duplicate"] is True)

    # ------------------------------ Changed time partition on replacement
    for split_text, tag, expected_cuts in (
        ("40", "split-40", [0, 40, BOUNDARY]),
        ("17,40,60", "split-multi", [0, 17, 40, 60, BOUNDARY]),
        ("1,72", "split-edges", [0, 1, 72, BOUNDARY]),
    ):
        split_model = work / f"resumed-model-{tag}.json"
        split_report = work / f"resumed-report-{tag}.json"
        run_split = cli(
            "resume-run", "--state-dir", str(state_a), "--source", str(live_source),
            "--split", split_text, "--save", str(split_model),
            "--report", str(split_report),
        )
        recovered_split = read_checkpoint(split_model)
        report.check(
            f"changed partition {split_text} still matches continuous exactly",
            recovered_split == ref_model
            and json.loads(split_report.read_text(encoding="utf-8")) == ref_report
            and run_split["recomputed"][0]["partition"] == expected_cuts,
            f"plan={run_split['recomputed'][0]['partition']}",
        )

    # ----------------- Timing: five rounds of the local numerical continuation
    ack_record = R.AckRecord.from_dict(
        json.loads((state_a / R.ACKS_DIRNAME / f"{ack_id}.json").read_text(encoding="utf-8"))
    )
    boundary_q = ack_record.boundary_q
    continuation_kwargs = dict(
        model=base_model, frames=sample.frames[:BOUNDARY], labels=sample.labels,
        lo=0, hi=BOUNDARY, total_frames=FRAMES, right_message=boundary_q,
    )
    R.continue_pending(**continuation_kwargs)  # warm-up outside the five rounds
    timing_runs_ns = []
    for _ in range(5):
        started = time.perf_counter_ns()
        R.continue_pending(**continuation_kwargs)
        timing_runs_ns.append(time.perf_counter_ns() - started)
    median_ns = statistics.median(timing_runs_ns)
    timing_pass = median_ns < TIMING_LIMIT_NS
    report.check(
        "remaining front segment numerical continuation median < 3 ms (5 rounds)",
        timing_pass,
        "runs_ms=" + json.dumps([round(t / 1e6, 4) for t in timing_runs_ns])
        + f" median_ms={median_ns / 1e6:.4f} limit_ms=3.0",
    )

    # ========================== Scenario B: interruption BEFORE publication ==
    print("\n== Scenario B: interruption before any segment is published ==", flush=True)
    state_b = work / "state-before-publish"
    cli(
        "resume-init", "--state-dir", str(state_b), "--dataset", str(full_path),
        "--seed", str(SEED), "--width", str(WIDTH), "--vocab", str(VOCAB),
        "--boundary", str(BOUNDARY),
    )
    ack_before = work / "ack-before-publication.json"
    cli(
        "resume-confirm", "--state-dir", str(state_b), "--dataset", str(full_path),
        "--range", f"{BOUNDARY}:{FRAMES}", "--producer", "worker-interrupted",
        "--emit", str(ack_before),
    )
    # The worker process is interrupted before resume-send; no ack may exist.
    report.check(
        "no confirmation published after pre-publication interruption",
        list((state_b / R.ACKS_DIRNAME).glob("ack-*.json")) == [],
        "acks directory empty",
    )
    leftover_temp = [p for p in state_b.rglob(".*.tmp*")]
    report.check("no partial publication temp files remain", not leftover_temp,
                 str([str(p) for p in leftover_temp]))

    final_before = work / "resumed-model-before.json"
    report_before = work / "resumed-report-before.json"
    run_before = cli(
        "resume-run", "--state-dir", str(state_b), "--source", str(full_path),
        "--save", str(final_before), "--report", str(report_before),
    )
    recovered_before = read_checkpoint(final_before)
    report.check(
        "pre-publication recovery reruns the retained full sequence and matches",
        run_before["used_acks"] == []
        and run_before["recomputed"][0]["chain"] == "full-kernel"
        and recovered_before == ref_model
        and json.loads(report_before.read_text(encoding="utf-8")) == ref_report,
        f"chain={run_before['recomputed'][0]['chain']}",
    )

    # ------------------------------------------------------------------ report
    all_passed = not report.failures
    verification = {
        "title": "resumable segmented training acceptance",
        "seed": SEED, "frames": FRAMES, "targets": TARGETS,
        "width": WIDTH, "vocab": VOCAB, "boundary": BOUNDARY,
        "rate": RATE, "momentum": MOMENTUM,
        "timing": {
            "runs_ns": timing_runs_ns,
            "median_ns": median_ns,
            "median_ms": median_ns / 1e6,
            "limit_ns": TIMING_LIMIT_NS,
            "limit_ms": TIMING_LIMIT_NS / 1e6,
            "pass": timing_pass,
            "excludes": ["persistence I/O", "process startup"],
        },
        "exact_match_with_continuous": all_passed and (
            read_checkpoint(final_default) == ref_model
        ),
        "checks": report.checks,
        "failures": report.failures,
        "all_passed": all_passed,
        "work_dir": str(work),
    }
    (work / "verification.json").write_text(
        json.dumps(verification, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n" + "=" * 72)
    print(f"timing median: {median_ns / 1e6:.4f} ms over 5 runs "
          f"(limit 3.0000 ms) -> {'PASS' if timing_pass else 'FAIL'}")
    print(f"checks: {len(report.checks) - len(report.failures)}/{len(report.checks)} passed")
    print(f"artifacts and full JSON report: {work / 'verification.json'}")
    print("VERIFICATION PASSED" if all_passed else f"VERIFICATION FAILED: {report.failures}")
    print(json.dumps({"all_passed": all_passed, "median_ms": round(median_ns / 1e6, 4),
                      "checks": len(report.checks), "failures": report.failures},
                     ensure_ascii=False))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
