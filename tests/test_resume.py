"""Tests for durable, idempotent frame-segmented sequence resumption."""
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time
import unittest

from alignlab.data import Sample, encode_samples, read_samples
from alignlab.fixtures import long_sequence
from alignlab.kernel import align, align_segment
from alignlab.train import Model, align_sample, read_checkpoint, step, write_checkpoint
from alignlab import resume as R

REPO_ROOT = Path(__file__).resolve().parent.parent


def small_sample():
    return Sample(
        "seg-a",
        (
            (0.5, 1.0, -0.2, 0.3),
            (-0.75, 0.5, 0.9, -0.1),
            (1.25, 0.25, -0.4, 0.6),
            (0.125, -0.625, 0.3, 0.8),
            (0.9, -0.2, 0.1, -0.7),
            (-0.3, 1.1, 0.4, 0.2),
            (0.2, -0.9, 1.0, -0.3),
            (0.7, 0.1, -0.5, 0.4),
        ),
        (1, 2, 1, 3),
        1.0,
        "field",
    )


class SegmentKernelTests(unittest.TestCase):
    def test_whole_segment_is_bit_identical_to_full_align(self):
        cases = [
            (small_sample(), 5),
            (long_sequence(), 9),
        ]
        for sample, vocab in cases:
            with self.subTest(key=sample.key):
                model = Model.initialize(len(sample.frames[0]), vocab, 17)
                logits = R.model_logits(model, sample.frames)
                expected = align(logits, sample.labels, vocab=vocab)
                got = align_segment(
                    logits, sample.labels, 0, len(sample.frames),
                    total_frames=len(sample.frames), gradients=True, vocab=vocab,
                )
                self.assertEqual(got.gradient, expected.gradient)
                self.assertEqual(got.posterior, expected.posterior)

    def test_split_partition_chains_boundary_messages_exactly(self):
        sample = small_sample()
        model = Model.initialize(4, 5, 17)
        full = align_sample(model, sample)
        frames = sample.frames
        logits = R.model_logits(model, frames)
        # Partition [0,3) + [3,8). The right segment's backward sweep from
        # the terminal seed yields Q[2], which seeds the left gradient pass;
        # the left forward pass yields alpha[2], which seeds the right one.
        right_back = align_segment(
            logits[3:], sample.labels, 3, 8,
            total_frames=8, gradients=False, backward=True, vocab=5,
        )
        left = align_segment(
            logits[:3], sample.labels, 0, 3,
            total_frames=8, right=right_back.backward_message,
            gradients=True, vocab=5,
        )
        right = align_segment(
            logits[3:], sample.labels, 3, 8,
            total_frames=8, left=left.forward_message,
            gradients=True, vocab=5,
        )
        rows = left.gradient + right.gradient
        self.assertEqual(rows, full.gradient)

    def test_continue_pending_with_changed_splits_matches_continuous(self):
        sample = long_sequence()
        model = Model.initialize(8, 9, 17)
        full = align_sample(model, sample)
        tail = align_segment(
            R.model_logits(model, sample.frames[73:]), sample.labels, 73, 180,
            total_frames=180, gradients=False, backward=True, vocab=9,
        )
        for splits in ((), (40,), (17, 40, 60)):
            with self.subTest(splits=splits):
                rows, terms = R.continue_pending(
                    model, sample.frames[:73], sample.labels,
                    lo=0, hi=73, total_frames=180,
                    right_message=tail.backward_message, splits=splits,
                )
                self.assertEqual(rows, full.gradient[:73])
                # Terms are the exact per-frame projection inputs and reduce
                # to the same tensor gradient as the continuous front slice.
                from alignlab.train import frame_projection_terms, project_gradient, reduce_terms
                front_sample = Sample(sample.key, sample.frames[:73], sample.labels)
                self.assertEqual(
                    terms, frame_projection_terms(model, front_sample, rows, 0, 73)
                )
                self.assertEqual(
                    reduce_terms(model, terms),
                    project_gradient(model, front_sample, full.gradient[:73]),
                )


class ResumeProtocolTests(unittest.TestCase):
    def setUp(self):
        self.sample = long_sequence()
        self.model = Model.initialize(8, 9, 17)
        self.ref_model, self.ref_report = step(self.model, [self.sample], 1)
        self.full_result = align_sample(self.model, self.sample)

    def _workspace(self, temp):
        state = Path(temp) / "state"
        ticket = R.create_ticket(state, self.sample, self.model, boundaries=[73])
        return state, ticket

    def test_after_publish_resume_matches_continuous_exactly(self):
        with tempfile.TemporaryDirectory() as temp:
            state, ticket = self._workspace(temp)
            ack = R.build_tail_ack(
                ticket, self.model, self.sample, self.full_result, 73, producer="worker-A"
            )
            store = R.ConfirmationStore(state)
            first = store.publish(ack)
            self.assertTrue(first.new)
            self.assertFalse(first.duplicate)

            # The source releases the confirmed tail; it is unreadable afterwards.
            source = R.FramePartitionSource(self.sample)
            source.release(73, 180)
            self.assertTrue(source.is_released(73, 180))
            with self.assertRaises(R.ReleasedFramesError):
                source.frames_for(73, 180)
            front = source.remaining_prefix(73)
            self.assertEqual(len(front.frames), 73)

            outcome = R.resume_sequence(state, front)
            self.assertEqual(outcome.model, self.ref_model)
            self.assertEqual(outcome.report, self.ref_report)
            self.assertEqual(outcome.ack_ids, [ack.ack_id])
            self.assertEqual(outcome.recomputed[0]["partition"], [0, 73])

            # Persisted checkpoint is byte-identical to a continuous checkpoint.
            final_path = Path(temp) / "final.json"
            ref_path = Path(temp) / "ref.json"
            write_checkpoint(final_path, outcome.model)
            write_checkpoint(ref_path, self.ref_model)
            self.assertEqual(final_path.read_bytes(), ref_path.read_bytes())

    def test_duplicate_confirmation_from_another_process_is_idempotent(self):
        with tempfile.TemporaryDirectory() as temp:
            state, ticket = self._workspace(temp)
            ack = R.build_tail_ack(
                ticket, self.model, self.sample, self.full_result, 73, producer="worker-A"
            )
            store = R.ConfirmationStore(state)
            self.assertTrue(store.publish(ack).new)

            # A second process (fresh store, same envelope recomputed by worker B)
            # sends the same position/result. The record on disk is unchanged.
            ack_b = R.build_tail_ack(
                ticket, self.model, self.sample, self.full_result, 73, producer="worker-B"
            )
            self.assertEqual(ack_b.ack_id, ack.ack_id)
            self.assertEqual(ack_b.payload_sha256, ack.payload_sha256)
            other_store = R.ConfirmationStore(state)
            duplicate = other_store.publish(ack_b)
            self.assertFalse(duplicate.new)
            self.assertTrue(duplicate.duplicate)
            self.assertEqual(duplicate.producer, "worker-A")

            # Replaying the original envelope is also a duplicate.
            replay = store.publish(ack)
            self.assertTrue(replay.duplicate)
            self.assertEqual(store.applied_ids(), [ack.ack_id])
            self.assertEqual(len(list((state / "acks").glob("ack-*.json"))), 1)

            front = self.sample.__class__(
                self.sample.key, tuple(self.sample.frames[:73]),
                self.sample.labels, self.sample.weight, self.sample.cohort,
            )
            outcome = R.resume_sequence(state, front)
            self.assertEqual(outcome.model, self.ref_model)
            self.assertEqual(outcome.report, self.ref_report)
            self.assertEqual(outcome.duplicates, [])

    def test_changed_partition_after_replacement_matches_exactly(self):
        with tempfile.TemporaryDirectory() as temp:
            state, ticket = self._workspace(temp)
            ack = R.build_tail_ack(
                ticket, self.model, self.sample, self.full_result, 73, producer="worker-A"
            )
            R.ConfirmationStore(state).publish(ack)
            front = self.sample.__class__(
                self.sample.key, tuple(self.sample.frames[:73]),
                self.sample.labels, self.sample.weight, self.sample.cohort,
            )
            for splits in ((40,), (17, 40, 60), (1, 72)):
                with self.subTest(splits=splits):
                    outcome = R.resume_sequence(state, front, splits=splits)
                    self.assertEqual(outcome.model, self.ref_model)
                    self.assertEqual(outcome.report, self.ref_report)
                    self.assertEqual(outcome.recomputed[0]["partition"],
                                     [0, *sorted(splits), 73])

    def test_interruption_before_publication_reruns_full_sequence(self):
        with tempfile.TemporaryDirectory() as temp:
            state, ticket = self._workspace(temp)
            # Worker computed the tail envelope but never published it.
            ack = R.build_tail_ack(
                ticket, self.model, self.sample, self.full_result, 73, producer="worker-A"
            )
            envelope = Path(temp) / "ack-before.json"
            R.atomic_json_write(envelope, ack.to_dict())
            self.assertEqual(list((state / "acks").glob("ack-*.json")), [])

            # Source still retains every frame (release happens after publish).
            outcome = R.resume_sequence(state, self.sample)
            self.assertEqual(outcome.ack_ids, [])
            self.assertEqual(outcome.recomputed[0]["chain"], "full-kernel")
            self.assertEqual(outcome.model, self.ref_model)
            self.assertEqual(outcome.report, self.ref_report)

    def test_parameter_version_target_and_boundary_must_match(self):
        with tempfile.TemporaryDirectory() as temp:
            state, ticket = self._workspace(temp)
            ack = R.build_tail_ack(
                ticket, self.model, self.sample, self.full_result, 73
            )
            R.ConfirmationStore(state).publish(ack)
            front = self.sample.__class__(
                self.sample.key, tuple(self.sample.frames[:73]),
                self.sample.labels, self.sample.weight, self.sample.cohort,
            )

            # A confirmation produced at another parameter version is rejected.
            other_model = Model.initialize(8, 9, 999)
            other_result = align_sample(other_model, self.sample)
            bad_ack = R.build_tail_ack(
                ticket, other_model, self.sample, other_result, 73
            )
            bad_record = R.AckRecord(
                ack_id=bad_ack.ack_id,
                sequence_id=bad_ack.sequence_id,
                model_fingerprint=R.model_fingerprint(other_model),
                target_fingerprint=bad_ack.target_fingerprint,
                lo=73, hi=180, loss=bad_ack.loss, feasible=True,
                gradient=bad_ack.gradient, terms=bad_ack.terms,
                boundary_q=bad_ack.boundary_q,
                payload_sha256=bad_ack.payload_sha256,
            )
            with self.assertRaises(R.ResumeError):
                R.validate_ack_against_ticket(bad_record, ticket, self.model)

            # Source whose prefix hash does not match the boundary ticket fails.
            tampered = self.sample.__class__(
                self.sample.key,
                tuple(tuple((x + 0.01 if i == 0 else x) for i, x in enumerate(row))
                      for row in self.sample.frames[:73]),
                self.sample.labels, self.sample.weight, self.sample.cohort,
            )
            with self.assertRaises(R.ResumeError):
                R.resume_sequence(state, tampered)

            # Wrong target labels fail target validation.
            wrong_labels = self.sample.__class__(
                self.sample.key, tuple(self.sample.frames[:73]),
                tuple((label % 8) + 1 for label in self.sample.labels),
                self.sample.weight, self.sample.cohort,
            )
            with self.assertRaises(R.ResumeError):
                R.resume_sequence(state, wrong_labels)

    def test_same_ack_id_different_payload_is_conflict(self):
        with tempfile.TemporaryDirectory() as temp:
            state, ticket = self._workspace(temp)
            ack = R.build_tail_ack(
                ticket, self.model, self.sample, self.full_result, 73
            )
            store = R.ConfirmationStore(state)
            store.publish(ack)
            tampered = R.AckRecord(
                ack_id=ack.ack_id, sequence_id=ack.sequence_id,
                model_fingerprint=ack.model_fingerprint,
                target_fingerprint=ack.target_fingerprint,
                lo=ack.lo, hi=ack.hi, loss=ack.loss, feasible=ack.feasible,
                gradient=ack.gradient, terms=ack.terms,
                boundary_q=ack.boundary_q,
                payload_sha256="0" * 64,
                producer="rogue",
            )
            with self.assertRaises(R.ResumeConflict):
                store.publish(tampered)

    def test_overlapping_confirmed_ranges_rejected(self):
        with self.assertRaises(R.ResumeError):
            R.disjoint_covered_ranges([(0, 80), (73, 180)], 180)
        self.assertEqual(
            R.complement_ranges([(73, 180)], 180), [(0, 73)]
        )
        self.assertEqual(
            R.complement_ranges([(0, 40), (73, 180)], 180), [(40, 73)]
        )

    def test_front_continuation_median_under_three_milliseconds(self):
        tail = align_segment(
            R.model_logits(self.model, self.sample.frames[73:]),
            self.sample.labels, 73, 180, total_frames=180,
            gradients=False, backward=True, vocab=9,
        )
        # One warm-up outside the five measured rounds.
        R.continue_pending(
            self.model, self.sample.frames[:73], self.sample.labels,
            lo=0, hi=73, total_frames=180, right_message=tail.backward_message,
        )
        times_ns = []
        for _ in range(5):
            start = time.perf_counter_ns()
            R.continue_pending(
                self.model, self.sample.frames[:73], self.sample.labels,
                lo=0, hi=73, total_frames=180,
                right_message=tail.backward_message,
            )
            times_ns.append(time.perf_counter_ns() - start)
        median_ns = statistics.median(times_ns)
        self.assertLess(
            median_ns, 3_000_000,
            f"front continuation median {median_ns / 1e6:.3f} ms "
            f"over runs {[t / 1e6 for t in times_ns]}",
        )


class ResumeCliSubprocessTests(unittest.TestCase):
    """Drive the real command-line lifecycle in fresh Python processes."""

    def test_init_confirm_send_duplicate_and_run(self):
        sample = small_sample()
        with tempfile.TemporaryDirectory() as temp:
            work = Path(temp)
            dataset = work / "small.ndjson"
            source = work / "source.ndjson"
            state = work / "state"
            full_bytes = encode_samples([sample])
            dataset.write_bytes(full_bytes)
            front = Sample(
                sample.key, tuple(sample.frames[:5]), sample.labels,
                sample.weight, sample.cohort,
            )
            source.write_bytes(encode_samples([front]))

            env = dict(os.environ, PYTHONPATH=str(REPO_ROOT))

            def cli(*args):
                result = subprocess.run(
                    [sys.executable, "-m", "alignlab", *args],
                    cwd=REPO_ROOT, env=env, capture_output=True, text=True,
                    timeout=120,
                )
                self.assertEqual(
                    result.returncode, 0,
                    f"CLI {' '.join(args)} failed:\n{result.stderr}",
                )
                return json.loads(result.stdout.strip().splitlines()[-1])

            init = cli("resume-init", "--state-dir", str(state),
                       "--dataset", str(dataset), "--seed", "17",
                       "--width", "4", "--vocab", "5", "--boundary", "5")
            self.assertEqual(init["partition"], [{"lo": 0, "hi": 5}, {"lo": 5, "hi": 8}])

            envelope = work / "ack.json"
            cli("resume-confirm", "--state-dir", str(state), "--dataset", str(dataset),
                "--range", "5:8", "--producer", "worker-A", "--emit", str(envelope))
            sent = cli("resume-send", "--state-dir", str(state), "--ack-file", str(envelope))
            self.assertTrue(sent["new"])
            resent = cli("resume-send", "--state-dir", str(state), "--ack-file", str(envelope))
            self.assertTrue(resent["duplicate"])

            final = work / "final.json"
            summary = cli("resume-run", "--state-dir", str(state),
                          "--source", str(source), "--save", str(final),
                          "--report", str(work / "report.json"))
            self.assertEqual(summary["iteration"], 1)
            self.assertEqual(summary["used_acks"], [sent["ack_id"]])

            base = read_checkpoint(state / "base-model.json")
            ref_model, ref_report = step(base, [sample], 1)
            recovered = read_checkpoint(final)
            self.assertEqual(recovered, ref_model)
            self.assertEqual(json.loads((work / "report.json").read_text()), ref_report)

            # A changed partition via the CLI split path also matches.
            split_final = work / "final-split.json"
            cli("resume-run", "--state-dir", str(state), "--source", str(source),
                "--split", "3", "--save", str(split_final))
            self.assertEqual(read_checkpoint(split_final), ref_model)


if __name__ == "__main__":
    unittest.main()
