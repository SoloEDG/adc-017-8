import io
import math
import unittest

from alignlab.data import Sample, encode_samples, read_samples
from alignlab.fixtures import demo, generate
from alignlab.metrics import report


class CutStream(io.BytesIO):
    def __init__(self, payload, cut):
        super().__init__(payload)
        self.cut = cut

    def read(self, size=-1):
        if self.tell() < self.cut:
            size = min(size, self.cut - self.tell())
        return super().read(size)


class DataTests(unittest.TestCase):
    def test_every_byte_cut_preserves_records(self):
        payload = (
            '{"id":"巴黎","frames":[[1,2.5]],"labels":[1,1]}\r\n'
            '{"id":"x\\ny","frames":[],"labels":[],"cohort":"研究🧪","weight":0.25}\n'
            '{"id":"three","frames":[[0],[1]],"labels":[9]}'
        ).encode()
        expected = [
            Sample("巴黎", ((1.0, 2.5),), (1, 1)),
            Sample("x\ny", (), (), 0.25, "研究🧪"),
            Sample("three", ((0.0,), (1.0,)), (9,)),
        ]

        for cut in range(1, len(payload)):
            with self.subTest(cut=cut):
                self.assertEqual(list(read_samples(CutStream(payload, cut))), expected)
        self.assertEqual(list(read_samples(io.BytesIO(payload), chunk_size=1)), expected)

    def test_reports_byte_offsets_independently_of_chunking(self):
        valid = b'{"id":"ok","frames":[],"labels":[]}\r\n'
        invalid_json = '{"id":"🧪","frames":?,"labels":[]}'.encode()
        invalid_utf8 = b'{"id":"\xff","frames":[],"labels":[]}'
        for record, offset in (
            (invalid_json, invalid_json.index(b"?")),
            (invalid_utf8, invalid_utf8.index(b"\xff")),
            (b'{"id":"ok","frames":[],"labels":[]}', 0),
            (b"", 0),
        ):
            payload = valid + record + b"\n"
            for cut in range(1, len(payload)):
                with self.subTest(record=record, cut=cut):
                    samples = read_samples(CutStream(payload, cut))
                    self.assertEqual(next(samples).key, "ok")
                    with self.assertRaisesRegex(ValueError, rf"\bbyte {len(valid) + offset}\b"):
                        next(samples)

    def test_rejects_invalid_record_schema(self):
        records = (
            b'[]',
            b'{"id":"","frames":[],"labels":[]}',
            b'{"id":3,"frames":[],"labels":[]}',
            b'{"id":"\\ud800","frames":[],"labels":[]}',
            b'{"id":"a","frames":[]}',
            b'{"id":"a","frames":[],"labels":[],"labels":[1]}',
            b'{"id":"a","frames":[],"labels":[],"\\u0069d":"b"}',
            b'{"id":"a","frames":[],"labels":[],"wat":1}',
            b'{"id":"a","frames":[[1],[]],"labels":[]}',
            b'{"id":"a","frames":[[]],"labels":[]}',
            b'{"id":"a","frames":[false],"labels":[]}',
            b'{"id":"a","frames":[[true]],"labels":[]}',
            b'{"id":"a","frames":[["1"]],"labels":[]}',
            b'{"id":"a","frames":[[1e9999]],"labels":[]}',
            b'{"id":"a","frames":[[NaN]],"labels":[]}',
            b'{"id":"a","frames":[],"labels":[0]}',
            b'{"id":"a","frames":[],"labels":[-1]}',
            b'{"id":"a","frames":[],"labels":[1.0]}',
            b'{"id":"a","frames":[],"labels":[true]}',
            b'{"id":"a","frames":[],"labels":[],"weight":0}',
            b'{"id":"a","frames":[],"labels":[],"weight":-1}',
            b'{"id":"a","frames":[],"labels":[],"weight":1e9999}',
            b'{"id":"a","frames":[],"labels":[],"weight":true}',
            b'{"id":"a","frames":[],"labels":[],"cohort":""}',
            b'{"id":"a","frames":[],"labels":[],"cohort":5}',
        )
        for record in records:
            with self.subTest(record=record):
                with self.assertRaisesRegex(ValueError, r"\bbyte 0\b"):
                    list(read_samples(io.BytesIO(record)))

    def test_record_limit_handles_crlf_and_reports_first_excess_byte(self):
        record = b'{"id":"a","frames":[],"labels":[]}'
        for ending in (b"", b"\n", b"\r\n"):
            payload = record + ending
            for chunk_size in (1, 2, len(payload)):
                with self.subTest(ending=ending, chunk_size=chunk_size):
                    samples = read_samples(io.BytesIO(payload), chunk_size, len(record))
                    self.assertEqual(list(samples), [Sample("a", (), ())])
                    with self.assertRaisesRegex(ValueError, rf"\bbyte {len(record) - 1}\b"):
                        list(read_samples(io.BytesIO(payload), chunk_size, len(record) - 1))

    def test_records_are_yielded_before_more_bytes_are_read(self):
        line = b'{"id":"a","frames":[],"labels":[]}\n'
        stream = io.BytesIO(line + b'bad\n')
        samples = read_samples(stream, chunk_size=len(line))
        self.assertEqual(next(samples).key, "a")
        self.assertEqual(stream.tell(), len(line))

    def test_encode_samples_emits_canonical_utf8_ndjson(self):
        sample = Sample("日", ((1.5, 2.0),), (4,), 0.5, "studio")
        payload = encode_samples(iter([sample]))
        self.assertEqual(
            payload,
            '{"cohort":"studio","frames":[[1.5,2.0]],"id":"日","labels":[4],"weight":0.5}\n'.encode(),
        )
        self.assertEqual(list(read_samples(io.BytesIO(payload))), [sample])
        self.assertEqual(encode_samples([]), b"")


class FixtureTests(unittest.TestCase):
    def test_seeded_generation_matches_dimensions_and_has_repeats(self):
        generated = list(generate(seed=31, count=6, time=7, width=3, vocab=4))
        self.assertEqual(generated, list(generate(seed=31, count=6, time=7, width=3, vocab=4)))
        self.assertNotEqual(generated, list(generate(seed=32, count=6, time=7, width=3, vocab=4)))
        self.assertEqual(len(generated), 6)
        self.assertEqual(len({sample.key for sample in generated}), 6)

        for sample in generated:
            self.assertEqual(len(sample.frames), 7)
            self.assertTrue(all(len(row) == 3 for row in sample.frames))
            self.assertTrue(all(math.isfinite(x) for row in sample.frames for x in row))
            self.assertTrue(all(0 < label < 4 for label in sample.labels))
            repeats = sum(a == b for a, b in zip(sample.labels, sample.labels[1:]))
            self.assertLessEqual(len(sample.labels) + repeats, len(sample.frames))
        self.assertTrue(any(sample.labels == (sample.labels[0],) * 2 for sample in generated if sample.labels))

    def test_demo_contains_feasible_repeat_and_impossible_cold_example(self):
        samples = list(demo())
        repeated = [sample for sample in samples if sample.labels == (1, 1)]
        self.assertTrue(any(len(sample.frames) >= 3 for sample in repeated))
        self.assertTrue(any(len(sample.frames) < 3 and sample.cohort == "cold" for sample in repeated))
        self.assertTrue(all(len(row) == 4 for sample in samples for row in sample.frames))
        self.assertEqual(samples, list(demo()))


class MetricsTests(unittest.TestCase):
    def test_weighted_cohorts_include_impossible_and_empty_rows(self):
        rows = [
            {
                "id": "a", "cohort": "studio", "weight": 2.0, "frames": 2, "labels": 1,
                "loss": 2.0, "probability": 0.25, "posterior": ((0.25, 0.75), (0.5, 0.5)),
            },
            {
                "id": "b", "cohort": "cold", "weight": 3.0, "frames": 1, "labels": 2,
                "loss": None, "probability": 0.0, "posterior": None,
            },
            {
                "id": "c", "cohort": "studio", "weight": 1.0, "frames": 0, "labels": 0,
                "loss": 0.0, "probability": 1.0, "posterior": (),
            },
            {
                "id": "d", "cohort": "studio", "weight": 1.0, "frames": 1, "labels": 1,
                "loss": 1000.0, "probability": 0.0, "posterior": ((0.0, 0.0, 1.0),),
            },
        ]
        result = report(iter(rows))
        self.assertEqual(result["global"], {
            "samples": 4, "exposure": 7.0, "feasible": 3, "feasible_exposure": 4.0,
            "frame_mass": 8.0, "feasible_frame_mass": 5.0, "label_mass": 9.0,
            "mean_loss": 251.0, "mean_probability": 1.5 / 7,
            "occupancy": {0: 1.5, 1: 2.5, 2: 1.0},
        })
        self.assertEqual(result["cohorts"]["studio"], {
            "samples": 3, "exposure": 4.0, "feasible": 3, "feasible_exposure": 4.0,
            "frame_mass": 5.0, "feasible_frame_mass": 5.0, "label_mass": 3.0,
            "mean_loss": 251.0, "mean_probability": 0.375,
            "occupancy": {0: 1.5, 1: 2.5, 2: 1.0},
        })
        self.assertEqual(result["cohorts"]["cold"], {
            "samples": 1, "exposure": 3.0, "feasible": 0, "feasible_exposure": 0.0,
            "frame_mass": 3.0, "feasible_frame_mass": 0.0, "label_mass": 6.0,
            "mean_loss": None, "mean_probability": 0.0, "occupancy": {},
        })

    def test_empty_report_has_no_means(self):
        result = report([])
        self.assertEqual(result["cohorts"], {})
        self.assertEqual(result["global"]["exposure"], 0.0)
        self.assertIsNone(result["global"]["mean_loss"])
        self.assertIsNone(result["global"]["mean_probability"])
