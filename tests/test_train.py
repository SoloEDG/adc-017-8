import math
from pathlib import Path
import tempfile
import unittest

from alignlab.data import Sample
from alignlab.train import Model, read_checkpoint, score, step, write_checkpoint


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.samples = [
            Sample("a", ((0.5, 1.0),(-0.75,0.5),(1.25,0.25)), (1,1)),
            Sample("b", ((0.125,-0.625),(0.25,-0.25)), (2,), 2.5),
            Sample("cold", ((1.0,-1.0),), (1,2)),
        ]
        self.model = Model.initialize(2,3,17)

    def test_worker_order_and_impossible(self):
        fixed, first = step(self.model,self.samples,1)
        sharded, second = step(self.model,self.samples,3)
        assert fixed == sharded
        assert first == second
        self.assertEqual(first["used"],["a","b"])
        self.assertEqual(first["unreachable"],["cold"])
        self.assertEqual(first["weight"],3.5)
        self.assertEqual(fixed.iteration,1)

    def test_gradient_step_and_checkpoint_resume(self):
        improved, _ = step(self.model,self.samples,1)
        self.assertLess(score(improved,self.samples[0])["loss"],score(self.model,self.samples[0])["loss"])
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"model.json"
            write_checkpoint(path,improved)
            recovered = read_checkpoint(path)
            self.assertEqual(recovered,improved)
            again,_ = step(recovered,self.samples,2)
            serial,_ = step(improved,self.samples,1)
            self.assertEqual(again,serial)
            path.write_text('{"format":1}',encoding="utf-8")
            with self.assertRaises(ValueError):
                read_checkpoint(path)

    def test_empty_and_infeasible_preserve_version(self):
        fixed, report = step(self.model,self.samples[2:],1)
        self.assertEqual(fixed,self.model)
        self.assertEqual(report["used"],[])
        empty = Sample("empty",(),())
        out = score(fixed,empty)
        self.assertEqual(out["loss"],0.0)
        self.assertEqual(out["probability"],1.0)
        self.assertTrue(math.isfinite(out["loss"]))

    def test_duplicate_identity_fails_step(self):
        with self.assertRaises(ValueError):
            step(self.model,[self.samples[0],self.samples[0]],1)
