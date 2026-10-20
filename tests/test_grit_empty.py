"""A valid empty GRiT detection is a scored negative, not an inference failure."""
import ast
import contextlib
import types
import unittest

from anyflow_bench.common import ROOT


class GritEmptyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = ROOT / 'vendor/vbench/object_class.py'
        tree = ast.parse(path.read_text())
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                 and n.name in ('get_dect_from_grit', 'check_generate')]
        cls.scope = {'torch': types.SimpleNamespace(no_grad=contextlib.nullcontext)}
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), cls.scope)

    def test_empty_frames_remain_in_denominator(self):
        outputs = iter([([], None), ([('cat', [0, 0, 1, 1], ['cat'])], None), ([], None)])
        model = types.SimpleNamespace(run_caption_tensor=lambda frame: next(outputs))
        predictions = self.scope['get_dect_from_grit'](model, [0, 1, 2])
        self.assertEqual(predictions, [set(), {'cat'}, set()])
        self.assertEqual(self.scope['check_generate']('cat', predictions) / len(predictions), 1 / 3)

    def test_nonempty_detection_unchanged(self):
        model = types.SimpleNamespace(run_caption_tensor=lambda frame: ([('objects', [], ['cat', 'dog'])], None))
        self.assertEqual(self.scope['get_dect_from_grit'](model, [0]), [{'cat', 'dog'}])

    def test_real_failures_and_malformed_output_still_raise(self):
        def fail(frame):
            raise ValueError('model failure')
        models = [types.SimpleNamespace(run_caption_tensor=fail),
                  types.SimpleNamespace(run_caption_tensor=lambda frame: (None, None)),
                  types.SimpleNamespace(run_caption_tensor=lambda frame: ([()], None))]
        for model in models:
            with self.assertRaisesRegex(RuntimeError, 'GRiT object detection failed'):
                self.scope['get_dect_from_grit'](model, [0])
