"""Pure CPU contract tests; stdlib only, no torch/SGLang/GPU imports."""
import ast
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import unittest

import importlib.util
import sys

SOURCE = Path(__file__).resolve().parents[4]
HELPER = SOURCE / "python/sglang/srt/layers/dspark_cp_projection.py"
spec = importlib.util.spec_from_file_location("dspark_cp_contract_test", HELPER)
contract = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = contract
spec.loader.exec_module(contract)
CPProjectionFacts = contract.CPProjectionFacts
RawDSparkContext = contract.RawDSparkContext
can_project_cp_context = contract.can_project_cp_context
install_raw_projector = contract.install_raw_projector
project_and_gather = contract.project_and_gather


def accepted():
    return CPProjectionFacts(True, True, True, True, True, True, 1, 8,
                             False, False, False, True, False, False,
                             2048, 15360, 3, 3, 5120, True, False, True, True, True)


class FakeTensor:
    def __init__(self, rows, width=None, dtype='bf16', device='gpu0'):
        self.rows = rows
        self.shape = (len(rows), width if width is not None else len(rows[0]))
        self.dtype, self.device = dtype, device
        self.is_cuda, self.requires_grad = True, False

    def is_contiguous(self):
        return True


def extracted_worker_selection():
    text = (SOURCE / 'python/sglang/srt/speculative/dspark_components/dspark_worker_v2.py').read_text()
    first = text.index('        raw_cp_projected = bool(')
    last = text.index('        elif self._use_full_projection_prefill:', first)
    # Execute the actual added branch, not a handwritten mirror of selection.
    chunk = text[first:last]
    body = '\n'.join(line[8:] if line.startswith('        ') else line for line in chunk.splitlines())
    return compile(body, '<actual-worker-marker-branch>', 'exec')


class TestProjectionContract(unittest.TestCase):
    def test_each_gate_boundary_falls_back(self):
        good = accepted()
        self.assertTrue(can_project_cp_context(good))
        changes = dict(enabled=False, hip=False, gfx936=False, prefill=False,
                       pure_extend=False, full_capture=False, pp_size=2, cp_size=4,
                       cp_v2=True, tbo=True, capturing=True, round_robin=False,
                       tail=True, gather_index=True, local_rows=128,
                       feature_width=10240, features=2, expected_features=2,
                       hidden=4096, bf16=False, return_logprob=True,
                       capture_ids_match=False, equal_full=False)
        for field, value in changes.items():
            with self.subTest(field=field):
                self.assertFalse(can_project_cp_context(replace(good, **{field: value})))
        for rows in (2048, 3072, 3840):
            self.assertTrue(can_project_cp_context(replace(good, local_rows=rows)))
        # Static/eager wrappers can omit the request marker while retaining the
        # model capture plan and exact layer IDs.
        self.assertTrue(can_project_cp_context(replace(good, internal_capture=False)))

    def test_bound_callback_does_not_copy_weights(self):
        class Draft:
            num_target_features = 3
            weights = object()
            def project_target_hidden_raw(self, x):
                return self.weights, x
            def supports_cp_raw_projection(self):
                return True
        draft = Draft()
        body = SimpleNamespace(dspark_layers_to_capture=[3, 9, 15])
        target = SimpleNamespace(model=body)
        kwargs = dict(target_model=target, draft_model=draft, enabled=True,
                      is_pd_prefill=True, is_dsv4=True, pp_size=1)
        self.assertTrue(install_raw_projector(**kwargs))
        self.assertIs(body._dspark_cp_raw_projector.__self__, draft)
        self.assertIs(body._dspark_cp_raw_projector(1)[0], draft.weights)
        self.assertEqual(body._dspark_cp_raw_capture_ids, (3, 9, 15))
        for field, value in (('enabled', False), ('pp_size', 2), ('is_dsv4', False), ('is_pd_prefill', False)):
            self.assertFalse(install_raw_projector(**{**kwargs, field: value}))
        draft.supports_cp_raw_projection = lambda: False
        self.assertFalse(install_raw_projector(**kwargs))

    def test_local_projection_gather_preserves_all_token_rows(self):
        cp, local_rows = 8, 7
        full = [[i, 100 + i, -3 * i] for i in range(cp * local_rows)]
        weights = [[2, -1, 3], [4, 2, -2]]
        def linear(x):
            return FakeTensor([[sum(a*b for a, b in zip(row, w)) for w in weights] for row in x.rows])
        shards = [FakeTensor(full[r::cp]) for r in range(cp)]
        projected = [linear(x) for x in shards]
        def gather(_):
            return FakeTensor([projected[r].rows[t] for t in range(local_rows) for r in range(cp)])
        wrapped = project_and_gather(shards[0], linear, gather, hidden=2, cp_size=8)
        self.assertIsInstance(wrapped, RawDSparkContext)
        self.assertEqual(wrapped.tensor.rows, linear(FakeTensor(full)).rows)
        self.assertEqual(len(wrapped.tensor.rows), cp * local_rows)
        # Features must remain in capture order: swapping columns changes output.
        swapped = FakeTensor([[r[1], r[0], r[2]] for r in full])
        self.assertNotEqual(wrapped.tensor.rows, linear(swapped).rows)

    def test_per_forward_wrapper_does_not_leak_to_fallback(self):
        marked = RawDSparkContext(FakeTensor([[1, 2]]))
        fallback = FakeTensor([[3, 4, 5]])
        self.assertTrue(isinstance(marked, RawDSparkContext))
        self.assertFalse(isinstance(fallback, RawDSparkContext))

    def test_projector_shape_dtype_device_rejected(self):
        local = FakeTensor([[1, 2, 3]])
        for result in (FakeTensor([[1]]), FakeTensor([[1, 2]], dtype='fp32'), FakeTensor([[1, 2]], device='gpu1')):
            with self.assertRaises(RuntimeError):
                project_and_gather(local, lambda _: result, lambda _: None, hidden=2, cp_size=8)
        for field, value in (('is_cuda', False), ('requires_grad', True)):
            invalid = FakeTensor([[1, 2, 3]])
            setattr(invalid, field, value)
            with self.assertRaises(RuntimeError):
                project_and_gather(invalid, lambda _: None, lambda _: None, hidden=2, cp_size=8)

    def test_actual_worker_marker_selects_single_norm_injector_and_preserves_metadata(self):
        code = extracted_worker_selection()
        for marker in (False, True, None):
            calls = []
            injector = SimpleNamespace(
                inject_projected_context=lambda **kw: calls.append(('raw', kw)),
                inject_target_hidden=lambda **kw: calls.append(('original', kw)),
            )
            values = {name: object() for name in ('target_hidden', 'cache_loc', 'positions', 'state_slot', 'final_pos')}
            output = SimpleNamespace() if marker is None else SimpleNamespace(dspark_context_is_raw_projected=marker)
            ns = dict(self=SimpleNamespace(ps=SimpleNamespace(pp_size=1), _kv_injector=injector),
                      logits_output=output, hcu_pp_context=False, target_hidden_is_projected=False,
                      has_local_target_hidden=True, **values)
            exec(code, ns)
            self.assertEqual(len(calls), 1)
            kind, kw = calls[0]
            self.assertEqual(kind, 'raw' if marker else 'original')
            hidden_key = 'projected_context' if marker else 'target_hidden'
            self.assertIs(kw[hidden_key], values['target_hidden'])
            for key in ('cache_loc', 'positions', 'state_slot', 'final_pos'):
                self.assertIs(kw[key], values[key])
        for pp, normalized in ((2, False), (1, True)):
            with self.assertRaises(RuntimeError):
                exec(code, dict(ns, self=SimpleNamespace(ps=SimpleNamespace(pp_size=pp)),
                                logits_output=SimpleNamespace(dspark_context_is_raw_projected=True),
                                target_hidden_is_projected=normalized))

    def test_all_patch_python_ast_parses(self):
        for path in (HELPER, SOURCE / 'python/sglang/srt/speculative/dspark_components/dspark_worker_v2.py'):
            ast.parse(path.read_text(), filename=str(path))


if __name__ == '__main__':
    unittest.main(verbosity=2)
