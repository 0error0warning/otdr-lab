"""Deterministic checks on fixtures, and consistency checks on the public counts."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.io import savemat
import torch

from cascade import align, checked_file, decisions
from compare_grouped import bootstrap
from evaluate import score_matrix
from model import network, preprocess, SHAPE
from recount import compute, load, markdown, paper_tables, ROOT, transitions
from split import choose_groups, read_labels
from train import preload


class RepresentationTest(unittest.TestCase):
    def test_signed_temporal_change_before_scaling(self):
        # Each column falls by ten, then rises by five; the columns are offset.
        x = torch.tensor([[[[10, 110], [0, 100], [5, 105]]]], dtype=torch.uint16)
        diff = preprocess(x, 'diff', 'round')
        self.assertTrue(torch.equal(diff, torch.tensor([[[[170.0, 170.0], [0.0, 0.0], [255.0, 255.0]]]])))
        self.assertEqual(x.dtype, torch.uint16)
        self.assertTrue(
            torch.allclose(
                preprocess(x, 'raw', 'z'),
                (x.float() - x.float().mean()) / (x.float().std(correction=0) + 1e-6),
            )
        )

    def test_window_scaling_and_constants(self):
        x = torch.tensor([[[[1, 2, 3]]], [[[100, 200, 300]]]], dtype=torch.float32)
        scaled = preprocess(x, 'raw', 'cont')
        self.assertTrue(torch.equal(scaled[0], scaled[1]))
        self.assertEqual(scaled[0, 0, 0, 1].item(), 127.5)
        self.assertEqual(preprocess(x, 'raw', 'round')[0, 0, 0, 1].item(), 128.0)
        for role in ('raw', 'diff'):
            for mode in ('round', 'cont', 'z'):
                z = preprocess(torch.ones((2, 1, 3, 2)), role, mode)
                self.assertTrue(torch.equal(z, torch.zeros_like(z)))

    def test_baseline_dimensions(self):
        net = network()
        self.assertEqual(sum(p.numel() for p in net.parameters()), 7421)
        with torch.inference_mode():
            self.assertEqual(tuple(net(torch.zeros(2, 1, *SHAPE)).shape), (2, 6))


class DecisionTest(unittest.TestCase):
    def test_two_wrong_branches_can_form_a_correct_pair(self):
        r = np.array([[0.75, 0.05, 0.20, 0, 0, 0]] * 2)
        d = np.array([[0.1, 0.8, 0.1, 0, 0, 0], [0.5, 0.4, 0.1, 0, 0, 0]])
        p = decisions(r, d)
        self.assertEqual([p[k][0] for k in ('R', 'D', 'DR')], [0, 1, 2])
        self.assertEqual(p['DR'][1], 0)  # equality stays background
        for gate in ('R', 'D'):
            np.testing.assert_array_equal(p[gate + 'R'] > 0, p[gate + 'D'] > 0)
        with self.assertRaises(ValueError):
            decisions(r, d * 2)
        with self.assertRaises(ValueError):
            decisions(r, np.full_like(r, np.nan))
        with self.assertRaises(ValueError):
            decisions(r[:1], d)

    def test_align_by_id_not_position(self):
        p = np.eye(6)[:2]
        first = (['a', 'b'], np.array([0, 1]), p)
        second = (['b', 'a'], np.array([1, 0]), p[::-1])
        np.testing.assert_array_equal(align(first, second)[-1], p)
        for other in [(['a', 'a'], first[1], p), (['a', 'c'], first[1], p), (['b', 'a'], first[1], p)]:
            with self.assertRaises(ValueError):
                align(first, other)

    def test_recovered_is_not_always_fixed(self):
        joint = np.zeros((6, 6, 6), dtype=int)
        for k in range(6):
            joint[k, k, k] = 1
        joint[2, 0, 3] = 1  # a detected but mistyped event
        joint[2, 0, 2] = 1
        joint[5, 5, 0] = 1
        before = joint.sum(2).tolist()
        after = joint.sum(1).tolist()
        move = transitions(joint.tolist(), before, after)
        self.assertEqual([move[k] for k in ('recovered', 'fixed', 'new_misses', 'broken')], [2, 1, 1, 1])
        self.assertEqual(score_matrix(after)['wrong_type'], 1)
        with self.assertRaises(ValueError):
            transitions(joint.tolist(), after, before)

    def test_bootstrap_can_have_no_defined_replicates(self):
        a = np.zeros((2, 6, 6), dtype=np.int64)
        a[:, 0, 0] = 1
        ci = bootstrap(a, a, boots=8)
        for metric in ('fnr', 'nar', 'macro_f1'):
            self.assertEqual(ci[metric]['boots'], 0)
            self.assertIsNone(ci[metric]['p2_5'])
        self.assertEqual(ci['accuracy']['boots'], 8)
        with self.assertRaises(ValueError):
            bootstrap(a, a, boots=0)


class IntegrityTest(unittest.TestCase):
    def test_whole_groups(self):
        items = [('a', 3), ('b', 2), ('c', 4)]
        self.assertEqual(choose_groups(items, 5), ('a', 'b'))
        with self.assertRaises(ValueError):
            choose_groups(items, 1)

    def test_invalid_paths_and_cross_split_duplicates(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            path = d / 'labels.txt'
            for line in ('../a_single_data_1.mat 0', '01_background/a_single_data_1.mat 1'):
                path.write_text(line, encoding='utf-8')
                with self.assertRaises(ValueError):
                    read_labels(path)
            a, b = 'a_single_data_1.mat', 'b_single_data_1.mat'
            for name in (a, b):
                savemat(d / name, {'data': np.ones(SHAPE, dtype=np.uint16)})
            with self.assertRaisesRegex(ValueError, 'Identical decoded'):
                preload(d, {a: 0, b: 0}, {'fit': [a], 'val': [b]})
            with self.assertRaisesRegex(ValueError, 'Prefix overlap'):
                preload(d, {a: 0}, {'fit': [a], 'val': [a]})
            with self.assertRaisesRegex(ValueError, 'does not match'):
                checked_file(d, {'sha256': {a: 'incorrect'}}, a)

    def test_full_table_recount(self):
        data = load()
        rows = compute(data)
        self.assertEqual((ROOT / 'RESULTS.md').read_text(encoding='utf-8'), markdown(data, rows))
        tables = paper_tables(data, rows)
        self.assertEqual(list(map(len, tables)), [2, 6, 3, 4, 2, 4, 6])
        self.assertNotIn('DR', rows['round-17'])
        self.assertEqual(
            tables[4], [['29', 28, 27, 3, 4, 8, 1, 34, 4], ['43', 21, 20, 2, 3, 16, 2, 35, 4]]
        )
        for pair in ('round-29', 'round-43'):
            self.assertEqual(rows[pair]['movement']['changed_true_digging'], 0)
            self.assertEqual(rows[pair]['DR']['wrong_type'] - rows[pair]['R']['wrong_type'], 1)
        movement = rows['round-43']['movement']
        self.assertEqual(movement['removed_background_as_digging'], 9)
        self.assertEqual(movement['new_background_as_digging'], 1)
        data['paired']['round-29']['joint'][2][0][2] += 1
        with self.assertRaises(ValueError):
            compute(data)
