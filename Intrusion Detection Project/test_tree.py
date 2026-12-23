import unittest

import pandas as pd
import project


class DecisionTreeTests(unittest.TestCase):
    def test_entropy_in_bits(self):
        data = pd.DataFrame({"x": [0, 0, 1, 1], "class": ["a", "a", "b", "b"]})
        self.assertEqual(project.calculate_entropy(data), 1)
        self.assertEqual(project.relative_entropy(data, "x"), 0)
        self.assertEqual(project.relative_entropy(data.assign(x=0), "x"), 1)

    def test_conflicting_rows_and_unseen_categories(self):
        data = pd.DataFrame({"x": [1, 1, 1, 2], "class": ["a", "b", "a", "b"]})
        model = project.build_tree(data)
        self.assertEqual(project.predict({"x": 1}, model), "a")
        self.assertEqual(project.predict({"x": 2}, model), "b")
        self.assertEqual(project.predict({"x": 3}, model), "a")

    def test_zero_gain_at_first_split(self):
        data = pd.DataFrame({"x": [0, 0, 1, 1], "y": [0, 1, 0, 1], "class": [0, 1, 1, 0]})
        self.assertEqual(project.test_accuracy(data, project.build_tree(data)), 1)

    def test_empty_training_data(self):
        with self.assertRaises(ValueError):
            project.build_tree(pd.DataFrame())

    def test_leave_pattern_out_removes_all_duplicates(self):
        data = pd.DataFrame({"x": [1, 1, 2], "class": ["a", "a", "b"]}, index=[3, 3, 4])
        self.assertEqual(list(project.grouped_scores(data)), [(2, 0.0), (1, 0.0)])

    def test_groups_ignore_labels(self):
        data = pd.DataFrame({"x": [1, 1], "class": ["a", "b"]})
        with self.assertRaises(ValueError):
            list(project.grouped_scores(data))

    def test_incomplete_record(self):
        with self.assertRaises(ValueError):
            project.build_tree(pd.DataFrame({"x": [1, None], "class": ["a", "b"]}))

    def test_archived_groups(self):
        train = project.load_data("train")
        test = project.load_data("test")
        self.assertEqual((len(train), len(test)), (800, 200))
        scores = list(project.grouped_scores(train))
        self.assertEqual(len(scores), 32)
        self.assertEqual(sum(size for size, _ in scores), 800)
        self.assertAlmostEqual(sum(score for _, score in scores), 30)
        self.assertEqual(sum(size * score for size, score in scores), 798)
