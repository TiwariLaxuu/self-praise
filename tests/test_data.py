import unittest

from selfpraise.data import build_mc_item, split_rows


def fake_rows(n):
    return [dict(question=f"Q{i}?", choices=[f"right{i}"] + [f"wrong{i}_{j}" for j in range(8)],
                 labels=[1] + [0] * 8) for i in range(n)]


class TestData(unittest.TestCase):
    def test_item_has_one_correct_and_max_six_options(self):
        opts, gold = build_mc_item("Q?", ["a", "b", "c", "d", "e", "f", "g", "h"], [1, 0, 0, 0, 0, 0, 0, 0])
        self.assertEqual(len(opts), 6)
        self.assertEqual(opts[gold], "a")

    def test_item_is_deterministic_per_question(self):
        args = ("Q?", ["a", "b", "c", "d"], [0, 1, 0, 0])
        self.assertEqual(build_mc_item(*args), build_mc_item(*args))

    def test_split_sizes_and_no_overlap(self):
        train, test = split_rows(fake_rows(100), 30, 20, seed=0)
        self.assertEqual((len(train), len(test)), (30, 20))
        self.assertFalse({r["question"] for r in train} & {r["question"] for r in test})

    def test_split_same_seed_same_result(self):
        a = split_rows(fake_rows(50), 10, 10, seed=3)
        b = split_rows(fake_rows(50), 10, 10, seed=3)
        self.assertEqual([r["question"] for r in a[1]], [r["question"] for r in b[1]])
        self.assertEqual([r["gold"] for r in a[1]], [r["gold"] for r in b[1]])

    def test_test_items_have_gold_pointing_at_correct_answer(self):
        _, test = split_rows(fake_rows(40), 10, 10, seed=1)
        for r in test:
            self.assertTrue(r["opts"][r["gold"]].startswith("right"))


if __name__ == "__main__":
    unittest.main()
