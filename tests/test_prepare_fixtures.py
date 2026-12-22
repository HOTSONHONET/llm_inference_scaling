import unittest

from scripts.prepare_fixtures import MARKER, fixture_rows


class FakeTokenizer:
    all_special_ids = [0, 1]

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs["enable_thinking"] is False
        assert kwargs["tokenize"] is False
        assert kwargs["add_generation_prompt"] is True
        return "prefix:" + messages[0]["content"] + ":suffix"

    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens
        return [ord(c) for c in text]


PROFILE = {"input_tokens": 256, "output_tokens": 32}


class FixtureTests(unittest.TestCase):
    def test_lengths_ids_and_repeatability(self):
        args = (FakeTokenizer(), PROFILE, "short", 4, 42, 100)
        rows = list(fixture_rows(*args))
        self.assertEqual(rows, list(fixture_rows(*args)))
        self.assertEqual([r["request_id"] for r in rows], [100, 101, 102, 103])
        self.assertEqual(len({tuple(r["prompt"]) for r in rows}), 4)
        for row in rows:
            self.assertEqual(len(row["prompt"]), 256)
            self.assertEqual(row["max_tokens"], 32)
            self.assertEqual(row["prompt"][:7], [ord(c) for c in "prefix:"])
            self.assertEqual(row["prompt"][-7:], [ord(c) for c in ":suffix"])

    def test_sharding_same_as_single_run(self):
        all_rows = list(fixture_rows(FakeTokenizer(), PROFILE, "short", 8, 42))
        left = list(fixture_rows(FakeTokenizer(), PROFILE, "short", 4, 42))
        right = list(fixture_rows(FakeTokenizer(), PROFILE, "short", 4, 42, 4))
        self.assertEqual(all_rows, left + right)

    def test_reject_bad_parameters(self):
        for count, start, profile in [
            (0, 0, PROFILE), (1, -1, PROFILE),
            (1, 0, {"input_tokens": 1, "output_tokens": 32}),
            (1, 0, {"input_tokens": 256, "output_tokens": 0}),
        ]:
            with self.subTest(count=count, start=start, profile=profile):
                with self.assertRaises(ValueError):
                    list(fixture_rows(FakeTokenizer(), profile, "short", count, 42, start))

    def test_reject_invalid_template(self):
        class BadTokenizer(FakeTokenizer):
            def apply_chat_template(self, messages, **kwargs):
                return MARKER + MARKER

        with self.assertRaises(ValueError):
            list(fixture_rows(BadTokenizer(), PROFILE, "short", 1, 42))


if __name__ == "__main__":
    unittest.main()
