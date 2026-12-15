import unittest

from utils.openai_utils import parse_openai_json_results


class ParseOpenAIJsonResultsTest(unittest.TestCase):
    def test_parses_plain_json_object(self):
        self.assertEqual(parse_openai_json_results('{"a": 1}'), {"a": 1})

    def test_parses_fenced_json_object(self):
        self.assertEqual(
            parse_openai_json_results('```json\n{"a": 1}\n```'),
            {"a": 1},
        )

    def test_parses_json_surrounded_by_text(self):
        self.assertEqual(
            parse_openai_json_results("Here is the result:\n{\"a\": 1}\nDone"),
            {"a": 1},
        )

    def test_preserves_literal_newline_in_json_string(self):
        self.assertEqual(
            parse_openai_json_results('{"a": "line 1\nline 2"}'),
            {"a": "line 1\nline 2"},
        )

    def test_parses_json_array(self):
        self.assertEqual(
            parse_openai_json_results("prefix [1, 2, 3] suffix"),
            [1, 2, 3],
        )


if __name__ == "__main__":
    unittest.main()
