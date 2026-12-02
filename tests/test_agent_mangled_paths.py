"""D0168: a Windows path whose backslashes were eaten by JSON escapes is refused with a friendly error."""
import json
import unittest

from backend_service import agent_call_repair as repair


class MangledPathTests(unittest.TestCase):
    def test_single_backslashes_that_parse_are_refused(self) -> None:
        args = json.loads(r'{"path": "C:\new\temp\bin"}')
        message = repair.mangled_path_error(args)
        self.assertIsNotNone(message)
        self.assertIn("written as two", message)
        self.assertIn(r"C:\n", message)

    def test_nested_values_are_checked(self) -> None:
        args = json.loads(r'{"files": [{"src": "D:\render\final"}]}')
        self.assertIsNotNone(repair.mangled_path_error(args))

    def test_good_paths_and_ordinary_text_pass(self) -> None:
        for args in (
            {"path": "C:\\Users\\me\\new\\temp.txt"},
            {"path": "C:/temp/new"},
            {"prompt": "a line\nbreak", "note": "x: 1\t2"},
        ):
            self.assertIsNone(repair.mangled_path_error(args))


if __name__ == "__main__":
    unittest.main()
