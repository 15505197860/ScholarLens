"""在临时目录验证归档撤销和两份索引的路径一致性。"""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from scholarlens import archive_history, search, storage


class ArchiveUndoTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.state = self.root / "index"
        self.paper_index = self.state / "papers.npz"
        self.figure_index = self.state / "figures.npz"
        self.history = self.state / "archive-undo.json"
        self.enterContext(patch.object(storage, "INDEX_DIR", self.state))
        self.enterContext(patch.object(search, "INDEX_DIR", self.state))
        self.enterContext(patch.object(search, "INDEX", self.paper_index))
        self.enterContext(patch.object(archive_history, "HISTORY", self.history))

    def paper(self, name):
        source = self.root / name
        source.write_bytes(b"original PDF payload")
        return SimpleNamespace(source=source, target=self.root / "CV" / name)

    def index(self, *moves):
        vectors = np.ones((len(moves), 2), dtype=np.float32)
        storage.save_index(self.paper_index, [[str(m.source), 1, "摘要"] for m in moves], vectors)
        storage.save_index(self.figure_index, [[str(m.source), 1, "图注", [0, 0, 1, 1]]
                                              for m in moves], vectors)

    def assert_paths(self, *paths):
        for file in (self.paper_index, self.figure_index):
            records, _ = storage.load_index(file)
            self.assertEqual([row[0] for row in records], list(map(str, paths)))

    def test_undo_recovers_search_result_and_clears_history(self):
        move = self.paper("paper.pdf")
        self.index(move)
        self.assertEqual(archive_history.archive_paths([move]), 1)
        token = archive_history.undo_info()["token"]
        self.assert_paths(move.target)
        self.assertEqual(archive_history.undo_archive(expected_token=token, dry_run=True), 1)
        self.assertFalse(move.source.exists())
        self.assertEqual(archive_history.undo_archive(expected_token=token), 1)
        self.assertEqual(move.source.read_bytes(), b"original PDF payload")
        self.assertFalse(move.target.exists())
        self.assert_paths(move.source)
        self.assertIsNone(archive_history.undo_info())
        model = SimpleNamespace(encode=lambda *_, **__: np.ones(2, dtype=np.float32))
        with patch.object(search, "load_model", return_value=model):
            self.assertEqual(next(search.find_papers("摘要", 1, self.paper_index))[0], str(move.source))

    def test_original_conflict_leaves_entire_batch_unchanged(self):
        first = self.paper("first.pdf")
        second = self.paper("second.pdf")
        self.index(first, second)
        archive_history.archive_paths([first, second])
        second.source.write_bytes(b"another file")
        with self.assertRaisesRegex(ValueError, "目标位置已有文件"):
            archive_history.undo_archive()
        self.assertFalse(first.source.exists())
        self.assertEqual(second.source.read_bytes(), b"another file")
        self.assertEqual(second.target.read_bytes(), b"original PDF payload")
        self.assert_paths(first.target, second.target)
        self.assertEqual(archive_history.undo_info()["count"], 2)

    def test_index_failure_can_be_retried(self):
        move = self.paper("paper.pdf")
        self.index(move)
        archive_history.archive_paths([move])
        with patch.object(archive_history, "update_paths", side_effect=OSError("index unavailable")):
            with self.assertRaisesRegex(OSError, "index unavailable"):
                archive_history.undo_archive()
        self.assertTrue(move.source.is_file())
        self.assert_paths(move.target)
        self.assertEqual(archive_history.undo_archive(), 1)
        self.assert_paths(move.source)
        self.assertIsNone(archive_history.undo_info())

    def test_partial_archive_only_undoes_moved_files(self):
        first = self.paper("first.pdf")
        second = self.paper("second.pdf")
        self.index(first, second)
        move_file = archive_history.relocate

        def interrupt(source, target, fingerprint):
            if source == second.source:
                raise OSError("move interrupted")
            move_file(source, target, fingerprint)

        with patch.object(archive_history, "relocate", side_effect=interrupt):
            with self.assertRaisesRegex(OSError, "move interrupted"):
                archive_history.archive_paths([first, second])
        self.assert_paths(first.target, second.source)
        self.assertEqual(archive_history.undo_info()["count"], 1)
        self.assertEqual(archive_history.undo_archive(), 1)
        self.assert_paths(first.source, second.source)

    def test_old_token_and_modified_archived_file_are_rejected(self):
        first = self.paper("first.pdf")
        second = self.paper("second.pdf")
        archive_history.archive_paths([first])
        old_token = archive_history.undo_info()["token"]
        archive_history.archive_paths([second])
        with self.assertRaisesRegex(ValueError, "归档记录已变化"):
            archive_history.undo_archive(expected_token=old_token)
        second.target.write_bytes(b"replacement PDF")
        with self.assertRaisesRegex(ValueError, "修改或被替换"):
            archive_history.undo_archive()
        self.assertTrue(first.target.is_file())
        self.assertEqual(second.target.read_bytes(), b"replacement PDF")
