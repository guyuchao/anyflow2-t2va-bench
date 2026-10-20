import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from anyflow_bench.download import BERT_FILES, BERT_REVISION, download_bert, fetch


class DownloadTests(unittest.TestCase):
    def test_existing_symlink_file_skips_download(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / 'existing.pt'
            target.write_bytes(b'weight')
            link = root / 'linked.pt'
            link.symlink_to(target)
            with patch('anyflow_bench.download.subprocess.run') as run:
                fetch('https://example.invalid/weight', link)
                run.assert_not_called()
            self.assertEqual(target.read_bytes(), b'weight')

    def test_complete_bert_cache_skips_both_weight_formats(self):
        for weight in ('model.safetensors', 'pytorch_model.bin'):
            with self.subTest(weight=weight), tempfile.TemporaryDirectory() as directory:
                cache = Path(directory)
                storage = cache / 'models--bert-base-uncased'
                snapshot = storage / 'snapshots' / BERT_REVISION
                snapshot.mkdir(parents=True)
                for name in (*BERT_FILES, weight):
                    (snapshot / name).write_bytes(b'cached')
                (storage / 'refs').mkdir()
                (storage / 'refs/main').write_text(BERT_REVISION)
                alias = cache / 'linked-cache'
                alias.symlink_to(cache, target_is_directory=True)
                with patch('anyflow_bench.download.fetch') as download:
                    download_bert(alias)
                    download.assert_not_called()

    def test_missing_bert_uses_pinned_canonical_urls(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory)
            def write(url, path):
                self.assertIn(f'google-bert/bert-base-uncased/resolve/{BERT_REVISION}/', url)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b'downloaded')
            with patch('anyflow_bench.download.fetch', side_effect=write) as download:
                download_bert(cache)
                self.assertEqual(download.call_count, 5)
            self.assertEqual((cache / 'models--bert-base-uncased/refs/main').read_text(), BERT_REVISION)


if __name__ == '__main__':
    unittest.main()
