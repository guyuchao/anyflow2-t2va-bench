"""Installed frontend dependencies must not leak into metric interpreters."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from anyflow_bench import AnyFlowBench


class WorkerImportTests(unittest.TestCase):
    def test_only_benchmark_package_crosses_environment_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frontend = root / 'frontend/site-packages'
            package = frontend / 'anyflow_bench'
            package.mkdir(parents=True)
            worker = root / 'worker/site-packages'
            worker.mkdir(parents=True)
            (package / '__init__.py').write_text('')
            (package / 'probe.py').write_text('import transformers; print(transformers.VERSION)\n')
            (frontend / 'transformers.py').write_text("VERSION = 'wrong-frontend-version'\n")
            (worker / 'transformers.py').write_text("VERSION = 'correct-worker-version'\n")
            config = root / 'runtime.json'
            config.write_text(json.dumps({'paths': {'ffmpeg': '/bin/ffmpeg'}, 'python': {}}))
            bench = AnyFlowBench(config)
            with patch('anyflow_bench.api.ROOT', package), patch.dict(os.environ, {'PYTHONPATH': str(worker)}):
                bench._run('probe', [], root / 'worker.log', python=sys.executable)
            self.assertEqual((root / 'worker.log').read_text().strip(), 'correct-worker-version')


if __name__ == '__main__':
    unittest.main()
