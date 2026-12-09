"""Chunks the app uploads while recording are checked and merged into one capture folder, or refused as a whole."""
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

SESSION = '7d3c1f00-0000-4000-8000-000000000001'


def make_chunk(path, index, first, end, last, session=SESSION, extra=None, skip=None, ts=None, frame_ids=None, meta_frames=None):
    poses = [dict(frameId=i, ts=(ts or (lambda i: 100.0 + 0.2 * i))(i)) for i in range(first, end)]
    for k, f in (frame_ids or {}).items():
        poses[k]['frameId'] = f
    head = dict(format=1, sessionId=session, index=index, frames=[first, end], last=last,
                poses=poses, depthFrames=[dict(frameId=i) for i in range(first, end)])
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_STORED) as z:
        z.writestr('chunk.json', json.dumps(head))
        for i in range(first, end):
            for d, suffix in (('frames', '.jpg'), ('depth', '.png'), ('confidence', '.png')):
                name = f'{d}/{i:06d}{suffix}'
                if name != skip:
                    z.writestr(name, f'{d} {i}')
        if last:
            z.writestr('meta.json', json.dumps(dict(kind='room', frameCount=meta_frames if meta_frames is not None else end)))
            z.writestr('depth.json', json.dumps(dict(depthSize=[256, 192])))
            z.writestr('roomplan.json', '{}')
        for name, data in (extra or {}).items():
            z.writestr(name, data)


def record(folder, ranges):
    rows = []
    for k, _ in enumerate(ranges):
        p = folder / f'chunk-{k:04d}.zip'
        rows.append(dict(index=k, sha256=hashlib.sha256(p.read_bytes()).hexdigest(), byteSize=p.stat().st_size))
    return dict(sessionId=SESSION, chunkCount=len(ranges), frameCount=ranges[-1][1], chunks=rows)


class MergeChunks(unittest.TestCase):
    RANGES = [(0, 4), (4, 8), (8, 10)]

    def run_merge(self, tweak=None):
        d = Path(self.tmp.name)
        chunks = d / 'chunks'; chunks.mkdir(exist_ok=True)
        for k, (a, b) in enumerate(self.RANGES):
            make_chunk(chunks / f'chunk-{k:04d}.zip', k, a, b, k == len(self.RANGES) - 1, **((tweak or {}).get(k, {})))
        session = record(chunks, self.RANGES)
        (d / 'session.json').write_text(json.dumps(session))
        out = d / 'job' / 'capture'
        r = subprocess.run([sys.executable, '-m', 'dulleobang_ai.capture', 'merge_chunks', '--session', str(d / 'session.json'),
                            '--chunks', str(chunks), '--out', str(out)], capture_output=True, text=True)
        return r, out, d

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def test_merges_in_frame_order(self):
        r, out, _ = self.run_merge()
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(sorted(p.name for p in (out / 'frames').iterdir()), [f'{i:06d}.jpg' for i in range(10)])
        self.assertEqual([p['frameId'] for p in json.loads((out / 'poses.json').read_text())], list(range(10)))
        depth = json.loads((out / 'depth.json').read_text())
        self.assertEqual((depth['frameCount'], depth['depthSize']), (10, [256, 192]))
        self.assertTrue((out / 'meta.json').is_file() and (out / 'roomplan.json').is_file())
        self.assertFalse((out / 'chunk.json').exists())

    def test_second_run_keeps_the_result(self):
        _, out, d = self.run_merge()
        r = subprocess.run([sys.executable, '-m', 'dulleobang_ai.capture', 'merge_chunks', '--session', str(d / 'session.json'),
                            '--chunks', str(d / 'chunks'), '--out', str(out)], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0)
        self.assertIn('already merged', r.stdout)

    def refused(self, tweak):
        r, out, d = self.run_merge(tweak)
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertFalse(out.exists())
        self.assertFalse(json.loads((out.parent / 'error.json').read_text())['retryable'])
        return r.stderr

    def test_missing_frame(self):
        self.assertIn('frames/', self.refused({1: dict(skip='frames/000005.jpg')}))

    def test_other_session(self):
        self.assertIn('session', self.refused({1: dict(session='another')}))

    def test_unsafe_path(self):
        self.assertIn('unsafe path', self.refused({0: dict(extra={'../outside.txt': 'x'})}))

    def test_gap_between_chunks(self):
        self.RANGES = [(0, 4), (5, 8), (8, 10)]
        self.assertIn('gap', self.refused({}))

    def test_overlap_between_chunks(self):
        self.RANGES = [(0, 4), (3, 8), (8, 10)]
        self.assertIn('overlap', self.refused({}))

    def test_row_names_another_frame(self):
        self.assertIn('expected 5', self.refused({1: dict(frame_ids={1: 4})}))

    def test_timestamps_go_back(self):
        self.assertIn('timestamps', self.refused({2: dict(ts=lambda i: 50.0 + i)}))

    def test_meta_frame_count(self):
        self.assertIn('frameCount', self.refused({2: dict(meta_frames=9)}))

    def test_changed_after_upload(self):
        r, out, d = self.run_merge()
        session = json.loads((d / 'session.json').read_text())
        session['chunks'][0]['sha256'] = '0' * 64
        (d / 'session.json').write_text(json.dumps(session))
        import shutil
        shutil.rmtree(out)
        r = subprocess.run([sys.executable, '-m', 'dulleobang_ai.capture', 'merge_chunks', '--session', str(d / 'session.json'),
                            '--chunks', str(d / 'chunks'), '--out', str(out)], capture_output=True, text=True)
        self.assertEqual(r.returncode, 2)
        self.assertIn('SHA-256', r.stderr)


if __name__ == '__main__':
    unittest.main()
