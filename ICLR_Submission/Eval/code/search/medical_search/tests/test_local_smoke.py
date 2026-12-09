import tempfile, unittest, shutil
from pathlib import Path

class Bm25sApiSmoke(unittest.TestCase):
    def test_index_save_load_mmap_retrieve(self):
        import bm25s
        docs = ["myasthenia gravis autoantibody", "acute myeloid leukemia blast",
                "cystic fibrosis sweat chloride"]
        retriever = bm25s.BM25()
        retriever.index(bm25s.tokenize(docs, stopwords="en"))
        with tempfile.TemporaryDirectory() as tmp:
            retriever.save(tmp)
            loaded = bm25s.BM25.load(tmp, mmap=True)
            ids, scores = loaded.retrieve(bm25s.tokenize(["sweat chloride test"]), k=2)
            # Close mmap explicitly to avoid Windows file locking issues
            del loaded
        self.assertEqual(int(ids[0][0]), 2)
        self.assertEqual(ids.shape, (1, 2))

class FaissApiSmoke(unittest.TestCase):
    def test_ip_flat_roundtrip(self):
        import faiss, numpy as np
        vectors = np.eye(4, 8, dtype=np.float32)
        index = faiss.IndexFlatIP(8)
        index.add(vectors)
        _, found = index.search(vectors[:1], 1)
        self.assertEqual(int(found[0][0]), 0)

class ArrowApiSmoke(unittest.TestCase):
    def test_ipc_mmap_take(self):
        import pyarrow as pa
        table = pa.table({"title": ["a", "b", "c"]})
        tmp = tempfile.mkdtemp()
        try:
            path = Path(tmp) / "docs.arrow"
            with pa.ipc.new_file(path, table.schema) as writer:
                writer.write_table(table)
            reader = pa.ipc.open_file(pa.memory_map(str(path)))
            result = reader.read_all().column("title")[1].as_py()
            self.assertEqual(result, "b")
        finally:
            # Windows mmap locks cannot be released by gc.collect() or explicit del.
            # ignore_errors=True tolerates the PermissionError during cleanup.
            shutil.rmtree(tmp, ignore_errors=True)
