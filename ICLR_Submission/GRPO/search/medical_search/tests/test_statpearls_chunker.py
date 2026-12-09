import unittest
from scripts.corpus_build_statpearls import chunk_statpearls_nxml

NXML = """<article><front><article-meta>
<title-group><article-title>Cystic Fibrosis</article-title></title-group>
</article-meta></front><body>
<sec><title>Evaluation</title>
<p>Sweat chloride testing is the diagnostic standard for cystic fibrosis.</p>
<sec><title>Labs</title><p>Trypsinogen screening is performed in newborns.</p></sec>
</sec><p>Too short.</p></body></article>"""

class ChunkerTests(unittest.TestCase):
    def test_paragraphs_with_heading_paths(self):
        snippets = chunk_statpearls_nxml(NXML, "NBK1")
        self.assertEqual(len(snippets), 2)
        self.assertEqual(snippets[0]["id"], "NBK1_0")
        self.assertEqual(snippets[0]["title"], "Cystic Fibrosis -- Evaluation")
        self.assertEqual(snippets[1]["title"], "Cystic Fibrosis -- Evaluation -- Labs")
        self.assertIn("Trypsinogen", snippets[1]["content"])
