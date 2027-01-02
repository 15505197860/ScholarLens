from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
import pymupdf

from scholarlens.figure_ranking import named_papers, ranking_bonus


class FigureRankingTests(TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.blip = self.pdf("first.pdf", "BLIP: Bootstrapping Language-Image Pre-training")
        self.blip2 = self.pdf("second.pdf", "BLIP-2: Bootstrapping with Frozen Models")
        self.ppo = self.pdf("third.pdf", "Proximal Policy Optimization Algorithms")

    def pdf(self, filename, title):
        path = self.folder / filename
        with pymupdf.open() as doc:
            doc.new_page().insert_text((60, 80), title)
            doc.set_metadata({"title": title})
            doc.save(path)
        return str(path)

    def test_versioned_name_does_not_also_match_base_name(self):
        paths = [self.blip, self.blip2, self.ppo]
        self.assertEqual(named_papers("BLIP-2 的图", paths), {self.blip2})
        self.assertEqual(named_papers("BLIP 的图", paths), {self.blip})

    def test_paper_and_type_bonus_only_apply_to_matching_source(self):
        records = [[self.ppo, 6, "Table 1: Results", []],
                   [self.ppo, 7, "Figure 2: Results", []],
                   [self.blip, 3, "Table 1: Results", []]]
        np.testing.assert_allclose(ranking_bonus("PPO 的结果表", records), [0.36, 0.24, 0])
        self.assertFalse(np.any(ranking_bonus("平均归一化得分表", records)))
        self.assertFalse(np.any(ranking_bonus("APPO 的结果表", records)))
