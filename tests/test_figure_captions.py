from unittest import TestCase

import pymupdf

from scholarlens.figures import page_captions


class FigureCaptionTests(TestCase):
    def test_caption_formats_and_body_references(self):
        with pymupdf.open() as pdf:
            page = pdf.new_page()
            page.insert_text((40, 40), "Figure 1: Encoder architecture.")
            page.insert_text((40, 65), "Fig. 2. Decoder architecture.")
            page.insert_text((40, 90), "Table 3 | Model variants.")
            page.insert_text((40, 115), "Figure 4 Shows how our model works.")
            page.insert_text((40, 140), "Figure 5 shows additional results.")
            page.insert_text((40, 165), "Table 6.1 lists related results.")

            prefix = "Figure 7"
            page.insert_text((40, 190), prefix, fontname="hebo")
            x = 40 + pymupdf.get_text_length(prefix, fontname="hebo")
            page.insert_text((x, 190), "Qualitative examples.")

            prefix = "Table 8"
            page.insert_text((40, 215), prefix, fontname="hebo")
            x = 40 + pymupdf.get_text_length(prefix, fontname="hebo")
            page.insert_text((x, 215), " Overview of evaluation.")
            page.insert_text((40, 240), "Figure 9A: Encoder detail.")
            page.insert_text((40, 265), "Figure 10.1: Results by model.")
            page.insert_text((40, 290), "Figure 10.1 shows the results.")

            captions = page_captions(page, page.get_text("blocks", sort=True))
            self.assertEqual([text for _, text in captions], [
                "Figure 1: Encoder architecture.",
                "Fig. 2. Decoder architecture.",
                "Table 3 | Model variants.",
                "Figure 7 Qualitative examples.",
                "Table 8 Overview of evaluation.",
                "Figure 9A: Encoder detail.",
                "Figure 10.1: Results by model.",
            ])
