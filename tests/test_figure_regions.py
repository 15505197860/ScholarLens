from unittest import TestCase

from pymupdf import Rect

from scholarlens.figures import figure_region, table_region


class FigureRegionTests(TestCase):
    def test_merge_components_and_labels_without_neighboring_figure(self):
        caption = Rect(100, 220, 500, 250)
        neighboring_caption = Rect(525, 220, 680, 250)
        seed = Rect(435, 166, 518, 215)
        diagram = Rect(112, 73, 480, 212)
        input_image = Rect(105, 94, 170, 148)
        neighbor = Rect(514, 82, 675, 217)
        label = Rect(96, 174, 130, 190)
        region = figure_region(seed, caption, [seed, diagram, input_image, neighbor],
                               [label], [caption, neighboring_caption])
        self.assertEqual(region, Rect(96, 73, 518, 215))

    def test_keep_table_rows_when_neighbor_caption_grazes_rule(self):
        class Page:
            def get_drawings(self):
                return [{"rect": Rect(x0, y, x1, y)}
                        for x0, y, x1 in [(108, 84, 344), (108, 98, 344), (108, 245, 344),
                                          (343, 142, 504), (343, 240, 504)]]

        caption = Rect(117, 72, 315, 82)
        neighbor = Rect(342, 91, 503, 140)
        rows = Rect(114, 102, 338, 243)
        region = table_region(Page(), caption, [caption, neighbor], [rows])
        self.assertEqual(region, Rect(108, 83.5, 344, 245.5))
