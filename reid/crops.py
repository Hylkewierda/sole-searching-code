"""The four crops of research question 4, as fixed rules on shoe boxes, so renders and real frames are cut
the same way (real frames: the detector's boxes; renders: the ground-truth boxes).

  A  one shoe: the shoe box
  B  one shoe with the trouser hem: the shoe box stretched upwards by HEM x its own height
  C  the pair: one box around both shoes of the walker
  D  the pair with the trouser hem: C stretched upwards by HEM x the taller shoe box

Every crop gets a margin of MARGIN x its size on each side and is clipped to the image. Boxes are
[x1, y1, x2, y2] in pixels.
"""

HEM = 1.0      # one shoe height above the shoe reaches just over the hem of most trousers in the renders
MARGIN = 0.1


def _pad(box, width, height):
    x1, y1, x2, y2 = box
    mx, my = MARGIN * (x2 - x1), MARGIN * (y2 - y1)
    return [max(0, int(round(x1 - mx))), max(0, int(round(y1 - my))),
            min(width, int(round(x2 + mx))), min(height, int(round(y2 + my)))]


def _up(box, dy):
    return [box[0], box[1] - dy, box[2], box[3]]


def crop_boxes(shoe_boxes, width, height):
    """shoe_boxes: the boxes of one walker in one frame (one or two). Returns {"A": [...], "B": [...], "C": box,
    "D": box}: A and B per shoe, C and D once (with one visible shoe, C is that shoe's box)."""
    if not shoe_boxes:
        return {"A": [], "B": [], "C": None, "D": None}
    pair = [min(b[0] for b in shoe_boxes), min(b[1] for b in shoe_boxes),
            max(b[2] for b in shoe_boxes), max(b[3] for b in shoe_boxes)]
    tallest = max(b[3] - b[1] for b in shoe_boxes)
    return {"A": [_pad(b, width, height) for b in shoe_boxes],
            "B": [_pad(_up(b, HEM * (b[3] - b[1])), width, height) for b in shoe_boxes],
            "C": _pad(pair, width, height),
            "D": _pad(_up(pair, HEM * tallest), width, height)}
