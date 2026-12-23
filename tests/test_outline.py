import cv2
import numpy as np

from poe2layout.outline import denoise_map, finished_map


def test_denoise_keeps_what_you_walked_past():
    m = np.zeros((600, 900), np.uint8)
    cv2.rectangle(m, (50, 50), (400, 400), 255, 3)          # the main body of the map
    cv2.circle(m, (470, 220), 6, 255, 2)                     # a small pillar next to the route
    cv2.rectangle(m, (650, 450), (850, 580), 255, 3)        # a big scrap far from the route
    m[300:303, 300:303] = 255                                # a speck
    body, pillar, scrap, speck = (50, 200), (220, 464), (450, 700), (301, 301)

    out = denoise_map(m)                                     # no route, so size decides
    assert out[body] and out[scrap] and not out[pillar] and not out[speck]
    out = denoise_map(m, path=[(100, 100), (380, 220), (480, 230)])     # with a route, nearness decides
    assert out[body] and out[pillar] and not out[scrap] and not out[speck]
    assert set(np.unique(out)) == {0, 255}


def test_finished_map_keeps_only_what_the_outline_encloses_or_you_walked_past():
    m = np.zeros((700, 900), np.uint8)
    cv2.rectangle(m, (100, 100), (500, 500), 255, 3)         # the outer wall...
    m[98:103, 280:320] = 0                                   # ...with a gap in it
    cv2.circle(m, (400, 400), 8, 255, 2)                     # a pillar 140 px from the route
    cv2.line(m, (530, 180), (640, 180), 255, 3)              # a separate wall you walked along
    cv2.line(m, (200, 560), (260, 590), 255, 3)              # scraps outside: below the wall...
    cv2.line(m, (300, 50), (340, 50), 255, 3)                # ...and above it, near the gap
    path = [(200, 200), (260, 440), (300, 180), (620, 180)]

    assert (finished_map(m, None) == denoise_map(m)).all()   # no route to go by
    before, out = denoise_map(m, path=path), finished_map(m, path)
    outer, pillar, walked, below, above = (300, 100), (400, 408), (180, 600), (575, 230), (50, 320)
    assert all(before[at] for at in (outer, pillar, walked, below, above))
    assert out[outer] and out[pillar] and out[walked] and not out[below] and not out[above]
    m[below[0] - 20:below[0] + 20, below[1] - 40:below[1] + 40] = 0
    m[above[0] - 5:above[0] + 5, above[1] - 40:above[1] + 40] = 0
    assert (out == m).all()                                  # nothing else changed


def test_finished_map_keeps_the_biggest_part_away_from_the_route():
    m = np.zeros((400, 400), np.uint8)
    cv2.line(m, (100, 100), (300, 100), 255, 3)
    assert (finished_map(m, [(200, 200)]) == m).all()
