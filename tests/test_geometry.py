import pytest

import detectionator as d


@pytest.mark.parametrize(
    ("r1", "r2", "expected"),
    [
        ((0, 0, 10, 10), (5, 5, 15, 15), 25),
        ((5, 5, 15, 15), (0, 0, 10, 10), 25),
        ((0, 0, 10, 10), (2, 2, 4, 4), 4),
        ((0, 0, 10, 10), (0, 0, 10, 10), 100),
        # Only the edges touch.
        ((0, 0, 10, 10), (10, 0, 20, 10), 0),
        ((0, 0, 10, 10), (11, 0, 20, 10), None),
        ((0, 0, 10, 10), (0, 11, 10, 20), None),
    ],
)
def test_intersection_area(r1, r2, expected):
    assert d.intersection_area(r1, r2) == expected


def test_rectangle_area():
    assert d.rectangle_area((1, 2, 4, 6)) == 12


def test_union_area():
    assert d.union_area((0, 0, 10, 10), (5, 5, 15, 15)) == 175


def test_union_area_disjoint():
    assert d.union_area((0, 0, 1, 1), (2, 2, 3, 3)) is None


@pytest.mark.parametrize(
    ("r1", "r2", "expected"),
    [
        ((0, 0, 10, 10), (0, 0, 10, 10), 1),
        ((0, 0, 10, 10), (0, 0, 10, 5), 0.5),
        ((0, 0, 10, 10), (20, 20, 30, 30), 0),
    ],
)
def test_percentage_intersecting(r1, r2, expected):
    assert d.percentage_intersecting(r1, r2) == pytest.approx(expected)


def test_rectangles_are_duplicates_includes_the_minimum_overlap():
    r1, r2 = (0, 0, 10, 10), (0, 0, 10, 5)
    assert d.rectangles_are_duplicates(r1, r2, 0.5)
    assert not d.rectangles_are_duplicates(r1, r2, 0.51)


def test_combine_rectangles():
    assert d.combine_rectangles((0, 5, 10, 15), (5, 0, 20, 10)) == (0, 0, 20, 15)


@pytest.mark.parametrize("rectangles", [[], [(0, 0, 1, 1)]])
def test_combine_intersecting_rectangles_trivial(rectangles):
    assert d.combine_intersecting_rectangles(rectangles) == rectangles


def test_combine_intersecting_rectangles():
    assert d.combine_intersecting_rectangles([(5, 5, 15, 15), (0, 0, 10, 10)]) == [
        (0, 0, 15, 15)
    ]


def test_combine_intersecting_rectangles_repeats_after_growing():
    # The first two rectangles only intersect the third.
    rectangles = [(0, 0, 10, 10), (0, 20, 10, 30), (5, 5, 15, 25)]
    assert d.combine_intersecting_rectangles(rectangles) == [(0, 0, 15, 30)]


def test_combine_intersecting_rectangles_keeps_disjoint_rectangles():
    rectangles = [(0, 0, 10, 10), (20, 20, 30, 30)]
    assert d.combine_intersecting_rectangles(rectangles) == rectangles


@pytest.mark.parametrize(
    "rectangle", [(1, 2, 4, 6), (4, 6, 1, 2), (1, 6, 4, 2), (4, 2, 1, 6)]
)
def test_rectangle_coordinates_to_coordinate_width_height(rectangle):
    assert d.rectangle_coordinates_to_coordinate_width_height(rectangle) == (1, 2, 3, 4)


def test_pad():
    assert d.pad((10, 10, 20, 20), 5) == (5, 5, 25, 25)


@pytest.mark.parametrize(
    ("factor", "expected"),
    [
        (0, (10, 10, 20, 30)),
        (1, (5, 0, 25, 40)),
        (-0.5, (12.5, 15, 17.5, 25)),
    ],
)
def test_dilate(factor, expected):
    assert d.dilate((10, 10, 20, 30), factor) == expected


def test_cast_int_truncates():
    assert d.cast_int((1.9, 2.1, 3.5, 4.0)) == (1, 2, 3, 4)


def test_translate():
    assert d.translate((1, 2, 3, 4), (10, -1)) == (11, 1, 13, 3)


def test_scale():
    assert d.scale((1, 2, 3, 4), (2, 10)) == (2, 20, 6, 40)


def test_clamp():
    assert d.clamp((-5, -5, 50, 50), (20, 30)) == (0, 0, 20, 30)
    assert d.clamp((0, 0, 50, 50), (20, 30), (5, 6)) == (5, 6, 20, 30)
    assert d.clamp((1, 2, 3, 4), (20, 30)) == (1, 2, 3, 4)
