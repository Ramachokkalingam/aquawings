from aquawatch.detector import without_repeats

LEFT, RIGHT, BOTH = (0, 0, 10, 10), (12, 0, 22, 10), (0, 0, 22, 10)


def test_two_people_win_over_one_box_around_both():
    assert without_repeats([BOTH, LEFT, RIGHT], [0.9, 0.4, 0.4]) == [1, 2]


def test_the_surer_box_wins_when_two_cover_one_person():
    assert without_repeats([(0, 0, 10, 10), (0, 0, 11, 12)], [0.3, 0.8]) == [1]
    assert without_repeats([(0, 0, 10, 10), (0, 0, 11, 12)], [0.8, 0.3]) == [0]


def test_people_next_to_each_other_are_both_kept():
    assert without_repeats([LEFT, (6, 0, 16, 10)], [0.5, 0.5]) == [0, 1]
