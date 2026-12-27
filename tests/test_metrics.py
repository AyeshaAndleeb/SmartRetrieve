from smartretrieve.metrics import best_f1, contains_answer, exact_match, normalize, score, token_f1


def test_normalize():
    assert normalize("The  Beatles!") == "beatles"
    assert normalize("An apple, a day") == "apple day"


def test_exact_match_uses_any_alias():
    assert exact_match("the USA.", ["United States", "USA"]) == 1
    assert exact_match("Canada", ["United States", "USA"]) == 0


def test_containment_needs_whole_words():
    assert contains_answer("It was Paris, France", ["Paris"]) == 1
    assert contains_answer("parish church", ["Paris"]) == 0
    assert contains_answer("anything", ["the", ""]) == 0  # aliases that normalise to nothing


def test_token_f1():
    assert token_f1("Barack Obama", "Barack Obama") == 1
    assert abs(token_f1("Barack Hussein Obama", "Barack Obama") - 0.8) < 1e-9
    assert token_f1("x", "y") == 0
    assert token_f1("", "y") == 0


def test_empty_prediction_scores_zero():
    assert score("", ["Paris"]) == {"accuracy": 0, "em": 0, "f1": 0}
    assert best_f1("Paris", []) == 0
