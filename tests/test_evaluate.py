from medtag.evaluate import worst_errors

SENTENCES = [
    ["Naloxone", "reverses", "clonidine", "."],
    ["acute", "renal", "failure", "after", "lithium"],
    ["no", "entities", "here"],
]
TRUE = [
    ["B-Chemical", "O", "B-Chemical", "O"],
    ["B-Disease", "I-Disease", "I-Disease", "O", "B-Chemical"],
    ["O", "O", "O"],
]


def test_correct_sentences_are_excluded():
    assert worst_errors(SENTENCES, TRUE, TRUE, n=20).empty


def test_ranks_by_error_count():
    pred = [
        ["B-Chemical", "O", "O", "O"],  # 1 missed
        ["O", "B-Disease", "I-Disease", "O", "B-Disease"],  # boundary + wrong type: 2 missed, 2 spurious
        ["O", "O", "O"],
    ]
    df = worst_errors(SENTENCES, TRUE, pred, n=20)
    assert df["n_errors"].tolist() == [4, 1]
    top = df.iloc[0]
    assert top["missed"] == "Disease: acute renal failure | Chemical: lithium"
    assert top["spurious"] == "Disease: renal failure | Disease: lithium"
    assert df.iloc[1]["missed"] == "Chemical: clonidine"


def test_keeps_top_n():
    pred = [["O"] * len(s) for s in SENTENCES]
    assert len(worst_errors(SENTENCES, TRUE, pred, n=1)) == 1
