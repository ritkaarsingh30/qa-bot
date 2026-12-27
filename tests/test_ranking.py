from app.ranking import is_list_question, rrf_fuse


def test_rrf_rewards_ids_ranked_well_by_both_lists():
    dense = ["a", "b", "c"]
    keyword = ["c", "a", "d"]
    fused = rrf_fuse([dense, keyword])
    assert fused[0] == "a"  # 1st and 2nd beats c's 3rd and 1st
    assert set(fused) == {"a", "b", "c", "d"}


def test_rrf_with_one_list_keeps_its_order():
    assert rrf_fuse([["x", "y", "z"]]) == ["x", "y", "z"]


def test_list_questions_are_detected():
    assert is_list_question("list all the error codes in langgraph")
    assert is_list_question("What stream modes are there?")
    assert is_list_question("What are the ways LangGraph lets me handle a node that fails?")


def test_ordinary_questions_are_not_list_questions():
    assert not is_list_question("What is a reducer?")
    assert not is_list_question("how do I add memory?")
