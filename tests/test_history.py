from langchain_core.messages import AIMessage, HumanMessage

from app.history import format_history


def test_message_objects_become_role_lines():
    msgs = [HumanMessage("how do I add memory?"), AIMessage("Use a checkpointer.")]
    assert format_history(msgs) == "user: how do I add memory?\nassistant: Use a checkpointer."


def test_dicts_and_tuples_are_accepted():
    msgs = [{"role": "user", "content": "hi"}, ("assistant", "hello")]
    assert format_history(msgs) == "user: hi\nassistant: hello"


def test_keeps_only_the_most_recent_messages():
    msgs = [("user", str(i)) for i in range(10)]
    assert format_history(msgs, max_messages=2) == "user: 8\nuser: 9"


def test_empty_history_is_marked():
    assert format_history([]) == "(none)"
