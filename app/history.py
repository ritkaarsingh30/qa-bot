"""Single responsibility: turn chat messages into plain text that a prompt can read.

The graph stores messages as LangChain message objects. Putting the list straight into an
f-string gives the model Python reprs (HumanMessage(content=..., additional_kwargs=...)),
which wastes tokens and hides who said what. This module writes them as "role: text" lines.
"""

ROLE_NAMES = {"human": "user", "user": "user", "ai": "assistant", "assistant": "assistant"}


def _role_and_text(message) -> tuple[str, str]:
    """Read the role and text from a message object, a dict or a (role, text) tuple."""
    if isinstance(message, dict):
        role, text = message.get("role", ""), message.get("content", "")
    elif isinstance(message, (tuple, list)):
        role, text = message[0], message[1]
    else:
        role, text = getattr(message, "type", ""), getattr(message, "content", "")
    if not isinstance(text, str):
        text = str(text)
    return ROLE_NAMES.get(role, role), text.strip()


def format_history(messages: list, max_messages: int = 6) -> str:
    """Return the last max_messages messages as "role: text" lines, oldest first.

    Returns "(none)" for an empty history, so a prompt never shows a blank section.
    """
    recent = messages[-max_messages:] if max_messages else messages
    lines = []
    for m in recent:
        role, text = _role_and_text(m)
        if text:
            lines.append(f"{role}: {text}")
    return "\n".join(lines) if lines else "(none)"
