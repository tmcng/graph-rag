"""Per-chat context for the two independent retrieval pipelines."""
from __future__ import annotations

import re

# Bound only prior messages. The current question and retrieved sources are separate.
HISTORY_BYTES = 24_000


def history_messages(turns, pipeline, budget=HISTORY_BYTES):
    """Keep the latest exchanges, sharing user questions but never the other model's answers."""
    pairs = []
    for turn in reversed(turns):
        if all(not turn.get(key) or turn[key].error for key in ("rag", "graphrag")):
            continue
        result = turn[pipeline]
        question = turn["question"].strip()
        answer = result.answer.strip() if result and not result.error else ""
        separator = int(bool(pairs) and not answer)
        size = len(question.encode()) + len(answer.encode()) + separator
        if size > budget:
            if not pairs:
                question = question.encode()[:budget].decode(errors="ignore")
                answer = answer.encode()[:budget - len(question.encode())].decode(errors="ignore")
            else:
                break
        pairs.append((question, answer))
        budget -= size
        if budget <= 0:
            break
    messages = []
    for question, answer in reversed(pairs):
        if messages and messages[-1]["role"] == "user":
            messages[-1]["content"] += "\n" + question
        else:
            messages.append({"role": "user", "content": question})
        if answer:
            messages.append({"role": "assistant", "content": answer})
    return messages


def retrieval_question(question, history):
    """Keep current terms first and add a short topic hint for elliptical follow-ups."""
    if not history:
        return question
    words = question.casefold()
    refers_back = re.search(
        r"\b(ông ấy|bà ấy|ông ta|người này|người đó|họ|vị vua này|vị vua đó|"
        r"trước đó|sau đó|vừa rồi|vừa nêu|ở trên|như vậy|khi ấy|khi đó|nói tiếp|"
        r"giải thích thêm|tóm tắt lại|còn ông|còn bà|này|đó)\b", words
    )
    tokens = question.split()
    named = any(a[0].isupper() and b[0].isupper() for a, b in zip(tokens, tokens[1:]))
    if not refers_back and (named or (len(tokens) > 9 and not words.startswith(("ông ", "bà ")))):
        return question
    previous = [m["content"] for m in history if m["role"] == "user"]
    hints = []
    for prior in reversed(previous):
        hints.append(prior[:140])
        tokens = prior.split()
        if any(a[0].isupper() and b[0].isupper() for a, b in zip(tokens, tokens[1:])):
            break
        if len(hints) == 3:
            break
    return " ".join([question, *hints])
