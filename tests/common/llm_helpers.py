import re
import time

from fastapi import status


def word_tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def repeated_token_ratio(text: str) -> float:
    tokens = word_tokens(text)
    if not tokens:
        return 0.0
    return (len(tokens) - len(set(tokens))) / len(tokens)


def count_repeated_ngrams(text: str, n: int) -> int:
    tokens = word_tokens(text)
    if len(tokens) < n:
        return 0

    seen: set[tuple[str, ...]] = set()
    repeated = 0
    for i in range(len(tokens) - n + 1):
        ngram = tuple(tokens[i : i + n])
        if ngram in seen:
            repeated += 1
        else:
            seen.add(ngram)
    return repeated


def wait_model_load(client, model_name: str, timeout_seconds: int = 600):
    """Wait for model to finish loading within the configured timeout."""
    response = client.get(f"/v1/models/{model_name}")

    poll_interval_seconds = 5
    max_polls = max(1, (timeout_seconds + poll_interval_seconds - 1) // poll_interval_seconds)
    poll_count = 0
    while response.json()["data"]["ready"] != True:
        time.sleep(poll_interval_seconds)
        response = client.get(f"/v1/models/{model_name}")
        poll_count += 1
        assert poll_count < max_polls, f"Model loading timed out after {timeout_seconds} seconds"


def unload_model(client, model_name: str):
    """Unload a model if it's loaded."""
    response = client.get(f"/v1/models/{model_name}")
    if response.status_code != status.HTTP_404_NOT_FOUND:
        response = client.delete(f"/v1/models/{model_name}")
