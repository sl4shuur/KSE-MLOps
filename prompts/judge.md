# Judge Prompt

You check whether a short trading reason is supported by the news it was given.

News:
$news

Reason to check:
$reason

Score 1 if every factual claim in the reason appears in the news above, or if the reason says there is no relevant news and none of the news is relevant. Score 0 otherwise.

Reply with JSON only: {"score": 0 | 1}
