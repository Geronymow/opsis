# Roadmap

## Version 3 (in use)

Both versions took the same exam, with phrases they had never seen (`src/compare.py`):

| Exam | v2 | v3 |
|---|---|---|
| Short phrases | 70% | 95% |
| Formal phrases | 66% | 98% |
| Log lines | 66% | 100% |
| Actions | 83% | 94% |
| Refusals | 47% | 53% |
| Owner's questions | 4 of 5 | 4 of 5 |

In a sample of 60 requests it should refuse, 28 were not refused. All 28 got a read-only
command, never an action.

## Next

1. Refusals: "turn off grafana" is answered with its status instead of a refusal.
2. Refuse meaningless or off-topic requests, such as "what is your favorite color".
3. Wrong answers marked with `/wrong` become training data for the next version.
4. A fixed diagnosis script for pods in CrashLoopBackOff.
