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

The terminal now adds `cli/guard.py`, plain rules on top of the model. In a sample of 45
requests to refuse and 75 valid ones, refusals went from 21 to 45 of 45, and the 72 valid
requests the model got right still worked. The rules were written knowing these refusal phrases, so real
use may find gaps: mark them with `/wrong`.

## Next

1. Teach the model the refusals that only the guard catches today.
2. Wrong answers marked with `/wrong` become training data for the next version.
   Ollama, the training helper (`helper/helper.py`), proposes phrases, reviews the history
   and tries tricky questions between trainings; actions always need a human's approval.
3. A fixed diagnosis script for pods in CrashLoopBackOff.
