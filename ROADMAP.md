# Roadmap

## Version 3 (data ready on this branch, not trained yet)

Results of version 2, on phrases it had never seen (`src/compare.py`):

| Exam | v1 | v2 |
|---|---|---|
| Short phrases | 42% | 71% |
| Formal phrases | 47% | 73% |
| Copying numbers | 44% | 72% |
| Actions | 0% | 97% |
| Refusals | 4% | 21% |
| Owner's questions | 2 of 5 | 4 of 5 |

What version 3 changes, and why:

- **Refusals:** many more ways of asking for what it must refuse. When version 2 failed to
  refuse, it always suggested a harmless read-only command, never an action.
- **Numbers:** the model writes `{n}` and the code copies the number from the request.
- **Disk cleanup:** "clear the disk" was answered with the disk usage; more phrases with "clear".
- **New checks:** name resolution, internet, failed system services, system errors, jobs.
- **New actions:** pause and resume its own training.

To train it:

    git switch v3
    rsync -av --delete --exclude .git ./ ubuntu-server:homelab/apps/opsis/
    ssh ubuntu-server 'export KUBECONFIG=~/.kube/config; cd ~/homelab/apps/opsis && kubectl -n opsis delete job training && kubectl apply -k .'

## After that

1. The `opsis` terminal (branch `cli`): real answers, confirmation before actions, history.
2. Wrong answers marked with `/wrong` become training data for the next version.
3. A fixed diagnosis script for pods in CrashLoopBackOff.
