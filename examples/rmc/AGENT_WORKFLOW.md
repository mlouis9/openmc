# Where agents make changes, and how they reach GitHub

Every agent working on the RMC project reads this before writing a file. The technical guide is
`RMC_Agent_Guide.md`; the running record is `RMC_Living_Synthesis.md`.

## 1. The copies of the repository

| copy | where | branch | who writes | who pushes |
|---|---|---|---|---|
| GitHub (canonical) | `https://github.com/mlouis9/openmc` | `rmc-continuous-forward` | nobody directly | Matthew, or a Claude Code session he has approved |
| Matthew's machine, main checkout | host `~/projects/openmc/rmc/openmc`, container `/workspaces/rmc/openmc` | leave it alone (the worktree holds the RMC branch) | nobody | — |
| Matthew's machine, RMC worktree | host `~/projects/openmc/rmc/openmc-cf`, container `/workspaces/rmc/openmc-cf` | local `cf-campaign`, tracking `origin/rmc-continuous-forward` | agents with access to this folder | Matthew (section 3) |
| Claude Code cloud clone | `/home/claude/ommc` | `rmc-continuous-forward` | the Claude Code session | that session, only after Matthew approves each push |
| Bitterroot | `$RMCDIR/openmc-cf` (`/scratch/louimatt3/rmc/openmc-cf`) | `rmc-continuous-forward` | nobody (pull only) | — |

`openmc-cf` is a git worktree of `openmc`. Its `.git` file points at the **container** path
(`gitdir: /workspaces/rmc/openmc/.git/worktrees/openmc-cf`), so on the host every git command fails
with "not a git repository". Either run git inside the devcontainer, or make the pointer relative once
(it then works on the host and in the container, because the container mounts the same folder):

```bash
# on the host, once
cd ~/projects/openmc/rmc
echo "gitdir: ../openmc/.git/worktrees/openmc-cf" > openmc-cf/.git
echo "../../../../openmc-cf/.git" > openmc/.git/worktrees/openmc-cf/gitdir
git -C openmc-cf status      # should now work on the host too
```

## 2. Where an agent writes

All project code and reports live under `examples/rmc/` on `rmc-continuous-forward`:

| kind | directory |
|---|---|
| production solver (Python) | `examples/rmc/*.py`, `examples/rmc/production/` |
| C++ kernels | `src/rmc/`, `include/openmc/rmc/` (rebuild needed) |
| diagnostic labs and gates | `examples/rmc/gates/` |
| local and HPC campaigns | `examples/rmc/campaign/`, `examples/rmc/campaign/hpc/` |
| exactly solvable laboratory | `examples/rmc/theory_lab/` |
| reports (LaTeX, one file each) | `examples/rmc/reports/`; the book in `examples/rmc/reports/book/` |
| record | `examples/rmc/RMC_Living_Synthesis.md` (add a §0.5 entry and a change-log line per round) |

Rules:

1. **Write only in the RMC worktree** (`openmc-cf`, or the cloud clone). Never in the main checkout
   `openmc`, never in a fresh copy elsewhere.
2. **Start from the current branch.** Before writing, inside the container:
   `cd /workspaces/rmc/openmc-cf && git pull --ff-only`. An agent that cannot run git must say so,
   so that Matthew pulls first.
3. **Do not commit outputs**: run directories, `.npz`/`.h5` packs, `_cache/`, `hpc_out*`. Results
   are summarized in the synthesis and the reports; raw outputs stay in `~/projects/openmc/rmc/hpc_out*`
   or on scratch.
4. **HPC is Slurm** on Bitterroot and Sawtooth (account through `--wckey=$HPC_PROJECT`, environment
   through `source $HPC_ENV`). Reuse `campaign/hpc/submit_slurm.sh` rather than writing new templates.
5. **Exactness checklist** (`RMC_Agent_Guide.md` §9) before any change to the estimator.
6. **One round, one commit**, with the trailer of the session that made it:

       Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
       Claude-Session: <that session's URL, if any>

   An agent that cannot commit leaves the message in `examples/rmc/COMMIT_MSG.txt` (not committed)
   and lists the files it added or changed at the end of its reply.

## 3. How Matthew pushes an agent's work

Inside the devcontainer (or on the host after the fix in section 1):

```bash
cd /workspaces/rmc/openmc-cf            # host: ~/projects/openmc/rmc/openmc-cf
git status --short                      # check the list against what the agent said it changed
git pull --rebase --autostash           # take anything pushed from the cloud session first
git add examples/rmc/<paths the agent listed>
git commit -F examples/rmc/COMMIT_MSG.txt   # or: git commit -m "rmc: ..."
rm -f examples/rmc/COMMIT_MSG.txt
git push origin HEAD:rmc-continuous-forward   # the worktree's branch is cf-campaign
```

The worktree's local branch is `cf-campaign`, which tracks `origin/rmc-continuous-forward`.
`git push origin rmc-continuous-forward` would push a different, stale local branch of that name and be
rejected as non-fast-forward. With `git config push.default upstream` set once, a plain `git push` also works.

Then on Bitterroot: `cd $RMCDIR/openmc-cf && git pull`.

**Agents with no shared folder** (for example a claude.ai chat) hand over a patch instead:
`git format-patch origin/rmc-continuous-forward -o patches/` in their own clone, or the files
themselves. Matthew applies a patch with `git am patches/*.patch` in `openmc-cf`, then pushes as above.

**The Claude Code cloud session** can also take over: give it the folder, and it copies the files into
its clone, commits and pushes after you approve. That is how the 17 December book and laboratory
reached GitHub.

## 4. Avoiding two copies diverging

The cloud clone and `openmc-cf` both push to the same branch. Whoever pushes second must
`git pull --rebase` first; never `--force`. If an agent wrote files into `openmc-cf` that the cloud
session has since pushed, `git pull` reports them as "untracked working tree files would be
overwritten": delete the local copies (they are identical) and pull again.
