#!/bin/bash
# Job-started hook of the self-hosted GPU runner: refuses every job that is not this repository's
# own code. docs/ci.md, "Standing up the self-hosted runner".
#
# The workflow's `if:` cannot do this: a fork's pull request runs the fork's copy of ci.yml, which
# may drop the condition and name the runner's labels. This file is the runner owner's, copied out
# of the checkout and named by ACTIONS_RUNNER_HOOK_JOB_STARTED in the runner's .env, so no pull
# request can edit it.
#
# A non-zero exit fails the job, but the runner would still run a step marked `if: always()`, so a
# refusal also kills the worker process that runs the steps. The runner service outlives it.
set -u

repo=${BATCHLAS_RUNNER_REPO:-jonasdelacour/BatchLAS}

refuse() {
    echo "::error::runner hook: refused: $1"
    pid=$PPID
    while [ "${pid:-0}" -gt 1 ]; do
        if [ "$(ps -o comm= -p "$pid")" = Runner.Worker ]; then
            kill -KILL "$pid"
            break
        fi
        pid=$(ps -o ppid= -p "$pid" | tr -d ' ')
    done
    exit 1
}

reason=$(python3 -I - "$repo" <<'EOF'
import json, os, sys

want = sys.argv[1].lower()
event = os.environ.get("GITHUB_EVENT_NAME", "")
if os.environ.get("GITHUB_REPOSITORY", "").lower() != want:
    sys.exit(print("the job belongs to another repository"))
if event in ("push", "schedule", "workflow_dispatch"):
    sys.exit(print("ok"))
if event != "pull_request":
    sys.exit(print("event %r is not allowed on this runner" % event))
with open(os.environ["GITHUB_EVENT_PATH"], encoding="utf-8") as f:
    head = json.load(f)["pull_request"]["head"]["repo"]
name = head["full_name"] if head else "a deleted fork"
print("ok" if name.lower() == want else "the pull request comes from %s" % name)
EOF
) || refuse "the event payload could not be read"

[ "$reason" = ok ] || refuse "$reason"
echo "runner hook: $repo, event $GITHUB_EVENT_NAME: allowed"
