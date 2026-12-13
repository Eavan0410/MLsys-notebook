#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
export COURSE="${COURSE:-$HOME/Desktop/AI}"
PY="${PYTHON:-python3}"
mkdir -p results
run() { echo "Running $1"; "$PY" "$1"; }
case "${1:-all}" in
  all|public|figures|game|models|private|tests) ;;
  *) echo "Use all, public, private, game, models, tests or figures"; exit 2;;
esac
SK="${SKLEARN_PYTHON:-$PY}"
case "${1:-all}" in
  all|public|game|models)
    if ! "$SK" -c "import sklearn" 2>/dev/null && [[ -x /opt/anaconda3/bin/python ]]; then
      SK=/opt/anaconda3/bin/python
    fi
    "$SK" -c "import sklearn"
    ;;
esac
if [[ ${1:-all} == all || ${1:-} == private ]]; then
  for f in C3/train.csv C3/test.csv C5/coms4701-project-starter.zip; do
    [[ -r "$COURSE/hw/coding hw/$f" ]] || { echo "Missing $f under COURSE=$COURSE. Try ./run_all.sh public"; exit 1; }
  done
fi
if [[ ${1:-} != figures ]]; then "$PY" -m unittest discover -s tests -p test_project.py; fi
case "${1:-all}" in
  tests) "$PY" -m unittest discover -s tests -p test_results.py; exit 0;;
  all|public) run search/puzzle.py; run transformer/copy_task.py;;
esac
case "${1:-all}" in
  all|public|game) run planning/bench.py; run planning/budget.py; run planning/holdout.py; run planning/diagnose.py;;
esac
case "${1:-all}" in
  all|public|game|models)
    "$SK" planning/check_models.py
    "$SK" planning/models.py
    "$SK" planning/compare.py
    ;;
esac
case "${1:-all}" in
  all|private) run perception/bench.py; run agents/evaluate.py;;
esac
"$PY" -m unittest discover -s tests -p test_results.py
run figures/make_figures.py
