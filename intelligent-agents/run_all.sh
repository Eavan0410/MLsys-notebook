#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
export COURSE="${COURSE:-$PWD/data}"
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
    "$SK" -c "import sklearn" || {
      echo "Install requirements.txt or set SKLEARN_PYTHON to an interpreter with scikit-learn." >&2
      exit 1
    }
    ;;
esac
if [[ ${1:-all} == all || ${1:-} == private ]]; then
  for f in C3/train.csv C3/test.csv C5/coms4701-project-starter.zip; do
    [[ -r "$COURSE/hw/coding hw/$f" ]] || { echo "Missing $COURSE/hw/coding hw/$f. Set COURSE or run ./run_all.sh public"; exit 1; }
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
