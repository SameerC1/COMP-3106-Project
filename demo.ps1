# Demo shortcuts. Load once per terminal, from the repo root:  . .\demo.ps1
# Then type a shortcut name. "dhelp" lists them.
$env:PYTHONDONTWRITEBYTECODE = "1"   # same as python -B: don't rewrite tracked .pyc files

function dtests   { python -m pytest -q test_evaluation.py test_repair_search.py test_chromosome_expansion.py regression_suite.py }
function dconfig  { python -c "import json; c=json.load(open('configs/benchmark.json')); c.update(split_seeds=[42,43,44,45,46], candidate_budget=8, search_seed=42); json.dump(c, open('results/demo_config.json','w'), indent=2)" }
function drun     { python benchmark_runner.py --mode benchmark --config results/demo_config.json --datasets wdbc --with-search --output-dir results/demo_live }
function dhook    { python demo_show.py hook }
function dverdict { python demo_show.py verdicts }
function dwhy     { python demo_show.py why }
function dtried   { param([string]$c = "all_leaks") python demo_show.py tried $c }
function dcheck   { python demo_show.py check }

function dhelp {
@"
dtests            run the 32 tests (about 3 s)
dconfig           write results\demo_config.json (day before)
drun              live benchmark, WDBC, 5 splits (about 30 s)
dhook             clean vs scaler_leak: same scores, scaler flagged
dverdict          verdict for every condition and method
dwhy              why each repair was accepted or rejected
dtried <cond>     what each method tried, e.g. dtried combined_leak
dcheck            PASS/FAIL sanity check of the three demo cases
"@
}
Write-Host "Demo shortcuts loaded. Type dhelp for the list."
