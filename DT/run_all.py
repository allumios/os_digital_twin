"""
Runs the whole digital twin and keeps the printed results.

    python run_all.py            everything, one to two minutes
    python run_all.py --tests    the tests as well

Order: the main pipeline and the sensor checks write the tables that the other scripts
read, so they come first. The rest does not depend on each other and runs side by side.
Results: output/ (tables, one log per script, run_log.txt with all of them), figures/.
"""
import os
import subprocess
import sys
import time

FIRST = ['run_digital_twin.py', 'sensor_checks.py']
THEN = ['run_stiffness_bounds.py', 'run_moving_base.py', 'run_response.py',
        'run_nested_sets.py', 'synthetic_check.py']
HERE = os.path.dirname(os.path.abspath(__file__))
LOGS = os.path.join('output', 'logs')


def run(scripts):
    """Starts the scripts together, waits for all, returns the names of those that failed."""
    jobs = []
    for name in scripts:
        log = open(os.path.join(LOGS, name.replace('.py', '.txt')), 'w')
        args = [sys.executable, '-m', 'pytest', '-q', 'tests'] if name == 'tests.py' else [sys.executable, name]
        jobs.append((name, log, subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT)))
    failed = []
    for name, log, job in jobs:
        code = job.wait()
        log.close()
        print(f'  {name:26s}' + ('done' if code == 0 else f'FAILED, see {log.name}'))
        if code:
            failed.append(name)
    return failed


def main():
    os.chdir(HERE)
    os.makedirs(LOGS, exist_ok=True)
    os.makedirs('figures', exist_ok=True)
    start = time.time()
    steps = [FIRST, THEN + (['tests.py'] if '--tests' in sys.argv else [])]
    done = []
    for scripts in steps:
        done += scripts
        if run(scripts):
            sys.exit('stopped, the next steps need these results')
    with open(os.path.join('output', 'run_log.txt'), 'w') as out:
        for name in done:
            with open(os.path.join(LOGS, name.replace('.py', '.txt'))) as fh:
                out.write('#' * 90 + f'\n#  {name}\n' + '#' * 90 + '\n' + fh.read() + '\n')
    print(f'  all results are in output/ and figures/, {time.time() - start:.0f} s')


if __name__ == '__main__':
    main()
