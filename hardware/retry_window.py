"""Repeat only the independent, short comparisons after a harness filename error."""
from timed_window import *
from hash_trial import run as compare,release_scratch
from finish_runtime import main as audit
def main():
    while not (E/"final-retention.json").exists():
        if seconds_left()<340:break
        time.sleep(1)
    can=seconds_left()>=340 and (E/"final-retention.json").exists()
    put(E/"retry-dispatched.json",dict(at=clocks(),remaining=seconds_left(),run=can))
    if can:
        old=E/"bench-initial.json"
        if old.exists():old.rename(E/"bench-initial-first-attempt.json")
        compare(retry=True)
    else:unpriv(R/"hash_trial.py","release")
    audit()
if __name__=="__main__":main()
