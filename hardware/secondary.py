"""Start component tests when the first private process has completed; share the original deadline."""
from timed_window import *
from hash_trial import run as hardware

def main():
    receipt=E/"secondary-state.json"
    assert not receipt.exists()
    put(receipt,dict(stage="waiting",at=clocks()))
    prepared=False
    try:
        while seconds_left()>170:
            first_done=(R/"runs/live/STOP.json").is_file()
            if first_done and not prepared and (E/"new-mark.json").is_file() and seconds_left()>300:
                put(receipt,dict(stage="prepare-independent-copies",at=clocks()))
                unpriv(R/"scratch.py","warm");prepared=True
                unpriv(R/"offline_hash.py")
            windows=list(R.glob("WINDOW_BOUNDED-CONTINUATION-*.json"))
            if windows and read(windows[0]).get("restore_required") is False:
                break
            time.sleep(3)
        else:return
        if prepared and (E/"proof-return.json").exists():
            time.sleep(1)
            put(receipt,dict(stage="actual-same-manager-controls",at=clocks()))
            hardware()
    finally:
        if prepared and not (E/"scratch-release.json").exists():
            unpriv(R/"hash_trial.py","release")
        put(receipt,dict(stage="ended",at=clocks()))
if __name__=="__main__":main()
