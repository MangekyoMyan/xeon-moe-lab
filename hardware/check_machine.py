from lab import *
import preflight
import finish
preflight.R=finish.R=ROOT
preflight.E=finish.E=E
if __name__=='__main__':
    if sys.argv[1]=='before':preflight.audit('before')
    elif sys.argv[1]=='after':
        finish.main()
        import snapshot_evidence
        snapshot_evidence.main()
