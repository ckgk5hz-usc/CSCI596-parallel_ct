#!/usr/bin/env python3
"""Run meaningful numerical/integration checks and retain their actual status."""
from datetime import datetime,timezone
import json
from pathlib import Path
import sys
import unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))


def main():
    suite=unittest.defaultTestLoader.discover(str(ROOT/"tests"))
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    record={"timestamp_utc":datetime.now(timezone.utc).isoformat(),
        "run":result.testsRun,"passed":result.testsRun-len(result.errors)-len(result.failures)-len(result.skipped),
        "failed":len(result.failures),"errors":len(result.errors),"skipped":len(result.skipped),
        "success":result.wasSuccessful(),"skip_reasons":[{"test":str(t),"reason":r} for t,r in result.skipped]}
    output=ROOT/"results/final/test_status.json";output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(record,indent=2)+"\n")
    return 0 if result.wasSuccessful() else 1


if __name__=="__main__":sys.exit(main())
