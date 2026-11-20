"""Plan or execute the published 3-probe/3-size/3-repeat workload on a new output root.

This relocated driver uses the released fixed probe implementation. It is a
new measurement producer, not an assertion that old timing observations repeat.
"""
from pathlib import Path
import argparse,json,os,subprocess,sys
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
 p.add_argument('--reference-freeze',type=Path);p.add_argument('--execute',action='store_true')
 a=p.parse_args();output=a.output.resolve()
 if output.exists():p.error('Use a new output directory')
 cmd=[sys.executable,'-B',str(Path(__file__).with_name('benchmark.py'))]
 print(json.dumps({'command':cmd,'output':str(output),'sizes':[50000,200000,791096],
  'probes':['timing_gmm','sequence','hybrid'],'repeats':3,'seed':42,'execute':a.execute}))
 if not a.execute:return 0
 output.mkdir(parents=True)
 env=dict(os.environ,FIDELITY_SCALABILITY_OUT=str(output),PYTHONDONTWRITEBYTECODE='1')
 if a.reference_freeze:env['FIDELITY_SCALABILITY_REFERENCE']=str(a.reference_freeze.resolve())
 return subprocess.call(cmd,env=env)
if __name__=='__main__':raise SystemExit(main())
