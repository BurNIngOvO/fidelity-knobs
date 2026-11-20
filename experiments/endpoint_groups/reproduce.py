"""Relocate the unchanged archive arithmetic into an explicit new output directory."""
from pathlib import Path
import argparse,json,shutil,subprocess,sys
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--inputs',type=Path,required=True);p.add_argument('--expected',type=Path)
 p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 if not a.inputs.is_file():p.error('Missing endpoint macro-AUC input CSV')
 if a.expected is not None and not a.expected.is_file():p.error('Missing expected summary CSV')
 if a.output.exists():p.error('Use a new output directory')
 a.output.mkdir(parents=True)
 shutil.copyfile(a.inputs,a.output/'endpoint_auc_inputs.csv')
 if a.expected:shutil.copyfile(a.expected,a.output/'endpoint_group_comparison.csv')
 script=Path(__file__).with_name('original')/'reproduce_endpoint_groups.py'
 shutil.copyfile(script,a.output/script.name)
 return subprocess.call([sys.executable,'-B',str((a.output/script.name).resolve())])
if __name__=='__main__':raise SystemExit(main())
