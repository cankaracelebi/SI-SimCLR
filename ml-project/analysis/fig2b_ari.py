"""Fig 2B batch ARI: runs fig2c_ari.py with --target_label experiment --batch_mode False.
Usage: python ml-project/analysis/fig2b_ari.py [--quick]"""
import runpy
import sys
from pathlib import Path

sys.argv = [sys.argv[0], '--target_label', 'experiment', '--batch_mode', 'False', *sys.argv[1:]]
runpy.run_path(str(Path(__file__).with_name('fig2c_ari.py')), run_name='__main__')
