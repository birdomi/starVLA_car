#!/bin/bash
#SBATCH --job-name=prepare_smplx30
#SBATCH --partition=hrs
#SBATCH --nodes=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=400G
#SBATCH --output=slurm-%x-%j.out
# CPU-only Slurm job: prepare_smplx30.py (UnifoLM_WBT + Omega-HOME + mncai -> 30 fps SMPL-X), 32 workers x 4 threads.
# Every stage skips what an earlier run finished (cached extracts / fits), so a job cut by the time limit is resumed by
# submitting it again. Submit from the repository root:
#   sbatch --export=ALL,PYLIB=<dir with h5py / smplx> examples/realRobots/UnitreeG1_WholeBody/train_files/submit_prepare_smplx30.sh \
#       /hrds/scratch/ygyu/data/smplx30 /hrds/scratch/ygyu/models/smplx_partial
DST=${1:?usage: sbatch $0 <dst> <smplx model dir>}; MODEL=${2:?}
: "${PYLIB:?set PYLIB to the directory with h5py and smplx}"
PY=${PYTHON:-/hrds/scratch/ygyu/envs/starVLA/bin/python}
cd "${SLURM_SUBMIT_DIR:-$PWD}"
exec env OMP_NUM_THREADS=4 "$PY" -c "
import sys
sys.path.append('$PYLIB'); sys.path.insert(0, 'examples/realRobots/UnitreeG1_WholeBody')
sys.argv = ['prepare_smplx30.py', '$DST', '--model', '$MODEL', '--workers', '32', '--threads', '4']
import prepare_smplx30  # a module, not __main__: the spawned workers import its functions by name
prepare_smplx30.main()
"
