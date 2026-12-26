# Resolve the repository root without a machine-specific path.
# Submit Slurm jobs from the repository root, or set NPSCALE_DIR.
if [ -z "${NPSCALE_DIR:-}" ]; then
  if [ -n "${SLURM_SUBMIT_DIR:-}" ] && [ -d "${SLURM_SUBMIT_DIR}/npscale" ]; then
    NPSCALE_DIR="$SLURM_SUBMIT_DIR"
  else
    NPSCALE_DIR="$(pwd)"
  fi
fi
cd "$NPSCALE_DIR"
mkdir -p runs/slurm
