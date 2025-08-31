#!/usr/bin/env bash
# my_setup.sh — NV instance bootstrap (idempotent)

# -------------------- CONFIG --------------------
REPO_URL="https://github.com/future-agi/fi-slm.git"
REPO_DIR="$HOME/fi-slm"
BRANCH="protect-finetuning-images"

CONDA_DIR="$HOME/miniconda3"
ENV_NAME="gemma3n"
PY_VER="3.11"

AXO_CFG="$REPO_DIR/axo3/axo_configs/gemma_new_modofied.yml"

GITHUB_USERNAME="KarthikAvinashFI"
GITHUB_EMAIL="karthik.avinash@futureagi.com"

REQ_FILE="requirements_3n.txt"   #change here if requirements filename changes

# -------------------- HELPER --------------------
log(){ echo -e "\n\033[1;32m[SETUP]\033[0m $*"; }
warn(){ echo -e "\n\033[1;33m[WARN]\033[0m  $*"; }
err(){ echo -e "\n\033[1;31m[ERR]\033[0m   $*"; }

# Don’t die on already-exists; capture non-critical errors
set -o pipefail

# -------------------- APT -----------------------
log "apt-get update & install git, gh, awscli"
sudo apt-get update -y
sudo apt-get install -y git gh awscli

# -------------------- Git config ----------------
log "Configuring global git user.name/email"
git config --global user.name  "$GITHUB_USERNAME"
git config --global user.email "$GITHUB_EMAIL"

# -------------------- Miniconda -----------------
if [ -d "$CONDA_DIR" ]; then
  log "Miniconda already present at $CONDA_DIR"
else
  log "Installing Miniconda to $CONDA_DIR (non-interactive)"
  INSTALLER="/tmp/Miniconda3-latest-Linux-x86_64.sh"
  curl -fsSL -o "$INSTALLER" https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
  bash "$INSTALLER" -b -p "$CONDA_DIR"
fi

# Always source conda (non-interactive safe)
if [ -f "$CONDA_DIR/etc/profile.d/conda.sh" ]; then
  # shellcheck source=/dev/null
  source "$CONDA_DIR/etc/profile.d/conda.sh"
else
  err "Could not find $CONDA_DIR/etc/profile.d/conda.sh"
fi

# (Optional) write init to bash profile for future shells
conda init bash >/dev/null 2>&1 || true

# -------------------- Conda config --------------
log "Configuring conda solver & channels (idempotent)"
conda config --set solver libmamba || true
conda config --set channel_priority strict || true

# Add channels if missing
ensure_channel() {
  local ch="$1"
  if ! conda config --show channels | grep -q "^- $ch$"; then
    conda config --add channels "$ch"
  fi
}
ensure_channel conda-forge
ensure_channel pytorch
ensure_channel nvidia

# Accept TOS (idempotent)
log "Accepting conda TOS channels"
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main || true
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r || true

# -------------------- Env create/activate -------
if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  log "Conda env '$ENV_NAME' already exists"
else
  log "Creating env '$ENV_NAME' (python=$PY_VER)"
  conda create -n "$ENV_NAME" "python=$PY_VER" pip -y
fi

log "Activating env '$ENV_NAME'"
conda activate "$ENV_NAME"

# -------------------- Repo clone/checkout -------
if [ -d "$REPO_DIR/.git" ]; then
  log "Repo already exists at $REPO_DIR — pulling latest"
  git -C "$REPO_DIR" fetch --all --prune
  git -C "$REPO_DIR" checkout "$BRANCH" || git -C "$REPO_DIR" checkout -b "$BRANCH" origin/"$BRANCH"
  git -C "$REPO_DIR" pull --ff-only || true
else
  log "Cloning $REPO_URL -> $REPO_DIR"
  git clone "$REPO_URL" "$REPO_DIR"
  git -C "$REPO_DIR" checkout "$BRANCH" || warn "Branch $BRANCH not found; staying on default"
fi

# -------------------- Python deps ---------------
log "Installing MAIN packages (axolotl, accelerate, transformers, timm)"
pip install -U axolotl accelerate transformers timm

if [ -f "$REPO_DIR/$REQ_FILE" ]; then
  log "Installing repo $REQ_FILE"
  pip install -r "$REPO_DIR/$REQ_FILE"
else
  warn "No $REQ_FILE found at $REPO_DIR; skipping"
fi

# -------------------- Summary & Next steps ------
log "Setup complete."
echo ""
echo "Environment:"
echo "  CONDA_DIR  : $CONDA_DIR"
echo "  ENV_NAME   : $ENV_NAME"
echo "  REPO_DIR   : $REPO_DIR"
echo "  BRANCH     : $BRANCH"
echo ""
echo "Next steps (hint):"
echo "  cd \"$REPO_DIR/axo3\""
echo "  accelerate launch -m axolotl.cli.train \"$AXO_CFG\""
echo ""
