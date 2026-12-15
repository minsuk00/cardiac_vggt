# Source this to get CINEMA_PY: the disposable CineMA env (docs/147 §7) on node-local /tmp, built on
# first use from the pinned freeze, plus HF_HOME. Verifies the acdc_sax_0 weights against the
# persisted copy, so a changed upstream checkpoint fails loudly instead of shifting every EF.
# Needs a GPU node (the import check asserts CUDA). Pins: CineMA c10daa1, freeze + weights in
# scratch/eval/_segmenter_audit/cinema_env/ (GPFS; not regenerable from git — keep).
_VGGT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
_PIN=$_VGGT/scratch/eval/_segmenter_audit/cinema_env
_T=/tmp/$USER
export HF_HOME=$_T/hf
export CINEMA_PY=$_T/envs/cinema/bin/python
if [ ! -f "$_T/envs/cinema/.ok_v2" ]; then
  mkdir -p "$_T/src"
  [ -d "$_T/src/CineMA" ] || git clone -q https://github.com/mathpluscode/CineMA "$_T/src/CineMA"
  git -C "$_T/src/CineMA" checkout -q c10daa1
  rm -rf "$_T/envs/cinema"
  micromamba create -y -q -p "$_T/envs/cinema" python=3.11 pip -c conda-forge
  grep -v -e '^-e ' -e ' @ file://' -e '-cu12==' "$_PIN/pip_freeze.txt" > "$_T/cinema_freeze.txt"
  "$_T/envs/cinema/bin/pip" install -q -r "$_T/cinema_freeze.txt"
  (cd "$_T/src/CineMA" && "$_T/envs/cinema/bin/pip" install -q --no-deps -e .)
  "$CINEMA_PY" -c "import torch, cinema; assert torch.cuda.is_available()" || return 1
  touch "$_T/envs/cinema/.ok_v2"
fi
"$CINEMA_PY" - "$_PIN/weights/acdc_sax/acdc_sax_0.safetensors" <<'EOF' || return 1
import hashlib, sys
from huggingface_hub import hf_hub_download
p = hf_hub_download("mathpluscode/CineMA", "finetuned/segmentation/acdc_sax/acdc_sax_0.safetensors")
hf_hub_download("mathpluscode/CineMA", "finetuned/segmentation/acdc_sax/config.yaml")
h = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()
assert h(p) == h(sys.argv[1]), "acdc_sax_0 weights differ from the persisted copy"
EOF
