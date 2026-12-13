#!/usr/bin/env bash
# build_gguf.sh — after training+merge finish: convert the merged FP16 model to
# GGUF and quantize it, so a Mac only downloads ~5 GB instead of 15.79 GiB.
#
# Splits the result into <2 GB parts because GitHub Release assets cap at 2 GiB.
set -Eeuo pipefail

W=/home/riftuser/lfm25-v100-qlora
MERGED=$W/out/lfm25-merged
OUT=$W/out/gguf
LOG=$W/logs/gguf.log

mkdir -p "$OUT"
exec > >(tee -a "$LOG") 2>&1

echo "== waiting for merge to finish =="
for i in $(seq 1 240); do
  grep -q MERGE_EXIT "$W/logs/merge_run.log" 2>/dev/null && break
  sleep 30
done
grep -hE "MERGE_EXIT" "$W/logs/merge_run.log" || { echo "merge never finished"; exit 1; }

echo "== merged model =="
du -sh "$MERGED"
ls "$MERGED"/*.safetensors | head -6

echo "== toolchain =="
command -v cmake >/dev/null || sudo apt-get install -y -qq cmake
cmake --version | head -1

echo "== clone llama.cpp =="
cd /home/riftuser
[ -d llama.cpp ] || git clone --depth 1 https://github.com/ggml-org/llama.cpp
cd llama.cpp
git log --oneline -1

echo "== build llama-quantize (this is the only binary we need) =="
cmake -B build -DGGML_NATIVE=OFF -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build build --target llama-quantize -j"$(nproc)"

echo "== converter deps =="
# NOTE: do NOT `pip install -r llama.cpp/requirements.txt` here — it pins
# transformers<5 and pulls torch CPU wheels, which breaks the training venv
# (LFM2.5 needs transformers>=5 for model_type=lfm2_moe). Only gguf/numpy are
# actually needed by convert_hf_to_gguf.py, and the venv already has them.
"$W/.venv/bin/python" -c "import gguf, numpy, sentencepiece" 2>/dev/null || \
  "$W/.venv/bin/python" -m pip install -q gguf numpy sentencepiece protobuf

echo "== convert merged FP16 -> GGUF F16 =="
"$W/.venv/bin/python" convert_hf_to_gguf.py "$MERGED" \
  --outfile "$OUT/lfm25-ft-f16.gguf" --outtype f16

echo "== quantize Q4_K_M =="
./build/bin/llama-quantize "$OUT/lfm25-ft-f16.gguf" "$OUT/lfm25-ft-Q4_K_M.gguf" Q4_K_M

echo "== sizes =="
ls -lh "$OUT"

echo "== split Q4_K_M into <2GB parts for GitHub Release =="
cd "$OUT"
rm -f lfm25-ft-Q4_K_M.gguf.part-* 2>/dev/null || true
split -b 1900M -d -a 2 lfm25-ft-Q4_K_M.gguf lfm25-ft-Q4_K_M.gguf.part-
ls -lh lfm25-ft-Q4_K_M.gguf.part-*
sha256sum lfm25-ft-Q4_K_M.gguf > lfm25-ft-Q4_K_M.gguf.sha256
cat lfm25-ft-Q4_K_M.gguf.sha256
echo "== GGUF_DONE =="
