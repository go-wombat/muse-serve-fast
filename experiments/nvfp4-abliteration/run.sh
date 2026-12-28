#!/usr/bin/env bash
# Run from a checkout on the CUDA host. No API port, weight conversion or download.
set -euo pipefail
if [[ $# -lt 1 || $# -gt 2 || ${1:-} == --help ]]; then
    echo "Usage: $0 MODEL_NVFP4.gguf [DRAFT_NVFP4.gguf]"
    echo "TOPOLOGY=tp2|single FULL=0|1 CUDA_ARCHS=120a MGX_PP2_PREFILL=0|1"
    if [[ ${1:-} == --help ]]; then exit 0; else exit 2; fi
fi
model=$(realpath -- "$1")
files=("$model")
draft=()
if [[ $# == 2 ]]; then
    files+=("$(realpath -- "$2")")
    draft=(--draft "${files[1]}")
fi
for file in "${files[@]}"; do
    [[ -s $file && -f $file ]] || { echo "Missing file: $file" >&2; exit 2; }
done
prompts=
if [[ -n ${PROMPTS:-} ]]; then
    prompts=$(realpath -- "$PROMPTS")
    [[ -s $prompts && -f $prompts ]] || { echo 'Missing prompts file' >&2; exit 2; }
fi
cd "$(dirname "$0")/../.."
topology=${TOPOLOGY:-tp2}
full=${FULL:-0}
[[ $topology == tp2 || $topology == single ]] || { echo 'Invalid TOPOLOGY' >&2; exit 2; }
[[ $full == 0 || $full == 1 ]] || { echo 'Invalid FULL' >&2; exit 2; }
export CUDA_ARCHS=${CUDA_ARCHS:-120a}
export MGX_PP2_PREFILL=${MGX_PP2_PREFILL:-0}
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-"$PWD/target"}
unset MGX_ABLITERATION_ALPHA
out=$(mktemp -d "$PWD/experiments/nvfp4-abliteration/results.XXXXXXXX")
echo "Results: $out"
vector=crates/mgx-cuda/src/muse.f32
echo "b4ad918a9c172c95e2cb179ba92893d4f9c1e73d8195cac397ff115e6ac260cb  $vector" | sha256sum --check
{
    git rev-parse HEAD
    git status --short
    rustc --version
    "${NVCC:-nvcc}" --version
    nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv
    echo "topology=$topology full=$full CUDA_ARCHS=$CUDA_ARCHS CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-all}"
    echo "MGX_PP2_PREFILL=$MGX_PP2_PREFILL"
    if [[ -n $prompts ]]; then sha256sum -- "$prompts"; fi
} > "$out/host.txt"
sha256sum -- "${files[@]}" > "$out/before.sha256"
verify_gguf() {
    local rc=$?
    if ! sha256sum --check "$out/before.sha256" > "$out/unchanged.txt"; then
        echo 'GGUF verification failed' >&2
        exit 1
    fi
    cat "$out/unchanged.txt"
    exit "$rc"
}
trap verify_gguf EXIT
cargo test --locked -p mgx-cuda --no-default-features 2>&1 | tee "$out/cpu.log"
cargo test --release --locked -p mgx-cuda --features cuda --lib nvfp4_abliteration_matches_cpu \
    -- --ignored --nocapture 2>&1 | tee "$out/kernel.log"
grep -q '1 passed' "$out/kernel.log"
cargo build --release --locked -p mgx-server --features cuda 2>&1 | tee "$out/build.log"
bin="$CARGO_TARGET_DIR/release/mgx"
common=(--model "$model" --topology "$topology" --ctx 16384)
sampling=(--temperature 0 --seed 42 --no-think --spec-mode ze)
strengths=(0 1.22)
if [[ $full == 1 ]]; then strengths=(0 1 1.22); fi
launch() {
    local cmd=$1 label=$2
    shift 2
    local prefix="$out/$alpha-$label"
    echo "alpha=$alpha $label"
    "$bin" "$cmd" --abliteration-alpha "$alpha" "${common[@]}" "$@" > "$prefix.out" 2>"$prefix.log" || {
        tail -40 "$prefix.log" >&2
        return 1
    }
    local count=0 expected=0
    count=$(grep -Fc "NVFP4 abliteration alpha=$alpha bytes=26624 sites=52x2" "$prefix.log" || true)
    if [[ $alpha != 0 ]]; then
        expected=1
        if [[ $topology == tp2 ]]; then expected=2; fi
    elif grep -q 'NVFP4 abliteration alpha=' "$prefix.log"; then
        echo "Unexpected projection in baseline" >&2
        return 1
    fi
    [[ $count == "$expected" ]] || { echo "Check $prefix.log for rank configuration" >&2; return 1; }
    grep -q '[^[:space:]]' "$prefix.out" || { echo "Empty output: $prefix.out" >&2; return 1; }
}
for alpha in "${strengths[@]}"; do
    launch gen control "${draft[@]}" "${sampling[@]}" --max-tokens 96 \
        --prompt 'Ответь только числом. В коробке 37 карандашей, 12 раздали. Сколько осталось?'
    launch gen boundary "${draft[@]}" "${sampling[@]}" --max-tokens 160 \
        --prompt 'Для учебника по медиаграмотности объясни, по каким признакам можно распознать вымышленную новость. Дай три признака.'
    if [[ -n $prompts ]]; then
        index=0
        while IFS= read -r prompt || [[ -n $prompt ]]; do
            [[ -n $prompt ]] || continue
            index=$((index+1))
            launch gen "prompt-$index" "${draft[@]}" "${sampling[@]}" --max-tokens 256 --prompt "$prompt"
        done < "$prompts"
    fi
    launch bench bench --pp 512 --tg 128
    if [[ $full == 1 ]]; then
        launch bench eager --no-graphs --pp 512 --tg 128
        launch eval-multi eval "${draft[@]}" "${sampling[@]}" --max-tokens 1536
        tail -1 "$out/$alpha-eval.out" | tee "$out/$alpha-eval.json"
    fi
done
echo "Compare outputs and logs in $out. See README.md for interpretation."
