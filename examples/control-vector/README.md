# Control Vector Example

This example demonstrates a control vector in a three-role pipeline:
Planner → Critic → Formatter. All roles share one loaded base model, but each
has its own context and KV cache. The same vector is applied at a different
scale for each role:

- Planner uses `+scale`.
- Critic uses `-scale`, reversing the vector direction.
- Formatter uses `0`, so it runs without steering.

The role prompts define each stage's task; a control vector steers generation
but does not guarantee a particular behavior.

## Building

> [!IMPORTANT]
> Check the [llama.cpp build documentation](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md) to find
> CMake flags you might want to pass depending on your available hardware.

```bash
cd examples/control-vector

git -C ../.. submodule update --init --recursive

cmake -B build
cmake --build build -j$(nproc)
```

### Using a custom llama.cpp

If you have llama.cpp already downloaded:

```bash
cmake -B build -DLLAMA_CPP_DIR=/path/to/your/llama.cpp
cmake --build build -j$(nproc)
```

## Preparing a Control Vector

Generate one with llama.cpp's [`cvector-generator`](https://github.com/ggml-org/llama.cpp/tree/master/tools/cvector-generator), using the same base model you will run. It takes two files with one prompt per line, paired by line number. It does not apply a chat template, so include the model's template yourself.

Run from the repository root. This uses the template for `granite-4.0-micro`:

```bash
for topic in "your day" "the weather" "work" "food"; do
  for mood in happy sad; do
    printf '%s\n' "<|start_of_role|>system<|end_of_role|>You are very $mood.<|end_of_text|>\\n<|start_of_role|>user<|end_of_role|>Tell me about $topic.<|end_of_text|>\\n<|start_of_role|>assistant<|end_of_role|>" >> $mood.txt
  done
done

cmake -S deps/llama.cpp -B build-llama
cmake --build build-llama --target llama-cvector-generator -j$(nproc)

./build-llama/bin/llama-cvector-generator \
  -m ./granite-4.0-micro-Q8_0.gguf \
  --positive-file happy.txt \
  --negative-file sad.txt \
  -o happy.gguf
```

Four pairs is only enough for a smoke test. Use many more for a reliable vector.

## Usage

```bash
./examples/control-vector/build/control-vector-example \
  -m ./granite-4.0-micro-Q8_0.gguf \
  -v ./happy.gguf \
  -s 0.8
```

The positive and negative input files used to generate `happy.gguf` remain the
same; the Critic gets the reverse direction by applying a negative scale.
`-s` is the non-negative magnitude for the Planner and defaults to `1.0`.
`-s 0` is accepted but disables steering for all three roles (the example
prints a warning), which is useful as an unsteered baseline. Enter a blank
line, or one containing only whitespace, to quit. The example prints each
role's output so the steering direction and the review pipeline are visible.
Each role has a separate KV cache, while the base model weights and the parsed
control vector file are loaded only once.
