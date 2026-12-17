# Control Vector Example

This example applies a GGUF control vector to a model context with the requested scale and runs an interactive chat. The base model weights are not modified.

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

`-s` is the control vector scale; it defaults to `1.0` if omitted. A negative scale steers in the opposite direction, and `0` has no effect. Multiple vectors can be combined through `ModelConfig::control_vectors`, and the layers they apply to can be limited with `control_vector_layer_start` and `control_vector_layer_end`.
