# Control Vector Example

Two agents share one set of model weights and debate a topic. They get identical instructions and differ only in the sign of a [control vector](https://github.com/ggml-org/llama.cpp/pull/5970): Speaker A runs at `+s` (happier) and Speaker B at `-s` (sadder). A third agent, without a vector, moderates.

## Building

> [!IMPORTANT]
> Check the [llama.cpp build documentation](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md) to find
> CMake flags you might want to pass depending on your available hardware.

```bash
cd examples/cvector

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

## Preparing the Control Vector

This example uses the happy/sad prompt pairs that ship with llama.cpp's [`cvector-generator`](https://github.com/ggml-org/llama.cpp/tree/master/tools/cvector-generator). They are written in the Llama 3 chat template, so use a Llama 3 Instruct GGUF model.

From the repository root:

```bash
cmake -S deps/llama.cpp -B deps/llama.cpp/build
cmake --build deps/llama.cpp/build --target llama-cvector-generator -j$(nproc)

./deps/llama.cpp/build/bin/llama-cvector-generator \
  -m ./llama-3.2-3b-instruct-q8_0.gguf \
  --positive-file deps/llama.cpp/tools/cvector-generator/positive.txt \
  --negative-file deps/llama.cpp/tools/cvector-generator/negative.txt \
  -o happiness.gguf
```

## Usage

```bash
./examples/cvector/build/cvector-example \
  -m ./llama-3.2-3b-instruct-q8_0.gguf \
  -c ./happiness.gguf \
  -s 1.0
```

Enter a topic such as `Should our town build protected bike lanes?`.

`-s` is the vector strength; it defaults to `1.0`. Use `-s 0` as a control run: both opening statements should then match. If the speakers sound alike, raise the scale; if the text becomes repetitive or incoherent, lower it. How far they diverge depends on the model and the vector.
