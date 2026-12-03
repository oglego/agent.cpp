# Control Vector Example: A Verbosity Dial

This example applies a GGUF [control vector](https://github.com/ggml-org/llama.cpp/pull/5970) to a model and runs an interactive chat. A control vector steers the model's behavior by adding a learned direction to the hidden state at each layer. The base model stays unchanged in the normal GGUF file.

The prompt files shipped here build a **verbosity** vector: a positive scale makes replies longer, and a negative scale makes them shorter. Unlike a trait such as mood, length is easy to measure, so the example prints each reply's word count. Unlike a LoRA adapter, the strength can also be changed on a live model, so you can turn the dial mid-conversation with `/scale`, or compare several settings on one question with `/sweep`.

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

## Requirements

The control vector must be GGUF and must have been generated for the same model (or at least a model with the same embedding size) that you run it on. If the embedding size does not match, loading fails with an error that names both sizes. A vector with directions for more layers than the model has is applied with a warning, since it was most likely generated for a different model.

## Preparing a Control Vector

If you already have a GGUF control vector, skip to [Usage](#usage). Otherwise, generate one with llama.cpp's `llama-cvector-generator` tool, which llama.cpp builds as part of its tools. It runs the model over pairs of positive and negative prompts and extracts the direction that separates them.

This example ships prompt files for [Granite 4.0 Micro](https://huggingface.co/ibm-granite/granite-4.0-micro) in [`prompts/granite-4.0-micro/`](./prompts/granite-4.0-micro). The verbose prompts are the positive side, so a positive scale means more verbose.

### Worked Example: Granite 4.0 Micro

Run from the repository root. If you built llama.cpp in `deps/llama.cpp/build`, use:

```bash
wget https://huggingface.co/ibm-granite/granite-4.0-micro-GGUF/resolve/main/granite-4.0-micro-Q8_0.gguf

./deps/llama.cpp/build/bin/llama-cvector-generator \
  -m ./granite-4.0-micro-Q8_0.gguf \
  --positive-file examples/control-vector/prompts/granite-4.0-micro/verbose.txt \
  --negative-file examples/control-vector/prompts/granite-4.0-micro/concise.txt
```

If your llama.cpp build is elsewhere, replace the executable path with `<llama.cpp-build>/bin/llama-cvector-generator`. Add `-ngl 99` to the command to offload layers to a supported GPU. The executable is named `llama-cvector-generator`, not `cvector-generator`.

By default this writes `control_vector.gguf` to the current directory. See the [cvector-generator README](https://github.com/ggml-org/llama.cpp/tree/master/tools/cvector-generator) for more options, such as `--method mean` and `--pca-iter`.

### Prompt Files

Each line of `verbose.txt` is paired with the same line of `concise.txt`, and each line is one complete prompt in the Granite 4.0 chat template, with `\n` standing in for the newline between turns (the generator expands it):

```text
<|start_of_role|>system<|end_of_role|>Always give extremely long answers.<|end_of_text|>\n<|start_of_role|>user<|end_of_role|>Why is the sky blue?<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>
```

The two prompts of every pair are identical except for one word in the system turn: `long` in `verbose.txt` and `short` in `concise.txt`. The user question is the same, and the prompt ends where the assistant begins to reply (some lines include a shared one-word opening such as `Well,`). The generator compares the two prompts position by position, and both words are common, so the prompts should have the same length in tokens and line up exactly. That keeps the extracted direction about length, not about topic or wording. There are 16 questions, each used with 3 phrasings of the system instruction, for 48 pairs.

To steer a different trait, write your own pairs in the same shape:

- Keep the number of lines in both files equal, with no blank lines in between.
- Change as little as possible between the two prompts of a pair, and keep the user turn identical.
- Use more than a handful of pairs and vary the questions and phrasings.

> [!IMPORTANT]
> The format above is specific to Granite 4.0 models. llama.cpp's own sample `positive.txt` and `negative.txt` use **Llama 3** chat-template tokens, and other model families use other templates. For any other model, write prompt files using that model's own chat template, otherwise the vector is built from malformed prompts and the effect will be weak or random.

## Usage

```bash
./build/control-vector-example \
  -m ./granite-4.0-micro-Q8_0.gguf \
  -c ./control_vector.gguf \
  -s 0
```

| Option | Description |
|---|---|
| `-m <path>` | GGUF model file (required) |
| `-c <path>` | GGUF control vector (required) |
| `-s <scale>` | Starting strength (default `1.0`). `0` starts at the model's normal behavior. |
| `--layer-start <n>` | First layer to steer, at least `1` (default `1`) |
| `--layer-end <n>` | Last layer to steer, at least `1` (default: the last layer) |

A scale of `0` has no effect, and a negative scale pushes in the opposite direction, which here means shorter replies. Very large scales tend to make the output incoherent, so start around `0.5` to `1.0` and adjust. The llama.cpp documentation notes that control vectors often work better when applied to layers above 10, so if the effect is weak, try `--layer-start 10`.

Multiple vectors can be combined through `ModelConfig::control_vectors`; they are scaled individually and summed. This example keeps the command line focused on one vector.

## In-Chat Commands

| Command | Effect |
|---|---|
| `/scale <x>` | Apply the vector at scale `x` (this also re-enables it after `/off`) |
| `/off` | Disable the control vector |
| `/on` | Re-enable it at the last scale |
| `/sweep <question>` | Answer one question at scales `-1`, `0` and `1`, then print the word counts |
| `/reset` | Clear the conversation history |

An empty line quits.

## Turning the Dial

The quickest comparison is `/sweep`:

```text
> /sweep Why is the sky blue?
```

It answers the question on a fresh conversation at each scale, streams each reply, prints a summary of the words per reply, and then restores your previous setting. The scales are the `SWEEP_SCALES` constant at the top of `control-vector.cpp`.

You can also set the scale yourself with `/scale` and read the `[N words, scale X]` line printed after each reply. Use `/reset` between settings so earlier replies in the history do not influence the next one. The example runs with greedy decoding (`temp = 0`), so the same prompt gives the same reply for a given scale.

Word counts should generally rise as the scale goes up. The exact numbers depend on the model, the vector and the question, and a verbosity vector can also change formatting, for example by adding lists or headings. If nothing changes:

- Compare `/off` with a larger scale such as `/scale 2` or `/scale -2`. If the replies are identical, the vector is not taking effect.
- Try `--layer-start 10`.
- Check that the vector was generated from the same model you are running.
- Add more prompt pairs, or vary them more.

A few details about how the example behaves:

- The example uses the neutral instruction `You are a helpful assistant.` on purpose. An instruction about answer length would compete with the control vector instead of letting it set the length.
- Replies have no length cap. At a strongly verbose setting a reply can run until the context window (8192 tokens in this example) is full. The example then reports the error and drops the unanswered question. Lower the scale or use `/reset` and try again.
- Changing the control vector calls `Model::set_control_vectors`, which clears the model's KV cache, because cached activations were computed under the previous vector. The next reply therefore reprocesses the whole conversation, which can take a moment on long histories.
- Prompt cache files (`load_or_create_cache`) record the control vector setup in a `<cache>.cvec` sidecar file, and a cache made under a different setup is ignored and recreated. If you adapt this example to use one, keep the sidecar with its cache file.
