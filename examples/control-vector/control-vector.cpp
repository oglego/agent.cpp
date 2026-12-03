#include "agent.h"
#include "error.h"
#include "model.h"
#include "platform_compat.h"
#include <cstdio>
#include <cstring>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

static constexpr float DEFAULT_SCALE = 1.0F;

// Scales tried by the /sweep command. This assumes the vector's positive
// direction means "more verbose" (as with the prompts shipped in prompts/), so
// the sweep runs from most concise to most verbose. For a vector trained the
// other way round the order simply reverses.
static const std::vector<float> SWEEP_SCALES = { -1.0F, 0.0F, 1.0F };

static void
print_usage(int /*unused*/, char** argv)
{
    printf("\nexample usage:\n");
    printf("\n    %s -m model.gguf -c control_vector.gguf\n", argv[0]);
    printf("\n");
    printf("options:\n");
    printf("  -m <path>          Path to the GGUF model file (required)\n");
    printf("  -c <path>          Path to the GGUF control vector (required)\n");
    printf("  -s <scale>         Control vector scale (default: %.1f)\n",
           DEFAULT_SCALE);
    printf("  --layer-start <n>  First layer to steer, >= 1 (default: 1)\n");
    printf(
      "  --layer-end <n>    Last layer to steer, >= 1 (default: last layer)\n");
    printf("\n");
}

static void
print_commands()
{
    printf("   Commands:\n");
    printf("     /scale <x>         Change the control vector scale\n");
    printf("     /off               Disable the control vector\n");
    printf("     /on                Re-enable the control vector\n");
    printf("     /sweep <question>  Answer one question at several scales\n");
    printf("     /reset             Clear the conversation history\n");
    printf("   Type an empty line to quit.\n\n");
}

static bool
parse_float(const char* text, float& out)
{
    try {
        size_t parsed = 0;
        out = std::stof(text, &parsed);
        return parsed == strlen(text);
    } catch (const std::exception&) {
        return false;
    }
}

static bool
parse_int(const char* text, int& out)
{
    try {
        size_t parsed = 0;
        out = std::stoi(text, &parsed);
        return parsed == strlen(text);
    } catch (const std::exception&) {
        return false;
    }
}

static int
count_words(const std::string& text)
{
    std::istringstream words(text);
    std::string word;
    int count = 0;
    while (words >> word) {
        count++;
    }
    return count;
}

// The control vector currently applied to the live model
struct Dial
{
    agent_cpp::Agent& agent;
    std::string vector_path;
    int layer_start;
    int layer_end;
    float scale;
    bool enabled = true;

    // Applies the vector at new_scale (or removes it). This clears the KV
    // cache, so the next reply reprocesses the whole conversation. On failure
    // the previous setting stays in effect.
    bool set(bool enable, float new_scale)
    {
        std::vector<agent_cpp::ControlVectorConfig> vectors;
        if (enable) {
            vectors.push_back({ vector_path, new_scale });
        }
        try {
            agent.get_model()->set_control_vectors(
              vectors, layer_start, layer_end);
        } catch (const agent_cpp::ModelError& e) {
            fprintf(
              stderr, "error: %s (keeping the previous setting)\n", e.what());
            return false;
        }
        enabled = enable;
        scale = new_scale;
        return true;
    }
};

// Generates one reply, streaming it to stdout. Returns its length in words, or
// -1 if generation failed. There is no cap on reply length, so a strongly
// verbose setting can fill the context window; that is reported as an error.
static int
ask(agent_cpp::Agent& agent, std::vector<common_chat_msg>& messages)
{
    const bool color = isatty(fileno(stdout)) != 0;
    try {
        const std::string reply =
          agent.run_loop(messages, [color](const std::string& chunk) {
              if (color) {
                  printf("\033[33m%s\033[0m", chunk.c_str());
              } else {
                  printf("%s", chunk.c_str());
              }
              fflush(stdout);
          });
        return count_words(reply);
    } catch (const agent_cpp::ModelError& e) {
        fprintf(stderr, "\nerror: %s\n", e.what());
        return -1;
    }
}

// Answers the question once per sweep scale, each time on a fresh
// conversation, then restores the previous setting.
static void
sweep(Dial& dial, const std::string& question)
{
    const bool previous_enabled = dial.enabled;
    const float previous_scale = dial.scale;
    std::vector<std::pair<float, int>> results;

    for (const float scale : SWEEP_SCALES) {
        if (!dial.set(true, scale)) {
            break;
        }
        printf("\n--- scale %.1f ---\n", scale);

        common_chat_msg user_msg;
        user_msg.role = "user";
        user_msg.content = question;
        std::vector<common_chat_msg> messages = { user_msg };

        results.emplace_back(scale, ask(dial.agent, messages));
        printf("\n");
    }

    printf("\nWords per reply:\n");
    for (const auto& [scale, words] : results) {
        if (words < 0) {
            printf("  scale %5.1f: failed\n", scale);
        } else {
            printf("  scale %5.1f: %d\n", scale, words);
        }
    }
    printf("\n");

    if (!dial.set(previous_enabled, previous_scale)) {
        fprintf(stderr,
                "warning: could not restore the previous setting; the control "
                "vector is at scale %.3f (%s)\n",
                dial.scale,
                dial.enabled ? "enabled" : "disabled");
    }
}

int
main(int argc, char** argv)
{
    std::string model_path;
    std::string vector_path;
    float scale = DEFAULT_SCALE;
    int layer_start = -1;
    int layer_end = -1;

    for (int i = 1; i < argc; i++) {
        const std::string flag = argv[i];
        const bool takes_value = flag == "-m" || flag == "-c" || flag == "-s" ||
                                 flag == "--layer-start" ||
                                 flag == "--layer-end";
        if (!takes_value || i + 1 >= argc) {
            print_usage(argc, argv);
            return 1;
        }
        const char* value = argv[++i];

        if (flag == "-m") {
            model_path = value;
        } else if (flag == "-c") {
            vector_path = value;
        } else if (flag == "-s") {
            if (!parse_float(value, scale)) {
                fprintf(stderr, "error: -s must be a number\n");
                return 1;
            }
        } else if (flag == "--layer-start") {
            if (!parse_int(value, layer_start)) {
                fprintf(stderr, "error: --layer-start must be an integer\n");
                return 1;
            }
        } else if (!parse_int(value, layer_end)) {
            fprintf(stderr, "error: --layer-end must be an integer\n");
            return 1;
        }
    }

    if (model_path.empty() || vector_path.empty()) {
        print_usage(argc, argv);
        return 1;
    }

    auto model_config = agent_cpp::ModelConfig{};
    model_config.n_ctx = 8192;
    // Greedy decoding makes the effect of the scale easy to compare: the same
    // prompt always produces the same text for a given scale.
    model_config.temp = 0.0F;
    model_config.control_vectors.push_back({ vector_path, scale });
    model_config.control_vector_layer_start = layer_start;
    model_config.control_vector_layer_end = layer_end;

    printf("Loading model '%s'...\n", model_path.c_str());
    printf("Loading control vector '%s' at scale %.3f...\n",
           vector_path.c_str(),
           scale);

    std::shared_ptr<agent_cpp::Model> model;
    try {
        model = agent_cpp::Model::create(model_path, model_config);
    } catch (const agent_cpp::ModelError& e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    printf("Model and control vector loaded successfully\n");

    std::vector<std::unique_ptr<agent_cpp::Tool>> tools;
    // Deliberately neutral: an instruction about answer length would compete
    // with the control vector instead of letting it set the length.
    const std::string instructions = "You are a helpful assistant.";

    agent_cpp::Agent agent(
      std::move(model), std::move(tools), {}, instructions);

    Dial dial{ agent, vector_path, layer_start, layer_end, scale };

    printf("\nControl Vector Demo ready!\n");
    printf("   The control vector is applied at scale %.3f.\n", scale);
    printf("   Each reply shows its length in words.\n");
    print_commands();

    std::vector<common_chat_msg> messages;

    while (true) {
        if (isatty(fileno(stdout))) {
            printf("\033[32m> \033[0m");
        } else {
            printf("> ");
        }
        std::string user_input;
        std::getline(std::cin, user_input);

        if (user_input.empty()) {
            break;
        }

        if (user_input[0] == '/') {
            if (user_input == "/off") {
                if (dial.set(false, dial.scale)) {
                    printf("Control vector disabled\n");
                }
            } else if (user_input == "/on") {
                if (dial.set(true, dial.scale)) {
                    printf("Control vector enabled at scale %.3f\n",
                           dial.scale);
                }
            } else if (user_input == "/reset") {
                messages.clear();
                printf("Conversation cleared\n");
            } else if (user_input == "/scale" ||
                       user_input.rfind("/scale ", 0) == 0) {
                float new_scale = 0.0F;
                if (user_input.size() <= strlen("/scale ") ||
                    !parse_float(user_input.c_str() + strlen("/scale "),
                                 new_scale)) {
                    printf("usage: /scale <number>\n");
                } else if (dial.set(true, new_scale)) {
                    printf("Control vector enabled at scale %.3f\n",
                           dial.scale);
                }
            } else if (user_input == "/sweep" ||
                       user_input.rfind("/sweep ", 0) == 0) {
                std::string question = user_input.size() > strlen("/sweep ")
                                         ? user_input.substr(strlen("/sweep "))
                                         : "";
                const size_t first = question.find_first_not_of(" \t");
                if (first == std::string::npos) {
                    printf("usage: /sweep <question>\n");
                } else {
                    sweep(dial, question.substr(first));
                }
            } else {
                printf("unknown command: %s\n", user_input.c_str());
                print_commands();
            }
            continue;
        }

        common_chat_msg user_msg;
        user_msg.role = "user";
        user_msg.content = user_input;
        messages.push_back(user_msg);

        const int words = ask(agent, messages);
        if (words < 0) {
            // Drop the unanswered message so the conversation stays valid
            messages.pop_back();
            continue;
        }

        if (dial.enabled) {
            printf("\n[%d words, scale %.3f]\n", words, dial.scale);
        } else {
            printf("\n[%d words, control vector off]\n", words);
        }
    }

    printf("\n👋 Goodbye!\n");
    return 0;
}
