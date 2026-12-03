#include "agent.h"
#include "error.h"
#include "model.h"
#include "platform_compat.h"
#include <cstdio>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

static constexpr float DEFAULT_SCALE = 1.0F;
static constexpr int ROUNDS = 2;
// A strongly steered model can loop, so each reply is capped
static constexpr int MAX_REPLY_TOKENS = 256;

// Both debaters get the same instructions, so any difference in outlook comes
// from the control vector
static constexpr const char* DEBATER_INSTRUCTIONS =
  "You are taking part in a debate. Reply in at most four sentences.";
static constexpr const char* MODERATOR_INSTRUCTIONS =
  "You are a neutral moderator. Summarize the strongest point from each "
  "speaker, then give a balanced conclusion.";

static void
print_usage(int /*unused*/, char** argv)
{
    printf("\nexample usage:\n");
    printf("\n    %s -m model.gguf -c vector.gguf\n", argv[0]);
    printf("\n");
    printf("options:\n");
    printf("  -m <path>       Path to the GGUF model file (required)\n");
    printf("  -c <path>       Path to the GGUF control vector (required)\n");
    printf("  -s <scale>      Speaker A gets +scale, speaker B gets -scale "
           "(default: %.1f)\n",
           DEFAULT_SCALE);
    printf("\n");
}

static std::unique_ptr<agent_cpp::Agent>
make_agent(const std::shared_ptr<agent_cpp::ModelWeights>& weights,
           const std::string& instructions,
           const std::vector<agent_cpp::ControlVectorConfig>& control_vectors)
{
    auto model_config = agent_cpp::ModelConfig{};
    model_config.n_ctx = 4096;
    model_config.temp = 0.0F;
    model_config.control_vectors = control_vectors;

    return std::make_unique<agent_cpp::Agent>(
      agent_cpp::Model::create_with_weights(weights, model_config),
      std::vector<std::unique_ptr<agent_cpp::Tool>>{},
      std::vector<std::unique_ptr<agent_cpp::Callback>>{},
      instructions);
}

// Thrown from the streaming callback to stop a reply at the token cap
struct TokenCapReached
{};

// Streams one reply to stdout and returns it
static std::string
speak(agent_cpp::Agent& agent, const std::string& prompt)
{
    common_chat_msg user_msg;
    user_msg.role = "user";
    user_msg.content = prompt;
    std::vector<common_chat_msg> messages = { user_msg };

    std::string reply;
    int tokens = 0;
    try {
        agent.run_loop(messages, [&](const std::string& chunk) {
            if (++tokens > MAX_REPLY_TOKENS) {
                throw TokenCapReached{};
            }
            reply += chunk;
            printf("%s", chunk.c_str());
            fflush(stdout);
        });
    } catch (const TokenCapReached&) {
        printf(" [cut off]");
    }
    printf("\n");
    return reply;
}

static void
run_debate(const std::string& topic,
           agent_cpp::Agent& speaker_a,
           agent_cpp::Agent& speaker_b,
           agent_cpp::Agent& moderator)
{
    std::string transcript;

    for (int round = 1; round <= ROUNDS; round++) {
        for (const char label : { 'A', 'B' }) {
            std::string prompt = "Topic: " + topic + "\n\n";
            // Opening statements are independent and use identical prompts
            if (round == 1) {
                prompt += "Give your opening view.";
            } else {
                prompt += "Debate so far:\n" + transcript +
                          "\nYou are Speaker " + label +
                          ". Respond to the other speaker.";
            }

            printf("\n--- Round %d, Speaker %c ---\n", round, label);
            const std::string reply =
              speak(label == 'A' ? speaker_a : speaker_b, prompt);
            transcript += std::string("Speaker ") + label + ": " + reply + "\n";
        }
    }

    printf("\n--- Moderator ---\n");
    speak(moderator, "Topic: " + topic + "\n\nTranscript:\n" + transcript);
    printf("\n");
}

int
main(int argc, char** argv)
{
    std::string model_path;
    std::string vector_path;
    float scale = DEFAULT_SCALE;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-m") == 0 || strcmp(argv[i], "-c") == 0 ||
            strcmp(argv[i], "-s") == 0) {
            if (i + 1 >= argc) {
                print_usage(argc, argv);
                return 1;
            }
            const char* value = argv[++i];
            if (strcmp(argv[i - 1], "-m") == 0) {
                model_path = value;
            } else if (strcmp(argv[i - 1], "-c") == 0) {
                vector_path = value;
            } else {
                try {
                    size_t parsed = 0;
                    scale = std::stof(value, &parsed);
                    if (parsed != strlen(value)) {
                        throw std::invalid_argument("trailing characters");
                    }
                } catch (const std::exception&) {
                    fprintf(stderr, "error: -s must be a number\n");
                    return 1;
                }
            }
        } else {
            print_usage(argc, argv);
            return 1;
        }
    }

    if (model_path.empty() || vector_path.empty()) {
        print_usage(argc, argv);
        return 1;
    }

    try {
        printf("Loading model...\n");
        auto weights = agent_cpp::ModelWeights::create(model_path);

        // One set of weights, one vector file, opposite signs
        auto speaker_a =
          make_agent(weights, DEBATER_INSTRUCTIONS, { { vector_path, scale } });
        auto speaker_b = make_agent(
          weights, DEBATER_INSTRUCTIONS, { { vector_path, -scale } });
        auto moderator = make_agent(weights, MODERATOR_INSTRUCTIONS, {});

        printf("\nDebate Demo ready!\n");
        printf("   Enter a topic to debate. Type an empty line to quit.\n\n");

        while (true) {
            if (isatty(fileno(stdout))) {
                printf("\033[32m> \033[0m");
            } else {
                printf("> ");
            }
            std::string topic;
            if (!std::getline(std::cin, topic) || topic.empty()) {
                break;
            }
            run_debate(topic, *speaker_a, *speaker_b, *moderator);
        }
        printf("\n👋 Goodbye!\n");
    } catch (const agent_cpp::Error& e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
