#include "agent.h"
#include "chat.h"
#include "error.h"
#include "model.h"

#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <iostream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

class RoleAgent
{
  private:
    std::unique_ptr<agent_cpp::Agent> agent_;

  public:
    RoleAgent(std::shared_ptr<agent_cpp::ModelWeights> weights,
              const std::string& vector_path,
              float scale,
              const std::string& instructions)
    {
        auto model_config = agent_cpp::ModelConfig{};
        model_config.n_ctx = 4096;
        model_config.temp = 0.0F;
        model_config.control_vectors.push_back({ vector_path, scale });

        auto model =
          agent_cpp::Model::create_with_weights(weights, model_config);
        agent_ = std::make_unique<agent_cpp::Agent>(
          std::move(model),
          std::vector<std::unique_ptr<agent_cpp::Tool>>{},
          std::vector<std::unique_ptr<agent_cpp::Callback>>{},
          instructions);
    }

    std::string run(const std::string& prompt)
    {
        std::vector<common_chat_msg> messages;
        common_chat_msg user_msg;
        user_msg.role = "user";
        user_msg.content = prompt;
        messages.push_back(user_msg);

        return agent_->run_loop(messages);
    }
};

static void
print_usage(const char* program)
{
    fprintf(stderr,
            "Usage: %s -m <model_path> -v <vector_path> [-s <scale>]\n",
            program);
    fprintf(stderr, "\nOptions:\n");
    fprintf(stderr, "  -m <path>   Path to GGUF base model (required)\n");
    fprintf(stderr, "  -v <path>   Path to GGUF control vector (required)\n");
    fprintf(stderr,
            "  -s <scale>  Non-negative magnitude: Planner uses +scale, "
            "Critic -scale, Formatter 0 (default: 1.0)\n"
            "              A scale of 0 disables steering for all three "
            "roles\n");
    fprintf(stderr, "  -h          Show this help message\n");
}

static bool
parse_scale(const char* value, float& scale)
{
    try {
        size_t parsed = 0;
        scale = std::stof(value, &parsed);
        return parsed == std::strlen(value) && std::isfinite(scale) &&
               scale >= 0.0F;
    } catch (const std::exception&) {
        return false;
    }
}

static std::string
trim(const std::string& text)
{
    const auto is_space = [](unsigned char c) { return std::isspace(c) != 0; };
    size_t first = 0;
    while (first < text.size() && is_space(text[first])) {
        first++;
    }
    size_t last = text.size();
    while (last > first && is_space(text[last - 1])) {
        last--;
    }
    return text.substr(first, last - first);
}

static void
run_chat_loop(RoleAgent& planner,
              RoleAgent& critic,
              RoleAgent& formatter,
              float scale)
{
    std::string line;
    while (true) {
        std::cout << "\n> " << std::flush;
        if (!std::getline(std::cin, line)) {
            break;
        }

        // A blank line, including one with only whitespace, ends the session
        const std::string request = trim(line);
        if (request.empty()) {
            break;
        }

        const std::string draft = planner.run(request);
        const std::string critique = critic.run(
          "User request:\n" + request + "\n\nDraft to review:\n" + draft);
        const std::string final_response =
          formatter.run("User request:\n" + request + "\n\nDraft:\n" + draft +
                        "\n\nCritique:\n" + critique);

        std::cout << "\n[Planner | scale +" << scale << "]\n"
                  << draft << "\n\n[Critic | scale -" << scale << "]\n"
                  << critique << "\n\n[Formatter | scale 0]\n"
                  << final_response << '\n';
    }
}

int
main(int argc, char** argv)
{
    std::string model_path;
    std::string vector_path;
    float scale = 1.0F;

    for (int i = 1; i < argc; i++) {
        if (std::strcmp(argv[i], "-h") == 0) {
            print_usage(argv[0]);
            return 0;
        }
        if (std::strcmp(argv[i], "-m") == 0 ||
            std::strcmp(argv[i], "-v") == 0 ||
            std::strcmp(argv[i], "-s") == 0) {
            if (i + 1 >= argc) {
                print_usage(argv[0]);
                return 1;
            }

            const char* option = argv[i];
            const char* value = argv[++i];
            if (std::strcmp(option, "-m") == 0) {
                model_path = value;
            } else if (std::strcmp(option, "-v") == 0) {
                vector_path = value;
            } else if (!parse_scale(value, scale)) {
                fprintf(stderr,
                        "error: -s must be a finite, non-negative number\n");
                return 1;
            }
        } else {
            print_usage(argv[0]);
            return 1;
        }
    }

    if (model_path.empty() || vector_path.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    try {
        fprintf(stderr,
                "Loading shared model weights from: %s\n",
                model_path.c_str());
        auto weights = agent_cpp::ModelWeights::create(model_path);

        const std::string planner_instructions =
          "You are the Planner in a three-stage assistant. Create a useful, "
          "well-organized draft that directly addresses the user's request. "
          "Do not mention the other stages."
          "Be concise, but include all relevant information. Do not make up "
          "facts or provide unsupported claims.";
        const std::string critic_instructions =
          "You are the Critic in a three-stage assistant. Review the proposed "
          "draft against the user's request. Identify concrete errors, "
          "unsupported claims, or important omissions. If it is sound, say "
          "that no material issues were found. Do not rewrite the draft."
          "Be concise, but include all relevant information. Do not make up "
          "facts or provide unsupported claims.";
        const std::string formatter_instructions =
          "You are the Formatter in a three-stage assistant. Produce a clear "
          "final response to the user's request using the draft and critique. "
          "Correct issues raised by the critique, and do not mention the "
          "internal stages or control vectors."
          "Be concise, but include all relevant information. Do not make up "
          "facts or provide unsupported claims.";

        if (scale == 0.0F) {
            fprintf(stderr,
                    "warning: -s 0 disables steering, so all three roles "
                    "run unsteered\n");
        }
        fprintf(stderr,
                "Loading control vector for Planner (+%.2f), Critic (-%.2f), "
                "and Formatter (0.00)\n",
                scale,
                scale);

        RoleAgent planner(weights, vector_path, scale, planner_instructions);
        RoleAgent critic(weights, vector_path, -scale, critic_instructions);
        RoleAgent formatter(weights, vector_path, 0.0F, formatter_instructions);

        fprintf(stderr,
                "\nControl-vector role pipeline ready. Enter a blank line "
                "to quit.\n");
        run_chat_loop(planner, critic, formatter, scale);
    } catch (const agent_cpp::Error& e) {
        fprintf(stderr, "Agent error: %s\n", e.what());
        return 1;
    } catch (const std::exception& e) {
        fprintf(stderr, "Error: %s\n", e.what());
        return 1;
    }

    return 0;
}
