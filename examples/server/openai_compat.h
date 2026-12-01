#pragma once

// OpenAI chat-completions request and response helpers.

#include "chat.h"
#include <atomic>
#include <ctime>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

namespace openai {

using json = nlohmann::json;

struct RequestError : std::runtime_error
{
    using std::runtime_error::runtime_error;
};

// Accepts "content": "text" or [{"type": "text", "text": "..."}, ...] or null.
inline std::string
text_of(const json& content)
{
    if (content.is_string()) {
        return content.get<std::string>();
    }
    if (content.is_null()) {
        return "";
    }
    if (!content.is_array()) {
        throw RequestError("message content must be text, text parts, or null");
    }

    std::string out;
    for (const auto& part : content) {
        if (!part.is_object() || !part.contains("type") ||
            !part["type"].is_string() || part["type"] != "text") {
            throw RequestError("only text content parts are supported");
        }
        if (!part.contains("text") || !part["text"].is_string()) {
            throw RequestError("text content parts must contain string text");
        }
        out.append(part["text"].get_ref<const std::string&>());
    }
    return out;
}

inline std::vector<common_chat_msg>
parse_messages(const json& body, const std::string& instructions)
{
    if (!body.is_object() || !body.contains("messages") ||
        !body["messages"].is_array() || body["messages"].empty()) {
        throw RequestError("'messages' must be a non-empty array");
    }

    std::string system = instructions;
    std::vector<common_chat_msg> messages;
    messages.reserve(body["messages"].size() + 1);
    for (const auto& m : body["messages"]) {
        if (!m.is_object() || !m.contains("role") || !m["role"].is_string()) {
            throw RequestError("each message must have a string role");
        }
        const auto& role = m["role"].get_ref<const std::string&>();
        std::string text =
          m.contains("content") ? text_of(m["content"]) : std::string();
        if (role == "system" || role == "developer") {
            if (!system.empty()) {
                system.append("\n\n");
            }
            system.append(text);
        } else if (role == "user" || role == "assistant") {
            common_chat_msg msg;
            msg.role = role;
            msg.content = text;
            messages.push_back(std::move(msg));
        } else {
            throw RequestError("unsupported message role: '" + role + "'");
        }
    }

    if (messages.empty()) {
        throw RequestError("at least one user or assistant message is needed");
    }
    // Agent::run_loop answers the latest user message; an assistant-prefill
    // request would produce an odd continuation, so refuse it.
    if (messages.back().role != "user") {
        throw RequestError("the last message must have role 'user'");
    }
    if (!system.empty()) {
        common_chat_msg sys;
        sys.role = "system";
        sys.content = system;
        messages.insert(messages.begin(), std::move(sys));
    }
    return messages;
}

inline bool
stream_requested(const json& body)
{
    if (!body.contains("stream")) {
        return false;
    }
    if (!body["stream"].is_boolean()) {
        throw RequestError("'stream' must be a boolean");
    }
    return body["stream"].get<bool>();
}

inline size_t
shared_prefix(const std::vector<common_chat_msg>& a,
              const std::vector<common_chat_msg>& b)
{
    size_t n = 0, shared = 0;
    while (n < a.size() && n < b.size() && a[n].role == b[n].role &&
           a[n].content == b[n].content) {
        shared += a[n].role != "system";
        n++;
    }
    return shared;
}

inline std::string
make_id(std::time_t created = std::time(nullptr))
{
    static std::atomic<uint64_t> counter{ 0 };
    return "chatcmpl-" + std::to_string(created) + "-" +
           std::to_string(++counter);
}

inline json
response(const std::string& id,
         const std::string& model,
         const json& content_or_delta,
         bool streaming,
         const json& finish_reason,
         std::time_t created = std::time(nullptr))
{
    json choice = { { "index", 0 }, { "finish_reason", finish_reason } };
    if (streaming) {
        choice["delta"] = content_or_delta;
    } else {
        choice["message"] = { { "role", "assistant" },
                              { "content", content_or_delta } };
    }
    return { { "id", id },
             { "object",
               streaming ? "chat.completion.chunk" : "chat.completion" },
             { "created", created },
             { "model", model },
             { "choices", { choice } } };
}

inline json
error(const std::string& message, const std::string& code)
{
    return {
        { "error",
          { { "message", message }, { "type", code }, { "code", code } } }
    };
}

// Server-sent-events framing: one "data:" line per event.
inline std::string
sse(const json& j)
{
    return "data: " + j.dump() + "\n\n";
}

} // namespace openai
