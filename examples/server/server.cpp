#include "agent.h"
#include "calculator_tool.h"
#include "error.h"
#include "error_recovery_callback.h"
#include "http_guard.h"
#include "model.h"
#include "openai_compat.h"
#include "slot_pool.h"

#ifdef AGENT_SERVER_WITH_MCP
#include "mcp/mcp_client.h"
// Keep httplib's configuration consistent with mcp_client.cpp.
#define CPPHTTPLIB_OPENSSL_SUPPORT
#endif
#include "httplib.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <memory>

using namespace agent_cpp;
using openai::json;

struct Options
{
    std::string model, name;
    std::string host = "127.0.0.1", api_key, mcp_url;
    std::string system = "You are a helpful assistant with access to tools. "
                         "Use them when they help answer the question.";
    int port = 8080, parallel = 1, n_ctx = 10240, max_iterations = 8;
    int max_queue = 16, queue_timeout_s = 60, max_tool_output = 8192;
    bool calculator = true, stream_all = false;
};

struct ClientGone : std::runtime_error
{
    ClientGone()
      : std::runtime_error("client disconnected")
    {
    }
};

struct IterationLimit : Error
{
    using Error::Error;
};

class RequestHooks : public Callback
{
  public:
    using Writer = std::function<bool(const std::string&)>; // false = gone

    void begin(Writer write, bool stream_all, int max_iterations)
    {
        write_ = std::move(write);
        all_ = stream_all;
        max_ = max_iterations;
        iterations_ = tokens_ = 0;
    }

    void on_token(const std::string& piece)
    {
        if (all_) {
            emit(piece);
        } else if (++tokens_ % 16 == 0 && !write_("")) {
            throw ClientGone(); // an empty write probes the connection
        }
    }

    void before_llm_call(
      [[maybe_unused]] std::vector<common_chat_msg>& messages) override
    {
        if (++iterations_ > max_) {
            throw IterationLimit("agent exceeded " + std::to_string(max_) +
                                 " iterations");
        }
    }

    void after_llm_call(common_chat_msg& msg) override
    {
        if (!all_ && msg.tool_calls.empty()) {
            emit(msg.content);
        }
    }

    void after_tool_execution(std::string& name, ToolResult& result) override
    {
        if (all_) {
            const std::string& text =
              result.has_error() ? result.error().message : result.output();
            std::string marker;
            marker.reserve(name.size() + std::min<size_t>(text.size(), 500) +
                           13);
            marker.append("\n[tool ");
            marker.append(name);
            marker.append(" -> ");
            marker.append(text, 0, 500);
            marker.append("]\n");
            emit(marker);
        }
    }

  private:
    void emit(const std::string& text)
    {
        if (!text.empty() && !write_(text)) {
            throw ClientGone();
        }
    }

    Writer write_;
    bool all_ = false;
    int max_ = 0, iterations_ = 0, tokens_ = 0;
};

// Keeps one huge tool result from blowing the context window.
class TruncateToolOutput : public Callback
{
  public:
    explicit TruncateToolOutput(size_t limit)
      : limit_(limit)
    {
    }

    void after_tool_execution([[maybe_unused]] std::string& name,
                              ToolResult& result) override
    {
        if (result.has_error() || result.output().size() <= limit_) {
            return;
        }
        std::string& out = result.output();
        size_t cut = limit_;
        // do not split a UTF-8 sequence
        while (cut > 0 &&
               (static_cast<unsigned char>(out[cut]) & 0xC0) == 0x80) {
            cut--;
        }
        out.resize(cut);
        out.append("\n[output truncated]");
    }

  private:
    size_t limit_;
};

struct Slot
{
    int id = 0;
    std::unique_ptr<Agent> agent;
    RequestHooks* hooks = nullptr;
    std::vector<common_chat_msg> history;
};

using Pool = SlotPool<Slot>;
using Lease = PoolLease<Slot>;

static std::unique_ptr<Slot>
make_slot(const std::shared_ptr<ModelWeights>& weights,
          const Options& o,
          int id)
{
    ModelConfig config;
    config.n_ctx = o.n_ctx;
    auto model = Model::create_with_weights(weights, config);

    std::vector<std::unique_ptr<Tool>> tools;
    if (o.calculator) {
        tools.push_back(std::make_unique<CalculatorTool>());
    }
    if (!o.mcp_url.empty()) {
#ifdef AGENT_SERVER_WITH_MCP
        auto client = MCPClient::create(o.mcp_url);
        if (!client->initialize("agent.cpp-server", "0.1.0")) {
            throw MCPError("failed to initialize session with " + o.mcp_url);
        }
        for (auto& tool : client->get_tools()) {
            tools.push_back(std::move(tool));
        }
#else
        throw std::runtime_error(
          "built without MCP; reconfigure with -DAGENT_CPP_BUILD_MCP=ON");
#endif
    }

    auto slot = std::make_unique<Slot>();
    auto hooks = std::make_unique<RequestHooks>();
    slot->id = id;
    slot->hooks = hooks.get();
    std::vector<std::unique_ptr<Callback>> callbacks;
    callbacks.push_back(std::make_unique<ErrorRecoveryCallback>());
    if (o.max_tool_output > 0) {
        callbacks.push_back(
          std::make_unique<TruncateToolOutput>(o.max_tool_output));
    }
    callbacks.push_back(std::move(hooks));
    slot->agent = std::make_unique<Agent>(
      std::move(model), std::move(tools), std::move(callbacks));
    return slot;
}

static void
run_agent(Slot& slot,
          std::vector<common_chat_msg> messages,
          const Options& o,
          bool stream_all,
          RequestHooks::Writer write)
{
    slot.hooks->begin(std::move(write), stream_all, o.max_iterations);
    const size_t request_size = messages.size();
    slot.history.clear();
    slot.agent->run_loop(
      messages, [&](const std::string& piece) { slot.hooks->on_token(piece); });
    common_chat_msg answer = std::move(messages.back());
    messages.resize(request_size);
    messages.push_back(std::move(answer));
    slot.history = std::move(messages);
}

static std::pair<int, std::string>
classify(const std::exception& e)
{
    if (dynamic_cast<const openai::RequestError*>(&e)) {
        return { 400, "invalid_request_error" };
    }
    if (dynamic_cast<const ContextOverflowError*>(&e)) {
        return { 400, "context_length_exceeded" };
    }
    if (dynamic_cast<const PoolBusy*>(&e)) {
        return { 503, "server_busy" };
    }
    if (dynamic_cast<const IterationLimit*>(&e)) {
        return { 500, "iteration_limit_exceeded" };
    }
    return { 500, "server_error" };
}

static void
fail(httplib::Response& res,
     int status,
     const std::string& code,
     const std::string& message)
{
    res.status = status;
    if (status == 503) {
        res.set_header("Retry-After", "5");
    }
    res.set_content(openai::error(message, code).dump(), "application/json");
}

static const char* USAGE = R"(
usage: agent-server -m model.gguf [options]

  -m <path>             GGUF model file (required)
  --host <addr>         bind address (default 127.0.0.1)
  --port <n>            port (default 8080)
  --parallel <n>        concurrent slots, each with its own KV cache
  --ctx <n>             context size per slot (default 10240)
  --api-key <key>       require 'Authorization: Bearer <key>'
                        (or set AGENT_SERVER_API_KEY)
  --system <text>       system prompt
  --mcp-url <url>       add the tools of an MCP server
  --no-calculator       disable the demo calculator tool
  --max-iterations <n>  model calls per request (default 8)
  --max-queue <n>       requests allowed to wait for a slot (default 16);
                        more get HTTP 503
  --queue-timeout <s>   seconds a request waits for a slot (default 60)
  --max-tool-output <n> truncate tool results to n bytes (default 8192,
                        0 = unlimited)
  --stream-all          stream every turn and tool result, not just the
                        final answer
)";

static int
to_int(const std::string& flag, const std::string& v, int lo, int hi)
{
    size_t used = 0;
    int n = 0;
    try {
        n = std::stoi(v, &used);
    } catch (const std::exception&) {
        used = 0;
    }
    if (used != v.size() || n < lo || n > hi) {
        throw std::invalid_argument(flag + " expects an integer in [" +
                                    std::to_string(lo) + ", " +
                                    std::to_string(hi) + "], got '" + v + "'");
    }
    return n;
}

// @return false if usage should be printed; throws std::invalid_argument for a
// bad value
static bool
parse_args(int argc, char** argv, Options& o)
{
    constexpr int kMax = 1 << 30;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "--stream-all") {
            o.stream_all = true;
            continue;
        }
        if (a == "--no-calculator") {
            o.calculator = false;
            continue;
        }
        if (i + 1 >= argc) {
            return false;
        }
        const std::string v = argv[++i];
        if (a == "-m") {
            o.model = v;
        } else if (a == "--host") {
            o.host = v;
        } else if (a == "--port") {
            o.port = to_int(a, v, 1, 65535);
        } else if (a == "--parallel") {
            o.parallel = to_int(a, v, 1, 256);
        } else if (a == "--ctx") {
            o.n_ctx = to_int(a, v, 1, kMax);
        } else if (a == "--api-key") {
            o.api_key = v;
        } else if (a == "--system") {
            o.system = v;
        } else if (a == "--mcp-url") {
            o.mcp_url = v;
        } else if (a == "--max-iterations") {
            o.max_iterations = to_int(a, v, 1, kMax);
        } else if (a == "--max-queue") {
            o.max_queue = to_int(a, v, 0, kMax);
        } else if (a == "--queue-timeout") {
            o.queue_timeout_s = to_int(a, v, 1, kMax);
        } else if (a == "--max-tool-output") {
            o.max_tool_output = to_int(a, v, 0, kMax);
        } else {
            return false;
        }
    }
    if (o.api_key.empty()) {
        if (const char* env = std::getenv("AGENT_SERVER_API_KEY")) {
            o.api_key = env;
        }
    }
    o.name = std::filesystem::path(o.model).stem().string();
    return !o.model.empty();
}

// Upper bound for a request body; a full context of text is well below this.
static constexpr size_t kMaxBodyBytes = 4u << 20;

int
main(int argc, char** argv)
{
    Options opts;
    std::unique_ptr<Pool> pool_owner;
    try {
        if (!parse_args(argc, argv, opts)) {
            fputs(USAGE, stderr);
            return 1;
        }
        pool_owner =
          std::make_unique<Pool>(static_cast<size_t>(opts.max_queue),
                                 std::chrono::seconds(opts.queue_timeout_s));
        auto weights = ModelWeights::create(opts.model);
        for (int i = 0; i < opts.parallel; i++) {
            pool_owner->add(make_slot(weights, opts, i));
        }
    } catch (const std::exception& e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    Pool& pool = *pool_owner;

    if (opts.api_key.empty() && !http_guard::is_loopback_name(opts.host)) {
        fprintf(stderr,
                "warning: listening on %s without --api-key; anyone who can "
                "reach this port can run the agent's tools\n",
                opts.host.c_str());
    }

    httplib::Server svr;
    // Workers that wait for a slot must not starve /health and /v1/models:
    // reserve a few extra threads beyond the busy + queued requests.
    const size_t workers = static_cast<size_t>(opts.parallel) +
                           static_cast<size_t>(opts.max_queue) + 4;
    svr.new_task_queue = [workers] { return new httplib::ThreadPool(workers); };
    svr.set_payload_max_length(kMaxBodyBytes);

    // DNS-rebinding guard for every endpoint (no-op unless bound to loopback).
    svr.set_pre_routing_handler([&](const httplib::Request& req,
                                    httplib::Response& res) {
        if (http_guard::host_allowed(req.get_header_value("Host"), opts.host)) {
            return httplib::Server::HandlerResponse::Unhandled;
        }
        fail(res, 403, "forbidden_host", "unexpected Host header");
        return httplib::Server::HandlerResponse::Handled;
    });

    auto authorized = [&](const httplib::Request& req) {
        return opts.api_key.empty() || http_guard::constant_time_equals(
                                         req.get_header_value("Authorization"),
                                         "Bearer " + opts.api_key);
    };

    svr.Get("/health", [](const httplib::Request&, httplib::Response& res) {
        res.set_content("{\"status\":\"ok\"}", "application/json");
    });

    svr.Get("/v1/models",
            [&](const httplib::Request& req, httplib::Response& res) {
                if (!authorized(req)) {
                    return fail(res, 401, "invalid_api_key", "invalid API key");
                }
                json model = { { "id", opts.name },
                               { "object", "model" },
                               { "created", 0 },
                               { "owned_by", "agent.cpp" } };
                json list = { { "object", "list" }, { "data", { model } } };
                res.set_content(list.dump(), "application/json");
            });

    svr.Post(
      "/v1/chat/completions",
      [&](const httplib::Request& req, httplib::Response& res) {
          if (!authorized(req)) {
              return fail(res, 401, "invalid_api_key", "invalid API key");
          }
          if (!http_guard::is_json_content_type(
                req.get_header_value("Content-Type"))) {
              return fail(res,
                          415,
                          "unsupported_media_type",
                          "Content-Type must be application/json");
          }
          const std::time_t created = std::time(nullptr);
          const std::string id = openai::make_id(created);
          const std::string name = opts.name;
          try {
              json body = json::parse(req.body, nullptr, false);
              if (body.is_discarded()) {
                  throw openai::RequestError("request body is not valid JSON");
              }
              const bool stream = openai::stream_requested(body);
              // Raw tool-call text and tool markers only make sense in a
              // stream; a plain response must contain just the answer.
              const bool stream_all = stream && opts.stream_all;
              auto messages = openai::parse_messages(body, opts.system);
              auto lease = std::make_shared<Lease>(pool, messages);
              fprintf(stderr,
                      "[%s] slot %d, %zu messages\n",
                      id.c_str(),
                      lease->slot->id,
                      messages.size());

              if (!stream) {
                  std::string content;
                  // The writer is also called periodically while generating,
                  // so a closed connection aborts the run and frees the slot.
                  run_agent(*lease->slot,
                            std::move(messages),
                            opts,
                            stream_all,
                            [&](const std::string& d) {
                                content += d;
                                return !req.is_connection_closed();
                            });
                  res.set_content(
                    openai::response(id, name, content, false, "stop", created)
                      .dump(),
                    "application/json");
                  return;
              }

              res.set_header("Cache-Control", "no-cache");
              res.set_chunked_content_provider(
                "text/event-stream",
                [id,
                 name,
                 created,
                 stream_all,
                 messages = std::move(messages),
                 lease,
                 &opts](size_t, httplib::DataSink& sink) {
                    auto send = [&](const std::string& s) {
                        return sink.write(s.data(), s.size());
                    };
                    auto delta = [&](const json& d,
                                     const json& finish = nullptr) {
                        return send(openai::sse(openai::response(
                          id, name, d, true, finish, created)));
                    };
                    delta({ { "role", "assistant" }, { "content", "" } });
                    try {
                        run_agent(*lease->slot,
                                  messages,
                                  opts,
                                  stream_all,
                                  [&](const std::string& d) {
                                      if (d.empty()) {
                                          return send(": keep-alive\n\n");
                                      }
                                      return delta({ { "content", d } });
                                  });
                        delta(json::object(), "stop");
                    } catch (const ClientGone&) {
                        fprintf(
                          stderr, "[%s] client disconnected\n", id.c_str());
                    } catch (const std::exception& e) {
                        send(openai::sse(
                          openai::error(e.what(), classify(e).second)));
                    }
                    send("data: [DONE]\n\n");
                    sink.done();
                    return true;
                });
          } catch (const ClientGone&) {
              fprintf(stderr, "[%s] client disconnected\n", id.c_str());
              res.status = 499; // nobody is listening; just record it
          } catch (const std::exception& e) {
              auto [status, code] = classify(e);
              fprintf(stderr, "[%s] error: %s\n", id.c_str(), e.what());
              fail(res, status, code, e.what());
          }
      });

    printf("agent-server listening on http://%s:%d/v1 (%d slot(s), '%s')\n",
           opts.host.c_str(),
           opts.port,
           opts.parallel,
           opts.name.c_str());
    if (!svr.listen(opts.host, opts.port)) {
        fprintf(stderr,
                "error: cannot listen on %s:%d\n",
                opts.host.c_str(),
                opts.port);
        return 1;
    }
    return 0;
}
