#include "http_guard.h"
#include "openai_compat.h"
#include "slot_pool.h"
#include "test_utils.h"
#include <atomic>
#include <thread>

using openai::json;

static json
body(const std::string& text)
{
    return json::parse(text);
}

TEST(test_parse_messages_basic)
{
    auto msgs = openai::parse_messages(
      body(R"({"messages":[{"role":"user","content":"hi"}]})"), "");
    ASSERT_EQ(msgs.size(), 1);
    ASSERT_STREQ(msgs[0].role, "user");
    ASSERT_STREQ(msgs[0].content, "hi");
}

TEST(test_parse_messages_merges_system_prompts)
{
    auto msgs = openai::parse_messages(body(R"({"messages":[
          {"role":"user","content":"hi"},
          {"role":"system","content":"client"},
          {"role":"developer","content":"dev"}]})"),
                                       "server");
    ASSERT_EQ(msgs.size(), 2);
    ASSERT_STREQ(msgs[0].role, "system");
    ASSERT_STREQ(msgs[0].content, "server\n\nclient\n\ndev");
    ASSERT_STREQ(msgs[1].role, "user");
}

TEST(test_parse_messages_text_parts)
{
    auto msgs =
      openai::parse_messages(body(R"({"messages":[{"role":"user","content":
          [{"type":"text","text":"a"},{"type":"text","text":"b"}]}]})"),
                             "");
    ASSERT_STREQ(msgs[0].content, "ab");

    auto empty = openai::parse_messages(
      body(R"({"messages":[{"role":"user","content":null}]})"), "");
    ASSERT_STREQ(empty[0].content, "");
}

TEST(test_parse_messages_rejects_bad_input)
{
    const char* bad[] = {
        R"({})",
        R"({"messages":[]})",
        R"({"messages":[{"role":"wizard","content":"x"}]})",
        R"({"messages":[{"role":"tool","content":"x"}]})",
        R"({"messages":[{"role":"system","content":"only system"}]})",
        R"({"messages":[{"role":"user","content":[{"type":"image_url"}]}]})",
        R"({"messages":["not an object"]})",
        R"({"messages":[{"role":1,"content":"x"}]})",
        R"({"messages":[{"role":"user","content":123}]})",
        R"({"messages":[{"role":"user","content":{}}]})",
        R"({"messages":[{"role":"user","content":[1]}]})",
        R"({"messages":[{"role":"user","content":[{"type":"text","text":1}]}]})",
        R"({"messages":[{"role":"user","content":"q"},
                        {"role":"assistant","content":"prefill"}]})",
    };
    for (const char* b : bad) {
        bool threw = false;
        try {
            openai::parse_messages(body(b), "");
        } catch (const openai::RequestError&) {
            threw = true;
        }
        ASSERT_TRUE(threw);
    }
}

TEST(test_stream_requested_rejects_non_boolean)
{
    ASSERT_TRUE(!openai::stream_requested(body(R"({})")));
    ASSERT_TRUE(openai::stream_requested(body(R"({"stream":true})")));
    bool threw = false;
    try {
        openai::stream_requested(body(R"({"stream":"true"})"));
    } catch (const openai::RequestError&) {
        threw = true;
    }
    ASSERT_TRUE(threw);
}

TEST(test_shared_prefix_scores_conversations)
{
    auto conv = [](const char* json_text, const char* sys) {
        return openai::parse_messages(body(json_text), sys);
    };
    auto a1 = conv(R"({"messages":[{"role":"user","content":"q1"}]})", "sys");
    auto a2 = conv(R"({"messages":[{"role":"user","content":"q1"},
                                   {"role":"assistant","content":"r"},
                                   {"role":"user","content":"q2"}]})",
                   "sys");
    auto b = conv(R"({"messages":[{"role":"user","content":"other"}]})", "sys");
    ASSERT_EQ(openai::shared_prefix(a1, a2), 1); // system does not count
    ASSERT_EQ(openai::shared_prefix(a2, a1), 1);
    ASSERT_EQ(openai::shared_prefix(a1, b), 0);  // same system, new topic
    ASSERT_EQ(openai::shared_prefix({}, a1), 0); // empty slot
    ASSERT_EQ(
      openai::shared_prefix(
        a1, conv(R"({"messages":[{"role":"user","content":"q1"}]})", "other")),
      0);
}

TEST(test_response_shapes)
{
    json c = openai::response("id1", "m", "hello", false, "stop");
    ASSERT_STREQ(c["object"].get<std::string>(), "chat.completion");
    ASSERT_STREQ(c["choices"][0]["message"]["content"].get<std::string>(),
                 "hello");
    ASSERT_STREQ(c["choices"][0]["finish_reason"].get<std::string>(), "stop");
    json timed = openai::response("id1", "m", "hello", false, "stop", 123);
    ASSERT_EQ(timed["created"].get<int>(), 123);

    json d =
      openai::response("id1", "m", { { "content", "x" } }, true, nullptr);
    ASSERT_STREQ(d["object"].get<std::string>(), "chat.completion.chunk");
    ASSERT_STREQ(d["choices"][0]["delta"]["content"].get<std::string>(), "x");
    ASSERT_TRUE(d["choices"][0]["finish_reason"].is_null());

    ASSERT_STREQ(openai::sse(json{ { "a", 1 } }), "data: {\"a\":1}\n\n");
    ASSERT_TRUE(openai::make_id().rfind("chatcmpl-", 0) == 0);
    ASSERT_TRUE(openai::make_id() != openai::make_id());
}

TEST(test_json_content_type)
{
    ASSERT_TRUE(http_guard::is_json_content_type("application/json"));
    ASSERT_TRUE(http_guard::is_json_content_type("Application/JSON"));
    ASSERT_TRUE(
      http_guard::is_json_content_type("application/json; charset=utf-8"));
    ASSERT_FALSE(http_guard::is_json_content_type(""));
    ASSERT_FALSE(http_guard::is_json_content_type("text/plain"));
    ASSERT_FALSE(http_guard::is_json_content_type("application/jsonp"));
}

TEST(test_host_allowed)
{
    using http_guard::host_allowed;
    ASSERT_TRUE(host_allowed("127.0.0.1:8080", "127.0.0.1"));
    ASSERT_TRUE(host_allowed("localhost:8080", "127.0.0.1"));
    ASSERT_TRUE(host_allowed("LOCALHOST", "localhost"));
    ASSERT_TRUE(host_allowed("[::1]:8080", "::1"));
    ASSERT_TRUE(host_allowed("", "127.0.0.1")); // HTTP/1.0 client
    // DNS rebinding: attacker hostname resolving to 127.0.0.1
    ASSERT_FALSE(host_allowed("evil.example.com:8080", "127.0.0.1"));
    ASSERT_FALSE(host_allowed("127.0.0.1.evil.com", "127.0.0.1"));
    // bound to a public address: any Host passes, --api-key protects
    ASSERT_TRUE(host_allowed("my-box.lan:8080", "0.0.0.0"));
}

TEST(test_constant_time_equals)
{
    ASSERT_TRUE(http_guard::constant_time_equals("Bearer k", "Bearer k"));
    ASSERT_FALSE(http_guard::constant_time_equals("Bearer k", "Bearer x"));
    ASSERT_FALSE(http_guard::constant_time_equals("Bearer k", "Bearer kk"));
    ASSERT_TRUE(http_guard::constant_time_equals("", ""));
}

struct TestSlot
{
    int id = 0;
    std::vector<common_chat_msg> history;
};

static std::vector<common_chat_msg>
user_conv(const std::vector<std::string>& turns)
{
    std::vector<common_chat_msg> out;
    for (size_t i = 0; i < turns.size(); i++) {
        common_chat_msg m;
        m.role = i % 2 == 0 ? "user" : "assistant";
        m.content = turns[i];
        out.push_back(m);
    }
    return out;
}

static std::unique_ptr<TestSlot>
make_test_slot(int id, std::vector<common_chat_msg> history = {})
{
    auto s = std::make_unique<TestSlot>();
    s->id = id;
    s->history = std::move(history);
    return s;
}

TEST(test_pool_prefers_warm_slot_then_longest_idle)
{
    SlotPool<TestSlot> pool;
    pool.add(make_test_slot(0, user_conv({ "a", "b" })));
    pool.add(make_test_slot(1, user_conv({ "x", "y" })));

    // follow-up of conversation x goes to slot 1 even though 0 is idle longer
    TestSlot* warm = pool.acquire(user_conv({ "x", "y", "z" }));
    ASSERT_EQ(warm->id, 1);
    pool.release(warm);

    // unrelated conversation: longest idle (slot 0) is taken, slot 1 stays warm
    TestSlot* cold = pool.acquire(user_conv({ "new" }));
    ASSERT_EQ(cold->id, 0);
    pool.release(cold);
}

TEST(test_pool_blocks_until_release)
{
    SlotPool<TestSlot> pool(4, std::chrono::seconds(5));
    pool.add(make_test_slot(0));
    TestSlot* held = pool.acquire(user_conv({ "q" }));

    std::atomic<bool> got{ false };
    std::thread waiter([&] {
        TestSlot* s = pool.acquire(user_conv({ "q2" }));
        got = true;
        pool.release(s);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    ASSERT_FALSE(got.load());
    pool.release(held);
    waiter.join();
    ASSERT_TRUE(got.load());
}

TEST(test_pool_times_out_and_bounds_queue)
{
    SlotPool<TestSlot> pool(1, std::chrono::milliseconds(200));
    pool.add(make_test_slot(0));
    TestSlot* held = pool.acquire(user_conv({ "q" }));

    // first waiter occupies the single queue place and times out
    std::atomic<bool> timed_out{ false };
    std::thread waiter([&] {
        try {
            pool.acquire(user_conv({ "w" }));
        } catch (const PoolBusy&) {
            timed_out = true;
        }
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(50));

    // second waiter finds the queue full and is rejected immediately
    bool rejected = false;
    try {
        pool.acquire(user_conv({ "w2" }));
    } catch (const PoolBusy&) {
        rejected = true;
    }
    ASSERT_TRUE(rejected);
    waiter.join();
    ASSERT_TRUE(timed_out.load());
    pool.release(held);

    // the pool is healthy again
    TestSlot* s = pool.acquire(user_conv({ "ok" }));
    ASSERT_EQ(s->id, 0);
    pool.release(s);
}

TEST(test_lease_releases_on_scope_exit)
{
    SlotPool<TestSlot> pool(0, std::chrono::milliseconds(50));
    pool.add(make_test_slot(0));
    {
        PoolLease<TestSlot> lease(pool, user_conv({ "q" }));
        ASSERT_EQ(lease.slot->id, 0);
    }
    PoolLease<TestSlot> again(pool,
                              user_conv({ "q" })); // would throw if leaked
    ASSERT_EQ(again.slot->id, 0);
}

int
main()
{
    std::cout << "\n=== Running Server Helper Tests ===\n" << std::endl;
    try {
        RUN_TEST(test_parse_messages_basic);
        RUN_TEST(test_parse_messages_merges_system_prompts);
        RUN_TEST(test_parse_messages_text_parts);
        RUN_TEST(test_parse_messages_rejects_bad_input);
        RUN_TEST(test_stream_requested_rejects_non_boolean);
        RUN_TEST(test_shared_prefix_scores_conversations);
        RUN_TEST(test_response_shapes);
        RUN_TEST(test_json_content_type);
        RUN_TEST(test_host_allowed);
        RUN_TEST(test_constant_time_equals);
        RUN_TEST(test_pool_prefers_warm_slot_then_longest_idle);
        RUN_TEST(test_pool_blocks_until_release);
        RUN_TEST(test_pool_times_out_and_bounds_queue);
        RUN_TEST(test_lease_releases_on_scope_exit);
        std::cout << "\n=== All tests passed! ✓ ===\n" << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "\n✗ TEST FAILED: " << e.what() << std::endl;
        return 1;
    }
}
