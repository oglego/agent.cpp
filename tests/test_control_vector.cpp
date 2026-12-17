#include "error.h"
#include "model.h"
#include "test_utils.h"

#include <optional>
#include <string>
#include <vector>

namespace {

// Returns the ModelError message thrown by resolve_control_vector_layer_range,
// or an empty string if nothing was thrown
std::string
resolve_error(std::optional<int> start, std::optional<int> end, int n_layer)
{
    try {
        agent_cpp::resolve_control_vector_layer_range(start, end, n_layer);
    } catch (const agent_cpp::ModelError& e) {
        return e.what();
    }
    return "";
}

bool
contains(const std::string& text, const std::string& needle)
{
    return text.find(needle) != std::string::npos;
}

} // namespace

TEST(test_model_config_control_vectors_defaults)
{
    agent_cpp::ModelConfig config;

    ASSERT_TRUE(config.control_vectors.empty());
    ASSERT_FALSE(config.control_vector_layer_start.has_value());
    ASSERT_FALSE(config.control_vector_layer_end.has_value());
}

TEST(test_control_vector_config_default_scale)
{
    agent_cpp::ControlVectorConfig vector_config;
    vector_config.path = "vector.gguf";

    ASSERT_EQ(vector_config.scale, 1.0F);
}

TEST(test_model_config_control_vectors_accepts_multiple_vectors)
{
    agent_cpp::ModelConfig config;
    config.control_vectors.push_back({ "happy.gguf", 1.0F });
    config.control_vectors.push_back({ "formal.gguf", -0.5F });

    ASSERT_EQ(config.control_vectors.size(), (size_t)2);
    ASSERT_EQ(config.control_vectors[0].path, "happy.gguf");
    ASSERT_EQ(config.control_vectors[1].scale, -0.5F);
}

TEST(test_layer_range_unset_covers_all_layers)
{
    const auto range = agent_cpp::resolve_control_vector_layer_range(
      std::nullopt, std::nullopt, 32);

    ASSERT_EQ(range.start, 1);
    ASSERT_EQ(range.end, 32);
}

TEST(test_layer_range_explicit_values_are_used)
{
    const auto range =
      agent_cpp::resolve_control_vector_layer_range(10, 20, 32);

    ASSERT_EQ(range.start, 10);
    ASSERT_EQ(range.end, 20);
}

TEST(test_layer_range_only_start_set)
{
    const auto range =
      agent_cpp::resolve_control_vector_layer_range(10, std::nullopt, 32);

    ASSERT_EQ(range.start, 10);
    ASSERT_EQ(range.end, 32);
}

TEST(test_layer_range_only_end_set)
{
    const auto range =
      agent_cpp::resolve_control_vector_layer_range(std::nullopt, 20, 32);

    ASSERT_EQ(range.start, 1);
    ASSERT_EQ(range.end, 20);
}

TEST(test_layer_range_boundaries_are_inclusive)
{
    const auto full = agent_cpp::resolve_control_vector_layer_range(1, 32, 32);
    ASSERT_EQ(full.start, 1);
    ASSERT_EQ(full.end, 32);

    const auto single_first =
      agent_cpp::resolve_control_vector_layer_range(1, 1, 32);
    ASSERT_EQ(single_first.start, 1);
    ASSERT_EQ(single_first.end, 1);

    const auto single_last =
      agent_cpp::resolve_control_vector_layer_range(32, 32, 32);
    ASSERT_EQ(single_last.start, 32);
    ASSERT_EQ(single_last.end, 32);
}

TEST(test_layer_range_zero_start_throws)
{
    const std::string error = resolve_error(0, std::nullopt, 32);

    ASSERT_TRUE(contains(error, "layer start 0"));
    ASSERT_TRUE(contains(error, "[1, 32]"));
}

TEST(test_layer_range_negative_start_throws)
{
    ASSERT_TRUE(
      contains(resolve_error(-1, std::nullopt, 32), "layer start -1"));
}

TEST(test_layer_range_zero_end_throws)
{
    // Previously 0 silently meant "last layer"
    const std::string error = resolve_error(std::nullopt, 0, 32);

    ASSERT_TRUE(contains(error, "layer end 0"));
    ASSERT_TRUE(contains(error, "[1, 32]"));
}

TEST(test_layer_range_negative_end_throws)
{
    ASSERT_TRUE(contains(resolve_error(std::nullopt, -1, 32), "layer end -1"));
}

TEST(test_layer_range_start_beyond_n_layer_throws)
{
    // The default end (32) is valid, so the error must blame the start
    const std::string error = resolve_error(33, std::nullopt, 32);

    ASSERT_TRUE(contains(error, "layer start 33"));
    ASSERT_TRUE(contains(error, "[1, 32]"));
}

TEST(test_layer_range_end_beyond_n_layer_throws)
{
    const std::string error = resolve_error(std::nullopt, 33, 32);

    ASSERT_TRUE(contains(error, "layer end 33"));
    ASSERT_TRUE(contains(error, "[1, 32]"));
}

TEST(test_layer_range_start_after_end_throws)
{
    const std::string error = resolve_error(20, 10, 32);

    ASSERT_TRUE(contains(error, "layer start 20"));
    ASSERT_TRUE(contains(error, "greater than layer end 10"));
}

TEST(test_combine_empty_input_returns_empty)
{
    ASSERT_TRUE(agent_cpp::combine_control_vector_data({}).empty());
}

TEST(test_combine_single_vector_is_scaled)
{
    const std::vector<float> a = { 1.0F, 2.0F, 3.0F };
    const auto combined =
      agent_cpp::combine_control_vector_data({ { &a, 2.0F } });

    ASSERT_EQ(combined.size(), (size_t)3);
    ASSERT_EQ(combined[0], 2.0F);
    ASSERT_EQ(combined[1], 4.0F);
    ASSERT_EQ(combined[2], 6.0F);
}

TEST(test_combine_sums_vectors_with_independent_scales)
{
    const std::vector<float> a = { 1.0F, 1.0F };
    const std::vector<float> b = { 4.0F, 8.0F };
    const auto combined =
      agent_cpp::combine_control_vector_data({ { &a, 1.0F }, { &b, -0.5F } });

    ASSERT_EQ(combined.size(), (size_t)2);
    ASSERT_EQ(combined[0], -1.0F);
    ASSERT_EQ(combined[1], -3.0F);
}

TEST(test_combine_negative_scale_reverses_direction)
{
    const std::vector<float> a = { 1.0F, -2.0F };
    const auto combined =
      agent_cpp::combine_control_vector_data({ { &a, -1.0F } });

    ASSERT_EQ(combined[0], -1.0F);
    ASSERT_EQ(combined[1], 2.0F);
}

TEST(test_combine_shorter_vector_leaves_later_layers_untouched)
{
    const std::vector<float> longer = { 1.0F, 1.0F, 1.0F, 1.0F };
    const std::vector<float> shorter = { 10.0F, 10.0F };

    // Order must not matter: the result is sized to the longest vector
    const auto first = agent_cpp::combine_control_vector_data(
      { { &longer, 1.0F }, { &shorter, 1.0F } });
    const auto second = agent_cpp::combine_control_vector_data(
      { { &shorter, 1.0F }, { &longer, 1.0F } });

    ASSERT_EQ(first.size(), (size_t)4);
    ASSERT_EQ(second.size(), (size_t)4);
    for (size_t i = 0; i < 4; i++) {
        ASSERT_EQ(first[i], second[i]);
    }
    ASSERT_EQ(first[0], 11.0F);
    ASSERT_EQ(first[1], 11.0F);
    ASSERT_EQ(first[2], 1.0F);
    ASSERT_EQ(first[3], 1.0F);
}

TEST(test_combine_zero_scale_is_skipped)
{
    const std::vector<float> a = { 1.0F, 1.0F };
    const std::vector<float> b = { 5.0F, 5.0F, 5.0F, 5.0F };

    // A zero-scale entry must not even grow the result
    const auto combined =
      agent_cpp::combine_control_vector_data({ { &a, 1.0F }, { &b, 0.0F } });

    ASSERT_EQ(combined.size(), (size_t)2);
    ASSERT_EQ(combined[0], 1.0F);
}

TEST(test_combine_all_zero_scales_returns_empty)
{
    const std::vector<float> a = { 1.0F, 2.0F };

    ASSERT_TRUE(
      agent_cpp::combine_control_vector_data({ { &a, 0.0F }, { &a, 0.0F } })
        .empty());
}

// Loading and applying vectors requires a loaded GGUF model and context.
// Verify manually in examples/control-vector, including the missing-file,
// wrong-model, path-aliasing (./v.gguf vs v.gguf) and layer-range-without-
// vectors error paths.

int
main()
{
    std::cout << "\n=== Running Control Vector Unit Tests ===\n" << std::endl;

    try {
        RUN_TEST(test_model_config_control_vectors_defaults);
        RUN_TEST(test_control_vector_config_default_scale);
        RUN_TEST(test_model_config_control_vectors_accepts_multiple_vectors);
        RUN_TEST(test_layer_range_unset_covers_all_layers);
        RUN_TEST(test_layer_range_explicit_values_are_used);
        RUN_TEST(test_layer_range_only_start_set);
        RUN_TEST(test_layer_range_only_end_set);
        RUN_TEST(test_layer_range_boundaries_are_inclusive);
        RUN_TEST(test_layer_range_zero_start_throws);
        RUN_TEST(test_layer_range_negative_start_throws);
        RUN_TEST(test_layer_range_zero_end_throws);
        RUN_TEST(test_layer_range_negative_end_throws);
        RUN_TEST(test_layer_range_start_beyond_n_layer_throws);
        RUN_TEST(test_layer_range_end_beyond_n_layer_throws);
        RUN_TEST(test_layer_range_start_after_end_throws);
        RUN_TEST(test_combine_empty_input_returns_empty);
        RUN_TEST(test_combine_single_vector_is_scaled);
        RUN_TEST(test_combine_sums_vectors_with_independent_scales);
        RUN_TEST(test_combine_negative_scale_reverses_direction);
        RUN_TEST(test_combine_shorter_vector_leaves_later_layers_untouched);
        RUN_TEST(test_combine_zero_scale_is_skipped);
        RUN_TEST(test_combine_all_zero_scales_returns_empty);

        std::cout << "\n=== All tests passed! ✓ ===\n" << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "\n✗ TEST FAILED: " << e.what() << std::endl;
        return 1;
    }
}
