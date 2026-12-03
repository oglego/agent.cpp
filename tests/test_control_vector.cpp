#include "control_vector.h"
#include "error.h"
#include "model.h"
#include "test_utils.h"
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>

// Passes if expr throws agent_cpp::ModelError, fails if it throws nothing
#define ASSERT_MODEL_ERROR(expr)                                               \
    do {                                                                       \
        bool threw = false;                                                    \
        try {                                                                  \
            (void)(expr);                                                      \
        } catch (const agent_cpp::ModelError&) {                               \
            threw = true;                                                      \
        }                                                                      \
        if (!threw) {                                                          \
            ASSERT_FAIL("expected ModelError from " #expr);                    \
        }                                                                      \
    } while (0)

namespace {

using agent_cpp::ControlVectorConfig;
using agent_cpp::validate_control_vector_config;
using Vectors = std::vector<ControlVectorConfig>;

constexpr int32_t N_LAYER = 32;

} // namespace

TEST(test_model_config_control_vectors_defaults)
{
    agent_cpp::ModelConfig config;

    ASSERT_TRUE(config.control_vectors.empty());
    ASSERT_EQ(config.control_vector_layer_start,
              agent_cpp::CONTROL_VECTOR_DEFAULT_LAYER);
    ASSERT_EQ(config.control_vector_layer_end,
              agent_cpp::CONTROL_VECTOR_DEFAULT_LAYER);
}

TEST(test_control_vector_config_default_scale)
{
    agent_cpp::ControlVectorConfig cv_config;
    cv_config.path = "vector.gguf";

    ASSERT_EQ(cv_config.scale, 1.0F);
}

TEST(test_model_config_control_vectors_accepts_multiple_vectors)
{
    agent_cpp::ModelConfig config;
    config.control_vectors.push_back({ "happy.gguf", 0.8F });
    config.control_vectors.push_back({ "formal.gguf", -0.4F });
    config.control_vector_layer_start = 10;
    config.control_vector_layer_end = 20;

    ASSERT_EQ(config.control_vectors.size(), (size_t)2);
    ASSERT_EQ(config.control_vectors[0].path, "happy.gguf");
    ASSERT_EQ(config.control_vectors[1].scale, -0.4F);
    ASSERT_EQ(config.control_vector_layer_start, 10);
    ASSERT_EQ(config.control_vector_layer_end, 20);
}

TEST(test_validate_resolves_default_layer_range)
{
    const Vectors vectors = { { "a.gguf", 1.0F } };
    const auto range = validate_control_vector_config(vectors, -1, -1, N_LAYER);

    ASSERT_EQ(range.start, 1);
    ASSERT_EQ(range.end, N_LAYER);
}

TEST(test_validate_keeps_explicit_layer_range)
{
    const Vectors vectors = { { "a.gguf", 1.0F } };

    auto range = validate_control_vector_config(vectors, 10, 20, N_LAYER);
    ASSERT_EQ(range.start, 10);
    ASSERT_EQ(range.end, 20);

    // Mixed explicit and default
    range = validate_control_vector_config(vectors, 10, -1, N_LAYER);
    ASSERT_EQ(range.start, 10);
    ASSERT_EQ(range.end, N_LAYER);
}

TEST(test_validate_accepts_boundary_layer_ranges)
{
    const Vectors vectors = { { "a.gguf", 1.0F } };

    // A single layer, and the full span, are both valid
    auto range = validate_control_vector_config(vectors, 5, 5, N_LAYER);
    ASSERT_EQ(range.start, 5);
    ASSERT_EQ(range.end, 5);

    range = validate_control_vector_config(vectors, 1, N_LAYER, N_LAYER);
    ASSERT_EQ(range.start, 1);
    ASSERT_EQ(range.end, N_LAYER);
}

TEST(test_validate_accepts_negative_and_zero_scale)
{
    const Vectors vectors = { { "a.gguf", -0.5F }, { "b.gguf", 0.0F } };
    validate_control_vector_config(vectors, -1, -1, N_LAYER);
}

TEST(test_validate_rejects_empty_path)
{
    const Vectors vectors = { { "a.gguf", 1.0F }, { "", 1.0F } };
    ASSERT_MODEL_ERROR(
      validate_control_vector_config(vectors, -1, -1, N_LAYER));
}

TEST(test_validate_rejects_non_finite_scale)
{
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();

    ASSERT_MODEL_ERROR(validate_control_vector_config(
      Vectors{ { "a.gguf", nan } }, -1, -1, N_LAYER));
    ASSERT_MODEL_ERROR(validate_control_vector_config(
      Vectors{ { "a.gguf", inf } }, -1, -1, N_LAYER));
    ASSERT_MODEL_ERROR(validate_control_vector_config(
      Vectors{ { "a.gguf", -inf } }, -1, -1, N_LAYER));
}

TEST(test_validate_rejects_layer_zero_and_below_default_sentinel)
{
    const Vectors vectors = { { "a.gguf", 1.0F } };

    // Layer 0 is never steered; only -1 means "default"
    ASSERT_MODEL_ERROR(validate_control_vector_config(vectors, 0, -1, N_LAYER));
    ASSERT_MODEL_ERROR(validate_control_vector_config(vectors, -1, 0, N_LAYER));
    ASSERT_MODEL_ERROR(
      validate_control_vector_config(vectors, -2, -1, N_LAYER));
    ASSERT_MODEL_ERROR(
      validate_control_vector_config(vectors, -1, -2, N_LAYER));
}

TEST(test_validate_rejects_inverted_and_out_of_range_layers)
{
    const Vectors vectors = { { "a.gguf", 1.0F } };

    ASSERT_MODEL_ERROR(
      validate_control_vector_config(vectors, 20, 10, N_LAYER));
    ASSERT_MODEL_ERROR(
      validate_control_vector_config(vectors, 1, N_LAYER + 1, N_LAYER));
    ASSERT_MODEL_ERROR(
      validate_control_vector_config(vectors, N_LAYER + 1, -1, N_LAYER));
}

TEST(test_fingerprint_empty_without_vectors)
{
    ASSERT_TRUE(agent_cpp::control_vector_fingerprint({}, -1, -1).empty());
    // Layer range is irrelevant when there is nothing to apply
    ASSERT_TRUE(agent_cpp::control_vector_fingerprint({}, 3, 9).empty());
}

TEST(test_fingerprint_is_stable_and_sensitive_to_settings)
{
    const Vectors base = { { "missing-a.gguf", 0.5F } };
    const std::string fp = agent_cpp::control_vector_fingerprint(base, -1, -1);

    ASSERT_FALSE(fp.empty());
    ASSERT_EQ(fp, agent_cpp::control_vector_fingerprint(base, -1, -1));

    // Scale, path, layer range and vector count all change the fingerprint
    ASSERT_TRUE(fp != agent_cpp::control_vector_fingerprint(
                        Vectors{ { "missing-a.gguf", 0.6F } }, -1, -1));
    ASSERT_TRUE(fp != agent_cpp::control_vector_fingerprint(
                        Vectors{ { "missing-b.gguf", 0.5F } }, -1, -1));
    ASSERT_TRUE(fp != agent_cpp::control_vector_fingerprint(base, 2, -1));
    ASSERT_TRUE(fp != agent_cpp::control_vector_fingerprint(base, -1, 8));
    ASSERT_TRUE(fp !=
                agent_cpp::control_vector_fingerprint(
                  Vectors{ base[0], { "missing-c.gguf", 1.0F } }, -1, -1));
}

TEST(test_fingerprint_changes_when_vector_file_changes)
{
    const auto path = std::filesystem::temp_directory_path() /
                      "agent_cpp_test_control_vector.gguf";
    const Vectors vectors = { { path.string(), 1.0F } };

    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out << "first";
    }
    const std::string before =
      agent_cpp::control_vector_fingerprint(vectors, -1, -1);

    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out << "second, and longer";
    }
    const std::string after =
      agent_cpp::control_vector_fingerprint(vectors, -1, -1);

    std::error_code ec;
    std::filesystem::remove(path, ec);

    ASSERT_TRUE(before != after);
}

// Loading and applying a vector requires a GGUF model and context, so that
// path is not covered here. Verify it manually, e.g. with a vector from
// llama.cpp's llama-cvector-generator (see examples/control-vector).

int
main()
{
    std::cout << "\n=== Running Control Vector Unit Tests ===\n" << std::endl;

    try {
        RUN_TEST(test_model_config_control_vectors_defaults);
        RUN_TEST(test_control_vector_config_default_scale);
        RUN_TEST(test_model_config_control_vectors_accepts_multiple_vectors);
        RUN_TEST(test_validate_resolves_default_layer_range);
        RUN_TEST(test_validate_keeps_explicit_layer_range);
        RUN_TEST(test_validate_accepts_boundary_layer_ranges);
        RUN_TEST(test_validate_accepts_negative_and_zero_scale);
        RUN_TEST(test_validate_rejects_empty_path);
        RUN_TEST(test_validate_rejects_non_finite_scale);
        RUN_TEST(test_validate_rejects_layer_zero_and_below_default_sentinel);
        RUN_TEST(test_validate_rejects_inverted_and_out_of_range_layers);
        RUN_TEST(test_fingerprint_empty_without_vectors);
        RUN_TEST(test_fingerprint_is_stable_and_sensitive_to_settings);
        RUN_TEST(test_fingerprint_changes_when_vector_file_changes);

        std::cout << "\n=== All tests passed! ✓ ===\n" << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "\n✗ TEST FAILED: " << e.what() << std::endl;
        return 1;
    }
}
