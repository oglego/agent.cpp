#include "error.h"
#include "model.h"
#include "test_utils.h"

TEST(test_model_config_control_vectors_defaults)
{
    agent_cpp::ModelConfig config;

    ASSERT_TRUE(config.control_vectors.empty());
    ASSERT_EQ(config.control_vector_layer_start, -1);
    ASSERT_EQ(config.control_vector_layer_end, -1);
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

// Full control vector loading requires a loaded GGUF model and context. Verify
// manually in examples/control-vector.

int
main()
{
    std::cout << "\n=== Running Control Vector Unit Tests ===\n" << std::endl;

    try {
        RUN_TEST(test_model_config_control_vectors_defaults);
        RUN_TEST(test_control_vector_config_default_scale);
        RUN_TEST(test_model_config_control_vectors_accepts_multiple_vectors);

        std::cout << "\n=== All tests passed! ✓ ===\n" << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "\n✗ TEST FAILED: " << e.what() << std::endl;
        return 1;
    }
}
