#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace agent_cpp {

/// Control vector configuration: a llama.cpp control vector GGUF and the
/// strength it is scaled by before being applied
struct ControlVectorConfig
{
    std::string path;
    float scale = 1.0F;
};

/// Sentinel for ModelConfig::control_vector_layer_start/end meaning "use the
/// default" (layer 1 for the start, the last layer for the end)
constexpr int CONTROL_VECTOR_DEFAULT_LAYER = -1;

/// Resolved inclusive layer range a control vector is applied to
struct ControlVectorLayerRange
{
    int32_t start;
    int32_t end;
};

/// @brief Validates a control vector configuration and resolves its layer range
/// @param vectors Control vectors to validate
/// @param layer_start Inclusive first layer, or CONTROL_VECTOR_DEFAULT_LAYER
/// @param layer_end Inclusive last layer, or CONTROL_VECTOR_DEFAULT_LAYER
/// @param n_layer Number of layers in the model
/// @return The resolved range, with defaults substituted
/// @throws agent_cpp::ModelError on an empty path, a non-finite scale, a layer
///         of 0 (layer 0 is never steered) or below -1, or a range that is
///         inverted or extends past n_layer
///
/// Only inspects its arguments: it does not touch the disk, so it is cheap to
/// call before loading anything.
ControlVectorLayerRange
validate_control_vector_config(const std::vector<ControlVectorConfig>& vectors,
                               int layer_start,
                               int layer_end,
                               int32_t n_layer);

/// @brief Builds a string identifying a control vector setup
/// @return An empty string when vectors is empty. Otherwise a string that
///         changes whenever a path, scale, layer range, or a vector file's
///         size or modification time changes.
///
/// Stored next to prompt cache files so a cache computed under one setup is
/// not silently reused under another.
std::string
control_vector_fingerprint(const std::vector<ControlVectorConfig>& vectors,
                           int layer_start,
                           int layer_end);

} // namespace agent_cpp
