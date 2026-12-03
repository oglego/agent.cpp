#include "control_vector.h"
#include "error.h"
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <system_error>

namespace agent_cpp {

namespace {

bool
is_valid_layer_setting(int layer)
{
    return layer == CONTROL_VECTOR_DEFAULT_LAYER || layer >= 1;
}

} // namespace

ControlVectorLayerRange
validate_control_vector_config(const std::vector<ControlVectorConfig>& vectors,
                               int layer_start,
                               int layer_end,
                               int32_t n_layer)
{
    for (const ControlVectorConfig& vector : vectors) {
        if (vector.path.empty()) {
            throw ModelError("control vector path is empty");
        }
        if (!std::isfinite(vector.scale)) {
            throw ModelError("control vector scale must be finite ('" +
                             vector.path + "')");
        }
    }

    if (!is_valid_layer_setting(layer_start)) {
        throw ModelError("invalid control vector start layer " +
                         std::to_string(layer_start) +
                         " (use -1 for the default, or a layer >= 1)");
    }
    if (!is_valid_layer_setting(layer_end)) {
        throw ModelError("invalid control vector end layer " +
                         std::to_string(layer_end) +
                         " (use -1 for the default, or a layer >= 1)");
    }

    const int32_t start =
      layer_start == CONTROL_VECTOR_DEFAULT_LAYER ? 1 : layer_start;
    const int32_t end =
      layer_end == CONTROL_VECTOR_DEFAULT_LAYER ? n_layer : layer_end;
    if (start > end || end > n_layer) {
        throw ModelError("invalid control vector layer range [" +
                         std::to_string(start) + ", " + std::to_string(end) +
                         "] for a model with " + std::to_string(n_layer) +
                         " layers");
    }

    return { start, end };
}

std::string
control_vector_fingerprint(const std::vector<ControlVectorConfig>& vectors,
                           int layer_start,
                           int layer_end)
{
    if (vectors.empty()) {
        return {};
    }

    std::string fingerprint;
    for (const ControlVectorConfig& vector : vectors) {
        char scale[32];
        std::snprintf(scale, sizeof(scale), "%.9g", vector.scale);

        // A regenerated vector at the same path must invalidate the cache, so
        // include file identity. A missing file just yields "?" markers.
        std::error_code ec;
        std::string size = "?";
        const auto file_size = std::filesystem::file_size(vector.path, ec);
        if (!ec) {
            size = std::to_string(file_size);
        }
        std::string mtime = "?";
        const auto write_time =
          std::filesystem::last_write_time(vector.path, ec);
        if (!ec) {
            mtime = std::to_string(
              static_cast<long long>(write_time.time_since_epoch().count()));
        }

        fingerprint +=
          vector.path + '|' + scale + '|' + size + '|' + mtime + '\n';
    }
    fingerprint +=
      "layers=" + std::to_string(layer_start) + ':' + std::to_string(layer_end);
    return fingerprint;
}

} // namespace agent_cpp
