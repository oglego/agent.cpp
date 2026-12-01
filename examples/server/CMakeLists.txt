cmake_minimum_required(VERSION 3.14)
project(agent-server VERSION 0.1.0)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Pass -DAGENT_CPP_BUILD_MCP=ON to enable --mcp-url (requires OpenSSL)
option(AGENT_CPP_BUILD_MCP "Build MCP client" OFF)

add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../.. ${CMAKE_CURRENT_BINARY_DIR}/agent-cpp)

find_package(Threads REQUIRED)
add_executable(agent-server server.cpp)

target_include_directories(agent-server PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../../src
    ${CMAKE_CURRENT_SOURCE_DIR}/../../deps/cpp-httplib
    ${CMAKE_CURRENT_SOURCE_DIR}/../shared
    ${LLAMA_SOURCE_DIR}/common
    ${LLAMA_SOURCE_DIR}/ggml/include
    ${LLAMA_SOURCE_DIR}/include
    ${LLAMA_SOURCE_DIR}/vendor
)

target_link_libraries(agent-server PRIVATE agent ${LLAMA_COMMON_TARGET} llama Threads::Threads)
target_compile_features(agent-server PRIVATE cxx_std_17)

if(AGENT_CPP_BUILD_MCP)
    target_compile_definitions(agent-server PRIVATE AGENT_SERVER_WITH_MCP)
    target_link_libraries(agent-server PRIVATE mcp_client)
endif()

message(STATUS "Server example configured.")
