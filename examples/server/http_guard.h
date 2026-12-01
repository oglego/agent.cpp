#pragma once

// Small request-validation helpers that protect a local server from being
// driven by web pages the user happens to have open.
//
//  * Content-Type: a browser can send a "simple" cross-site POST (text/plain)
//    without a CORS preflight. Requiring application/json forces a preflight,
//    which this server never approves.
//  * Host header: a DNS-rebinding page reaches 127.0.0.1 under its own
//    hostname. When bound to loopback we only answer to loopback hostnames.

#include <algorithm>
#include <cctype>
#include <string>

namespace http_guard {

inline std::string
lower(std::string s)
{
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return s;
}

// True for "application/json" and "application/json; charset=utf-8".
inline bool
is_json_content_type(const std::string& header)
{
    std::string v = lower(header.substr(0, header.find(';')));
    v.erase(std::remove_if(v.begin(),
                           v.end(),
                           [](unsigned char c) { return std::isspace(c); }),
            v.end());
    return v == "application/json";
}

inline bool
is_loopback_name(const std::string& name)
{
    const std::string n = lower(name);
    if (n == "localhost" || n == "::1" || n == "[::1]") {
        return true;
    }
    // 127.x.y.z only: a hostname such as "127.0.0.1.evil.com" must not match
    return n.rfind("127.", 0) == 0 &&
           std::all_of(n.begin(), n.end(), [](unsigned char c) {
               return std::isdigit(c) || c == '.';
           });
}

// Hostname part of a Host header value: "localhost:8080" -> "localhost",
// "[::1]:8080" -> "[::1]".
inline std::string
host_name(const std::string& host_header)
{
    if (!host_header.empty() && host_header[0] == '[') {
        auto end = host_header.find(']');
        return end == std::string::npos ? host_header
                                        : host_header.substr(0, end + 1);
    }
    return host_header.substr(0, host_header.rfind(':'));
}

// An absent Host header (HTTP/1.0 clients) is allowed: browsers always send it.
inline bool
host_allowed(const std::string& host_header, const std::string& bind_address)
{
    if (!is_loopback_name(bind_address) || host_header.empty()) {
        return true; // deliberately exposed: --api-key is the protection
    }
    return is_loopback_name(host_name(host_header));
}

// Compares in time that depends only on the length of the inputs.
inline bool
constant_time_equals(const std::string& a, const std::string& b)
{
    unsigned char diff = a.size() != b.size();
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; i++) {
        diff |= static_cast<unsigned char>(a[i] ^ b[i]);
    }
    return diff == 0;
}

} // namespace http_guard
