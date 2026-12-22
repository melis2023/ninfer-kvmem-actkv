#include "serve/http_server.h"

#include <nlohmann/json.hpp>

#include <iostream>
#include <string>
#include <thread>

namespace {

using Json = nlohmann::json;

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

} // namespace

int main() {
    int failures = 0;
    using ninfer::serve::api_route_pattern;
    using ninfer::serve::canonical_api_path;

    // An Anthropic SDK given a base URL ending in /v1 adds one more /v1; only that one is removed.
    failures += check(canonical_api_path("/v1/v1/messages") == "/v1/messages" &&
                          canonical_api_path("/v1/v1/models/qwen") == "/v1/models/qwen",
                      "a doubled /v1 prefix must name the /v1 endpoint");
    failures += check(canonical_api_path("/v1/messages") == "/v1/messages" &&
                          canonical_api_path("/v1/v1/v1/messages") == "/v1/v1/messages" &&
                          canonical_api_path("/v1/v1") == "/v1/v1" &&
                          canonical_api_path("/health") == "/health",
                      "only a single doubled /v1 prefix may be removed");

    // Errors on a doubled path keep the envelope and request-id header of the endpoint it names.
    ninfer::serve::ServeOptions options;
    httplib::Request missing_messages;
    missing_messages.path = "/v1/v1/messages/missing";
    httplib::Response missing_response;
    missing_response.status = 404;
    const auto missing_result =
        ninfer::serve::handle_unrendered_http_error(options, missing_messages, missing_response);
    failures += check(missing_result == httplib::Server::HandlerResponse::Handled &&
                          !missing_response.body.empty() &&
                          Json::parse(missing_response.body).at("type") == "error" &&
                          missing_response.has_header("request-id") &&
                          !missing_response.has_header("x-request-id"),
                      "a doubled Anthropic path must keep the Anthropic error envelope");
    httplib::Request oversized_responses;
    oversized_responses.path = "/v1/v1/responses";
    httplib::Response oversized_response;
    oversized_response.status = 413;
    const auto oversized_result = ninfer::serve::handle_unrendered_http_error(
        options, oversized_responses, oversized_response);
    failures += check(oversized_result == httplib::Server::HandlerResponse::Handled &&
                          Json::parse(oversized_response.body).at("error").at("code") ==
                              "request_too_large" &&
                          oversized_response.has_header("x-request-id"),
                      "a doubled OpenAI path must keep the OpenAI error envelope");

    // POST /shutdown is an API route: the engine key applies to it when configured, on top of
    // its own --admin-token.
    httplib::Request shutdown_request;
    shutdown_request.method = "POST";
    shutdown_request.path   = "/shutdown";
    failures += check(ninfer::serve::requires_api_key("secret", false, shutdown_request) &&
                          ninfer::serve::requires_api_key("secret", true, shutdown_request),
                      "POST /shutdown must retain API-key checks with and without WebUI");
    failures += check(!ninfer::serve::requires_api_key("", false, shutdown_request),
                      "without a configured key nothing requires one");
    // Route patterns reach the handler under either prefix and keep the endpoint's own captures.
    httplib::Server server;
    server.Post(api_route_pattern("/messages"),
                [](const httplib::Request&, httplib::Response& res) {
                    res.set_content("messages", "text/plain");
                });
    server.Get(api_route_pattern(R"(/models/(.+))"),
               [](const httplib::Request& req, httplib::Response& res) {
                   const std::string id = req.matches.size() > 1 ? req.matches[1].str() : "";
                   res.set_content(id, "text/plain");
               });
    server.Get("/stats", [](const httplib::Request&, httplib::Response& res) {
        res.set_content("server_stats", "text/plain");
    });
    server.Get(api_route_pattern("/stats"), [](const httplib::Request&, httplib::Response& res) {
        res.set_content("decide_stats", "text/plain");
    });
    server.Post(api_route_pattern("/decide"), [](const httplib::Request&, httplib::Response& res) {
        res.set_content("decide", "text/plain");
    });
    const int port = server.bind_to_any_port("127.0.0.1");
    failures += check(port > 0, "test server could not bind a loopback port");
    if (port > 0) {
        std::thread listener([&server] { server.listen_after_bind(); });
        server.wait_until_ready();
        httplib::Client client("127.0.0.1", port);
        const auto post_status = [&client](const char* path) {
            const httplib::Result result = client.Post(path, "{}", "application/json");
            return result ? result->status : -1;
        };
        failures += check(post_status("/v1/messages") == 200 &&
                              post_status("/v1/v1/messages") == 200,
                          "the messages route must answer under /v1 and /v1/v1");
        failures += check(post_status("/v1/decide") == 200 && post_status("/v1/v1/decide") == 200 &&
                              post_status("/decide") == 404,
                          "the decide route must answer under /v1 and /v1/v1 only");
        const httplib::Result raw_stats = client.Get("/stats");
        const httplib::Result v1_stats  = client.Get("/v1/stats");
        const httplib::Result v1v1_stats = client.Get("/v1/v1/stats");
        failures += check(raw_stats && raw_stats->status == 200 &&
                              raw_stats->body == "server_stats" && v1_stats &&
                              v1_stats->status == 200 && v1_stats->body == "decide_stats" &&
                              v1v1_stats && v1v1_stats->status == 200 &&
                              v1v1_stats->body == "decide_stats",
                          "GET /v1/stats must route cleanly without shadowing GET /stats");
        failures += check(post_status("/messages") == 404 &&
                              post_status("/v1/v1/v1/messages") == 404 &&
                              post_status("/v2/v1/messages") == 404,
                          "only the /v1 and single doubled /v1 prefixes may reach a route");
        const httplib::Result model = client.Get("/v1/v1/models/qwen3.8-27b");
        failures += check(model && model->status == 200 && model->body == "qwen3.8-27b",
                          "a doubled prefix must not shift the route's capture groups");
        server.stop();
        listener.join();
    }

    if (failures == 0) { std::cout << "http routes tests passed\n"; }
    return failures == 0 ? 0 : 1;
}
