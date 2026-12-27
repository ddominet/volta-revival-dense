#include "serve/http_transport.h"

#include <atomic>
#include <chrono>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#    include <arpa/inet.h>
#    include <netinet/in.h>
#    include <netinet/tcp.h>
#    include <sys/socket.h>
#    include <unistd.h>
#endif

namespace {

using ninfer::serve::ClientDisconnected;
using ninfer::serve::SseTransport;

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

int test_sse_transport() {
    using namespace std::chrono_literals;
    int failures = 0;

    std::vector<std::string> writes;
    bool writable = true;
    bool write_ok = true;
    httplib::DataSink sink;
    sink.write = [&](const char* data, std::size_t size) {
        if (!write_ok) { return false; }
        writes.emplace_back(data, size);
        return true;
    };
    sink.is_writable = [&] { return writable; };

    std::atomic<bool> cancelled{false};
    const SseTransport::Clock::time_point start{100s};
    SseTransport transport(sink, cancelled, 5s, start);

    failures += check(!transport.poll(start + 4999ms) && writes.empty() && !cancelled,
                      "SSE transport emitted a heartbeat before the quiet interval");
    failures +=
        check(!transport.poll(start + 5s) &&
                  writes == std::vector<std::string>{std::string(SseTransport::kHeartbeatComment)},
              "SSE transport did not emit the standard comment heartbeat on time");
    failures += check(!transport.poll(start + 9999ms) && writes.size() == 1,
                      "SSE heartbeat did not reset the quiet interval");

    transport.write("data: token\n\n", start + 10s);
    failures += check(!transport.poll(start + 14999ms) && writes.size() == 2,
                      "normal SSE output did not reset the heartbeat interval");
    failures += check(!transport.poll(start + 15s) && writes.size() == 3 &&
                          writes.back() == SseTransport::kHeartbeatComment,
                      "quiet SSE output did not resume heartbeats after a data event");

    transport.write(std::vector<std::string>{"data: one\n\n", "data: two\n\n"}, start + 16s);
    failures +=
        check(writes.size() == 5 && writes[3] == "data: one\n\n" && writes[4] == "data: two\n\n",
              "SSE transport changed ordered multi-event output");

    writable = false;
    failures += check(transport.poll(start + 16s) && cancelled,
                      "unwritable SSE transport did not cancel its request");
    bool cancelled_write_threw = false;
    try {
        transport.write("data: unreachable\n\n", start + 16s);
    } catch (const ClientDisconnected&) { cancelled_write_threw = true; }
    failures += check(cancelled_write_threw && writes.size() == 5,
                      "cancelled SSE transport accepted another event");

    httplib::DataSink failed_sink;
    failed_sink.write       = [](const char*, std::size_t) { return false; };
    failed_sink.is_writable = [] { return true; };
    std::atomic<bool> heartbeat_cancelled{false};
    SseTransport failed_heartbeat(failed_sink, heartbeat_cancelled, 5s, start);
    failures += check(failed_heartbeat.poll(start + 5s) && heartbeat_cancelled,
                      "failed SSE heartbeat did not cancel its request");

    constexpr std::string_view ping = "event: ping\ndata: {\"type\":\"ping\"}\n\n";
    std::vector<std::string> ping_writes;
    httplib::DataSink ping_sink;
    ping_sink.write = [&](const char* data, std::size_t size) {
        ping_writes.emplace_back(data, size);
        return true;
    };
    ping_sink.is_writable = [] { return true; };
    std::atomic<bool> ping_cancelled{false};
    SseTransport ping_transport(ping_sink, ping_cancelled, 5s, start, ping);
    failures += check(!ping_transport.poll(start + 5s) &&
                          ping_writes == std::vector<std::string>{std::string(ping)},
                      "SSE transport did not emit its protocol-specific heartbeat");

    write_ok = false;
    writable = true;
    std::atomic<bool> event_cancelled{false};
    SseTransport failed_event(sink, event_cancelled, 5s, start);
    bool failed_event_threw = false;
    try {
        failed_event.write("data: failed\n\n", start);
    } catch (const ClientDisconnected&) { failed_event_threw = true; }
    failures += check(failed_event_threw && event_cancelled,
                      "failed SSE event write did not cancel its request");

    std::atomic<bool> releaser_cancelled{true};
    SseTransport released(sink, releaser_cancelled, 5s, start);
    failures += check(released.poll(start),
                      "response resource cancellation was not observed by SSE transport");
    return failures;
}

int test_sse_response_headers() {
    httplib::Response response;
    ninfer::serve::prepare_sse_response(response);
    return check(response.get_header_value("Cache-Control") == "no-cache" &&
                     response.get_header_value("X-Accel-Buffering") == "no",
                 "SSE response lost its no-cache or anti-buffering header");
}

int test_prompt_json_member_order() {
    httplib::Request request;
    request.body =
        R"({"model":"claude-local","tools":[{"name":"probe","input_schema":{"type":"object","properties":{"zeta":{"type":"string"},"alpha":{"type":"object","properties":{"yankee":{"type":"integer"},"bravo":{"type":"boolean"}}}}}}],"messages":[{"role":"assistant","content":[{"type":"tool_use","id":"toolu_1","name":"probe","input":{"zeta":"last","alpha":{"yankee":2,"bravo":true}}}]}],"max_tokens":32})";

    const auto parsed = ninfer::serve::parse_json_body(request);
    return check(
        parsed.at("tools").at(0).at("input_schema").at("properties").dump() ==
                R"({"zeta":{"type":"string"},"alpha":{"type":"object","properties":{"yankee":{"type":"integer"},"bravo":{"type":"boolean"}}}})" &&
            parsed.at("messages").at(0).at("content").at(0).at("input").dump() ==
                R"({"zeta":"last","alpha":{"yankee":2,"bravo":true}})",
        "HTTP request JSON changed prompt-bearing object member order");
}

#if defined(__linux__)
class Socket final {
public:
    explicit Socket(int descriptor = -1) : descriptor_(descriptor) {}

    ~Socket() {
        if (descriptor_ >= 0) { ::close(descriptor_); }
    }

    Socket(const Socket&)            = delete;
    Socket& operator=(const Socket&) = delete;

    [[nodiscard]] int get() const noexcept { return descriptor_; }

private:
    int descriptor_ = -1;
};

template <class T>
bool socket_option_equals(int socket, int level, int option, T expected) {
    T actual{};
    socklen_t size = sizeof(actual);
    return ::getsockopt(socket, level, option, &actual, &size) == 0 && size == sizeof(actual) &&
           actual == expected;
}

int test_inherited_socket_liveness() {
    int failures = 0;
    Socket listener(::socket(AF_INET, SOCK_STREAM, 0));
    if (listener.get() < 0) { return check(false, "failed to create HTTP listener test socket"); }
    ninfer::serve::configure_http_server_socket(listener.get());

    sockaddr_in address{};
    address.sin_family      = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    address.sin_port        = 0;
    if (::bind(listener.get(), reinterpret_cast<const sockaddr*>(&address), sizeof(address)) != 0 ||
        ::listen(listener.get(), 1) != 0) {
        return check(false, "failed to bind HTTP listener test socket");
    }
    socklen_t address_size = sizeof(address);
    if (::getsockname(listener.get(), reinterpret_cast<sockaddr*>(&address), &address_size) != 0) {
        return check(false, "failed to inspect HTTP listener test address");
    }

    Socket client(::socket(AF_INET, SOCK_STREAM, 0));
    if (client.get() < 0 || ::connect(client.get(), reinterpret_cast<const sockaddr*>(&address),
                                      sizeof(address)) != 0) {
        return check(false, "failed to connect HTTP liveness test socket");
    }
    Socket accepted(::accept(listener.get(), nullptr, nullptr));
    if (accepted.get() < 0) { return check(false, "failed to accept HTTP liveness test socket"); }

    failures += check(socket_option_equals(accepted.get(), SOL_SOCKET, SO_KEEPALIVE, 1),
                      "accepted HTTP socket did not inherit SO_KEEPALIVE");
    failures += check(socket_option_equals(accepted.get(), IPPROTO_TCP, TCP_KEEPIDLE, 10),
                      "accepted HTTP socket did not inherit TCP_KEEPIDLE");
    failures += check(socket_option_equals(accepted.get(), IPPROTO_TCP, TCP_KEEPINTVL, 3),
                      "accepted HTTP socket did not inherit TCP_KEEPINTVL");
    failures += check(socket_option_equals(accepted.get(), IPPROTO_TCP, TCP_KEEPCNT, 3),
                      "accepted HTTP socket did not inherit TCP_KEEPCNT");
    failures += check(
        socket_option_equals<unsigned int>(accepted.get(), IPPROTO_TCP, TCP_USER_TIMEOUT, 15000U),
        "accepted HTTP socket did not inherit TCP_USER_TIMEOUT");
    return failures;
}

int test_streaming_rst_cancels_chunked_provider() {
    int failures = 0;
    httplib::Server server;
    std::atomic<bool> in_prefill{false};
    std::atomic<int> chunks_run{0};
    std::atomic<bool> detected_cancel{false};
    std::atomic<bool> stream_cancelled{false};

    server.Post("/stream", [&](const httplib::Request& req, httplib::Response& res) {
        const auto is_closed = req.is_connection_closed;
        ninfer::serve::prepare_sse_response(res);
        res.set_chunked_content_provider(
            "text/event-stream",
            [&, is_closed](std::size_t, httplib::DataSink& sink) -> bool {
                SseTransport transport(sink, stream_cancelled);
                try {
                    transport.write("data: {\"ok\":true}\n\n");
                } catch (const ClientDisconnected&) { return false; }

                in_prefill.store(true, std::memory_order_release);
                for (int chunk = 0; chunk < 20; ++chunk) {
                    const bool closed = (is_closed && is_closed());
                    if (closed) {
                        stream_cancelled.store(true, std::memory_order_release);
                        detected_cancel.store(true, std::memory_order_release);
                        return false;
                    }
                    if (transport.poll()) {
                        detected_cancel.store(true, std::memory_order_release);
                        return false;
                    }
                    chunks_run.fetch_add(1, std::memory_order_acq_rel);
                    std::this_thread::sleep_for(std::chrono::milliseconds(50));
                }
                sink.done();
                return true;
            },
            [&](bool) { stream_cancelled.store(true, std::memory_order_release); });
    });

    const int port = server.bind_to_any_port("127.0.0.1");
    if (port <= 0) { return check(false, "failed to bind test HTTP server"); }
    std::thread srv_thread([&] { server.listen_after_bind(); });
    for (int i = 0; i < 100 && !server.is_running(); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }

    {
        Socket client(::socket(AF_INET, SOCK_STREAM, 0));
        if (client.get() < 0) {
            server.stop();
            srv_thread.join();
            return check(false, "failed to create client socket for streaming RST test");
        }
        linger lg{};
        lg.l_onoff  = 1;
        lg.l_linger = 0;
        (void)::setsockopt(client.get(), SOL_SOCKET, SO_LINGER, &lg, sizeof(lg));

        sockaddr_in addr{};
        addr.sin_family      = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        addr.sin_port        = htons(static_cast<uint16_t>(port));
        if (::connect(client.get(), reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) != 0) {
            server.stop();
            srv_thread.join();
            return check(false, "failed to connect to test HTTP server");
        }
        const std::string req_str =
            "POST /stream HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 2\r\n"
            "Connection: close\r\n\r\n{}";
        (void)::send(client.get(), req_str.data(), req_str.size(), 0);

        for (int i = 0; i < 200 && !in_prefill.load(std::memory_order_acquire); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        // Close with SO_LINGER(1, 0) -> TCP RST mid-prefill.
    }

    for (int i = 0; i < 100 && !detected_cancel.load(std::memory_order_acquire); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    server.stop();
    srv_thread.join();

    failures += check(in_prefill.load(std::memory_order_acquire),
                      "streaming RST test never reached simulated prefill loop");
    failures += check(detected_cancel.load(std::memory_order_acquire) &&
                          stream_cancelled.load(std::memory_order_acquire),
                      "streaming chunked provider did not detect client TCP RST");
    failures += check(chunks_run.load(std::memory_order_acquire) < 10,
                      "streaming chunked provider kept prefilling after client TCP RST");

    // Verify a connected streaming client completes all chunks without false-positive cancellation.
    {
        httplib::Server ok_server;
        std::atomic<int> ok_chunks{0};
        std::atomic<bool> ok_cancelled{false};
        ok_server.Post("/stream", [&](const httplib::Request& req, httplib::Response& res) {
            const auto is_closed = req.is_connection_closed;
            ninfer::serve::prepare_sse_response(res);
            res.set_chunked_content_provider(
                "text/event-stream",
                [&, is_closed](std::size_t, httplib::DataSink& sink) -> bool {
                    SseTransport transport(sink, ok_cancelled);
                    try {
                        transport.write("data: {\"ok\":true}\n\n");
                    } catch (const ClientDisconnected&) { return false; }
                    for (int c = 0; c < 4; ++c) {
                        if ((is_closed && is_closed()) || transport.poll()) {
                            ok_cancelled.store(true, std::memory_order_release);
                            return false;
                        }
                        ok_chunks.fetch_add(1, std::memory_order_acq_rel);
                        std::this_thread::sleep_for(std::chrono::milliseconds(10));
                    }
                    try {
                        transport.write("data: [DONE]\n\n");
                    } catch (const ClientDisconnected&) { return false; }
                    sink.done();
                    return true;
                },
                [&](bool) { ok_cancelled.store(true, std::memory_order_release); });
        });
        const int ok_port = ok_server.bind_to_any_port("127.0.0.1");
        if (ok_port <= 0) { return check(false, "failed to bind healthy streaming test server"); }
        std::thread ok_thread([&] { ok_server.listen_after_bind(); });
        for (int i = 0; i < 100 && !ok_server.is_running(); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        httplib::Client cli("127.0.0.1", ok_port);
        const auto resp = cli.Post("/stream", "{}", "application/json");
        ok_server.stop();
        ok_thread.join();
        failures += check(resp && resp->status == 200 &&
                              resp->body.find("[DONE]") != std::string::npos &&
                              ok_chunks.load(std::memory_order_acquire) == 4,
                          "healthy streaming client was falsely cancelled or truncated");
    }
    return failures;
}
#endif

} // namespace

int main() {
    int failures =
        test_sse_transport() + test_sse_response_headers() + test_prompt_json_member_order();
#if defined(__linux__)
    failures += test_inherited_socket_liveness();
    failures += test_streaming_rst_cancels_chunked_provider();
#endif
    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
