#define main nemochonk_embedded_main
#include "../src/main.cpp"
#undef main

#include <chrono>
#include <poll.h>
#include <thread>

namespace {

bool wait_for_dead(const std::shared_ptr<AsyncIpcWriter::Conn>& conn, bool expected) {
    for (int i = 0; i < 100; ++i) {
        if (conn->dead.load(std::memory_order_acquire) == expected) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return conn->dead.load(std::memory_order_acquire) == expected;
}

bool receive_token(int fd) {
    pollfd pfd{fd, POLLIN, 0};
    for (int i = 0; i < 100; ++i) {
        int rc = poll(&pfd, 1, 10);
        if (rc < 0) return false;
        if (rc == 0) continue;
        char buf[128] = {};
        ssize_t n = recv(fd, buf, sizeof(buf), 0);
        return n > 0 && std::string(buf, static_cast<size_t>(n)).find("\"token\":7") != std::string::npos;
    }
    return false;
}

} // namespace

int main() {
    AsyncIpcWriter writer;
    if (!writer.ok()) {
        std::fprintf(stderr, "FAIL writer initialization\n");
        return 2;
    }

    // A UNIX client may finish its request with shutdown(SHUT_WR) and still
    // read the response. RDHUP alone must not cancel that request.
    int half[2] = {-1, -1};
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, half) != 0) return 2;
    auto half_conn = writer.register_conn(half[0]);
    if (shutdown(half[1], SHUT_WR) != 0) return 2;
    // Let the real epoll thread consume RDHUP before asserting the connection
    // remains live; an immediate check would race and produce a false green.
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    if (!wait_for_dead(half_conn, false)) {
        std::fprintf(stderr, "FAIL half-close was treated as disconnect\n");
        return 1;
    }
    if (socket_closed(half[0])) {
        std::fprintf(stderr, "FAIL legacy poll treated half-close as disconnect\n");
        return 1;
    }
    const char token[] = "{\"token\":7}\n";
    if (!writer.enqueue(half_conn, token, sizeof(token) - 1, false)) {
        std::fprintf(stderr, "FAIL half-close rejected response enqueue\n");
        return 1;
    }
    if (!receive_token(half[1])) {
        std::fprintf(stderr, "FAIL half-close client did not receive token\n");
        return 1;
    }
    close(half[1]);
    if (!wait_for_dead(half_conn, true)) {
        std::fprintf(stderr, "FAIL full close after half-close was not detected\n");
        return 1;
    }

    // A full close without a prior half-close must also be detected promptly.
    int full[2] = {-1, -1};
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, full) != 0) return 2;
    auto full_conn = writer.register_conn(full[0]);
    close(full[1]);
    if (!socket_closed(full[0])) {
        std::fprintf(stderr, "FAIL legacy poll did not detect full close\n");
        return 1;
    }
    if (!wait_for_dead(full_conn, true)) {
        std::fprintf(stderr, "FAIL full close was not detected\n");
        return 1;
    }

    std::puts("PASS async IPC half-close and full-close behavior");
    return 0;
}
