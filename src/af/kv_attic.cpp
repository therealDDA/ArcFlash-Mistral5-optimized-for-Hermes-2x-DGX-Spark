// spark-attic v0.1.9 src/{attic.h,proto.h,atticd.c}: one authenticated
// SOCK_SEQPACKET request, an exact-size reply and one SCM_RIGHTS descriptor.
#include "af_attic_detail.h"

#include <cstring>
#include <fcntl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>

namespace nc::attic {

int request(int sock, std::string_view key) {
    if (key.empty() || key.size() > 127) return -1;
    for (unsigned char ch : key)
        if (ch < 32 || ch > 126 || ch == '"' || ch == '\\') return -1;
    char body[256];
    const int len = std::snprintf(body, sizeof body, "{\"op\":\"alloc\",\"size\":%llu,\"key\":\"%.*s\"}",
                                  static_cast<unsigned long long>(AF_ATTIC_LOAN), int(key.size()), key.data());
    const bool sent = len > 0 && size_t(len) < sizeof body && send(sock, body, len, MSG_NOSIGNAL) == len;
    explicit_bzero(body, sizeof body);
    if (!sent) return -1;

    char reply[256];
    alignas(cmsghdr) unsigned char control[CMSG_SPACE(2 * sizeof(int))]{};
    iovec data{reply, sizeof reply};
    msghdr m{};
    m.msg_iov = &data;
    m.msg_iovlen = 1;
    m.msg_control = control;
    m.msg_controllen = sizeof control;
    const auto n = recvmsg(sock, &m, MSG_CMSG_CLOEXEC);
    if (n < 0) return -1;

    // Even truncated or refused packets may have transferred descriptors.
    // Take ownership before interpreting the payload or ancillary flags.
    Fd received;
    bool ok = n > 0 && !(m.msg_flags & (MSG_TRUNC | MSG_CTRUNC));
    for (auto* c = CMSG_FIRSTHDR(&m); c; c = CMSG_NXTHDR(&m, c)) {
        if (c->cmsg_level != SOL_SOCKET || c->cmsg_type != SCM_RIGHTS || c->cmsg_len < CMSG_LEN(0)) {
            ok = false;
            continue;
        }
        if (c->cmsg_len != CMSG_LEN(sizeof(int))) ok = false;
        for (size_t off = 0; off + sizeof(int) <= c->cmsg_len - CMSG_LEN(0); off += sizeof(int)) {
            int fd = -1;
            std::memcpy(&fd, CMSG_DATA(c) + off, sizeof fd);
            if (received.value >= 0) { close(fd); ok = false; }
            else received.value = fd;
        }
    }
    char expected[80];
    const int want = std::snprintf(expected, sizeof expected, "{\"ok\":true,\"size\":%llu}",
                                   static_cast<unsigned long long>(AF_ATTIC_LOAN));
    if (!ok || n != want || std::memcmp(reply, expected, want) || received.value < 0) return -1;
    const int fd = received.value;
    received.value = -1;
    return fd;
}

int borrow(int& connection) {
    // Never read a key from the environment, print a reply or inherit arbitrary
    // descriptors. Both paths are fixed, mounted by the operator if requested.
    const int sock = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
    connection = sock;
    if (sock < 0) return -1;
    sockaddr_un a{};
    a.sun_family = AF_UNIX;
    std::strcpy(a.sun_path, "/run/spark-attic/attic.sock");
    const timeval timeout{5, 0};
    if (setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof timeout) ||
        setsockopt(sock, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof timeout) ||
        connect(sock, reinterpret_cast<sockaddr*>(&a), sizeof a)) return -1;

    Fd file;
    file.value = open("/etc/spark-attic/key", O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    struct stat st{};
    char text[4096];
    if (file.value < 0 || fstat(file.value, &st) || !S_ISREG(st.st_mode) ||
        st.st_size <= 0 || st.st_size > static_cast<off_t>(sizeof text)) return -1;
    const auto n = read(file.value, text, size_t(st.st_size));
    int fd = -1;
    if (n == st.st_size) {
        const std::string_view key(text, size_t(n));
        const auto first = key.find_first_not_of(" \t\r\n"), last = key.find_last_not_of(" \t\r\n");
        if (first != key.npos) fd = request(sock, key.substr(first, last - first + 1));
    }
    explicit_bzero(text, sizeof text);
    return fd;
}

} // namespace nc::attic
