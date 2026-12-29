#include "af_admin.h"

#include "af_knobs.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace nc {
namespace {

// ---- JSON, as much as the commands need: one object of scalars, integer lists and one level of nested scalars ----------------------
struct Reader {
    const char* p;
    const char* end;
    std::string err;

    bool fail(const char* what) {
        if (err.empty()) err = what;
        return false;
    }
    void space() { while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) ++p; }
    bool take(char c) {
        space();
        if (p >= end || *p != c) return false;
        ++p;
        return true;
    }
    bool string(std::string& out) {
        if (!take('"')) return fail("expected a string");
        out.clear();
        while (p < end && *p != '"') {
            char c = *p++;
            if (c == '\\') {
                if (p >= end) break;
                c = *p++;
                if (c == 'n') c = '\n';
                else if (c == 't') c = '\t';
                else if (c != '"' && c != '\\' && c != '/') return fail("unsupported escape in a string");
            }
            out += c;
        }
        if (p >= end) return fail("unterminated string");
        ++p;
        return true;
    }
    // A number, true, false or null as written, or the content of a string
    bool scalar(std::string& out) {
        space();
        if (p < end && *p == '"') return string(out);
        out.clear();
        while (p < end && (std::isalnum(static_cast<unsigned char>(*p)) || *p == '-' || *p == '+' || *p == '.')) out += *p++;
        return out.empty() ? fail("expected a value") : true;
    }
    bool ints(std::vector<int>& out) {
        if (!take('[')) return fail("expected a list");
        if (take(']')) return true;
        do {
            space();
            bool neg = p < end && *p == '-';
            if (neg) ++p;
            if (p >= end || *p < '0' || *p > '9') return fail("expected a whole number in the list");
            int64_t v = 0;
            while (p < end && *p >= '0' && *p <= '9') {
                v = v * 10 + (*p++ - '0');
                if (v > INT32_MAX) return fail("number too large");
            }
            out.push_back(static_cast<int>(neg ? -v : v));
        } while (take(','));
        return take(']') ? true : fail("expected ] after the list");
    }
};

bool to_i64(const std::string& s, int64_t& out) {
    if (s == "true" || s == "false") { out = s == "true"; return true; }
    if (s.empty()) return false;
    errno = 0;
    char* end = nullptr;
    const long long v = std::strtoll(s.c_str(), &end, 0);
    if (errno != 0 || *end != '\0') return false;
    out = v;
    return true;
}

// RUNTIME knobs that use buffers placed at the start. Looked up by name, because other parts of ArcFlash own them.
struct Placed {
    const char* knob;       // must not leave 0 ...
    const char* placement;  // ... unless this one is off,
    int64_t     any;        // has this value, or the knob was on at the start
};
constexpr Placed kPlaced[] = {
    {"AF_MOE_EARLY",     "AF_SCRATCH_ARENA", 2},
    {"AF_PREFILL_YIELD", "AF_SCRATCH_ARENA", 2},
};

// Values at the start. Only af_apply_set changes a knob later, and it needs af_check_set before it.
int64_t boot_value(int id) {
    static const std::vector<int64_t> boot = [] {
        std::vector<int64_t> v(static_cast<size_t>(AfKnob::COUNT_));
        for (size_t i = 0; i < v.size(); ++i) v[i] = af_get(static_cast<AfKnob>(i));
        return v;
    }();
    return boot[static_cast<size_t>(id)];
}

std::atomic<uint32_t> g_epoch{0};
std::atomic<uint64_t> g_progress{0};

int64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
std::atomic<int64_t> g_last_ms{now_ms()};

} // namespace

bool af_is_command(const std::string& line) {
    Reader r{line.data(), line.data() + line.size(), {}};
    std::string key;
    return r.take('{') && r.string(key) && key == "af";
}

AfCommand af_parse_command(const std::string& line) {
    AfCommand c;
    Reader r{line.data(), line.data() + line.size(), {}};
    if (!r.take('{')) { c.error = "expected an object"; return c; }
    do {
        std::string key, v;
        if (!r.string(key)) break;
        if (!r.take(':')) { r.fail("expected : after a name"); break; }
        if (key == "ids") {
            if (!r.ints(c.ids)) break;
        } else if (key == "set") {
            c.has_set = true;
            if (!r.take('{')) { r.fail("set must be an object"); break; }
            if (!r.take('}')) {
                do {
                    std::string name;
                    if (!r.string(name)) break;
                    if (!r.take(':')) { r.fail("expected : after a name"); break; }
                    if (!r.scalar(v)) break;
                    c.set.emplace_back(name, v);
                } while (r.take(','));
                if (r.err.empty() && !r.take('}')) r.fail("expected } after set");
            }
        } else if (r.scalar(v)) {
            if (key == "af") {
                c.name = v;
            } else if (key == "seconds") {
                char* e = nullptr;
                c.seconds = std::strtod(v.c_str(), &e);
                if (*e != '\0' || !(c.seconds > 0 && c.seconds <= 86400)) r.fail("seconds must be a number above 0 and up to 86400");
            } else if (key == "top") {
                c.top = v == "true" || v == "1";
            } else if (key == "gap") {
                c.gap = v == "true" || v == "1";
            } else {
                r.fail("unknown field");
                r.err += " " + key;
            }
        }
        if (!r.err.empty()) break;
    } while (r.take(','));
    if (r.err.empty() && !r.take('}')) r.fail("expected } at the end");
    r.space();
    if (r.err.empty() && r.p != r.end) r.fail("text after the command");
    c.error = r.err;
    return c;
}

std::string af_json_str(const std::string& s) {
    std::string out = "\"";
    for (char ch : s) {
        const auto u = static_cast<unsigned char>(ch);
        if (ch == '"' || ch == '\\') { out += '\\'; out += ch; }
        else if (u < 0x20) { char b[8]; std::snprintf(b, sizeof(b), "\\u%04x", u); out += b; }
        else out += ch;
    }
    return out + "\"";
}

std::string af_error_reply(const std::string& why) { return "{\"ok\":false,\"error\":" + af_json_str(why) + "}\n"; }

std::string af_check_set(const std::vector<std::pair<std::string, std::string>>& set, std::vector<AfKnobWire>& out) {
    boot_value(0);
    out.clear();
    if (set.empty()) return "set is empty";
    for (const auto& kv : set) {
        const int id = af_find(kv.first);
        if (id < 0) {
            for (int i = 0; i < static_cast<int>(AfStrKnob::COUNT_); ++i) {
                if (kv.first == af_str_info(static_cast<AfStrKnob>(i)).name) return kv.first + " is a text knob and needs a restart";
            }
            return kv.first + " is not a knob of this engine";
        }
        const AfKnobInfo& k = af_info(static_cast<AfKnob>(id));
        if (k.klass != AfClass::RUNTIME) return kv.first + " needs a restart";
        AfKnobWire w;
        w.id = id;
        if (!to_i64(kv.second, w.value)) return kv.first + " must be a whole number, not " + kv.second;
        if (w.value < k.lo || w.value > k.hi) {
            return kv.first + "=" + kv.second + " is outside [" + std::to_string(k.lo) + ", " + std::to_string(k.hi) + "]";
        }
        for (const auto& e : out) if (e.id == id) return kv.first + " is given twice";
        for (const Placed& p : kPlaced) {
            if (kv.first != p.knob || w.value == 0 || boot_value(id) != 0) continue;
            const int by = af_find(p.placement);
            const int64_t mode = by < 0 ? 0 : af_get(static_cast<AfKnob>(by));
            if (mode != 0 && mode != p.any) {
                return kv.first + " has no buffers in this process: start with " + p.placement + "=" + std::to_string(p.any);
            }
        }
        out.push_back(w);
    }
    // The combinations that no start would accept
    const std::string why = af_rule_refusal([&](AfKnob k) {
        for (const auto& e : out) if (e.id == static_cast<int>(k)) return e.value;
        return af_get(k);
    });
    return why;
}

bool af_apply_set(const AfKnobWire* w, size_t n) {
    bool num = false;
    for (size_t i = 0; i < n; ++i) {
        if (w[i].id < 0 || w[i].id >= static_cast<int>(AfKnob::COUNT_)) continue;   // the digest will differ
        const auto k = static_cast<AfKnob>(w[i].id);
        if (af_get(k) == w[i].value) continue;
        if (af_set(k, w[i].value) && af_info(k).numerics != AfNum::SAME_BITS) num = true;
    }
    return num;
}

uint32_t af_epoch() { return g_epoch.load(std::memory_order_relaxed); }
void     af_set_epoch(uint32_t e) { g_epoch.store(e, std::memory_order_relaxed); }

std::string AfAdminQueue::submit(Job job, double seconds, const std::function<void()>& wake) {
    auto e = std::make_shared<Entry>();
    e->job = std::move(job);
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!closed_.empty()) return closed_;
        q_.push_back(e);
        waiting_.fetch_add(1, std::memory_order_release);
    }
    wake();
    std::unique_lock<std::mutex> lk(mu_);
    const auto done = [&] { return e->state == DONE; };
    if (!cv_.wait_for(lk, std::chrono::duration<double>(seconds), done)) {
        if (e->state == QUEUED) {
            q_.erase(std::find(q_.begin(), q_.end(), e));
            waiting_.fetch_sub(1, std::memory_order_release);
            return af_error_reply("the engine was not idle in time, nothing was changed");
        }
        cv_.wait(lk, done);     // it runs right now, which takes milliseconds
    }
    return e->job.reply;
}

void AfAdminQueue::run(const std::function<void(Job&)>& work) {
    while (true) {
        std::shared_ptr<Entry> e;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (q_.empty()) return;
            e = q_.front();
            q_.pop_front();
            e->state = RUNNING;
            waiting_.fetch_sub(1, std::memory_order_release);
        }
        work(e->job);
        {
            std::lock_guard<std::mutex> lk(mu_);
            e->state = DONE;
        }
        cv_.notify_all();
    }
}

void AfAdminQueue::close(const std::string& reply) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        closed_ = reply;
        for (auto& e : q_) { e->job.reply = reply; e->state = DONE; }
        waiting_.fetch_sub(static_cast<int>(q_.size()), std::memory_order_release);
        q_.clear();
    }
    cv_.notify_all();
}

void af_progress() {
    if (af(AF_HEALTH) == 0) return;
    g_progress.fetch_add(1, std::memory_order_relaxed);
    g_last_ms.store(now_ms(), std::memory_order_relaxed);
}
uint64_t af_progress_count() { return g_progress.load(std::memory_order_relaxed); }
int64_t  af_idle_ms() { return now_ms() - g_last_ms.load(std::memory_order_relaxed); }

std::string af_score_reply(const AfScoreSink& s, int cached, double ms, bool with_top) {
    size_t missing = 0;
    double sum = 0;
    for (float v : s.nll) {
        if (std::isfinite(v)) sum += v; else ++missing;
    }
    if (missing > 0) {
        return af_error_reply(std::to_string(missing) + " of " + std::to_string(s.nll.size()) + " tokens have no score, " +
                              std::to_string(cached) + " prompt tokens came from a stored prefix");
    }
    char b[160];
    std::snprintf(b, sizeof(b), "{\"ok\":true,\"digits\":9,\"scored\":%zu,\"mean_nll\":%.9g,\"prefill_ms\":%.3f,\"nll\":[", s.nll.size(),
                  s.nll.empty() ? 0.0 : sum / static_cast<double>(s.nll.size()), ms);
    std::string out = b;
    out.reserve(out.size() + s.nll.size() * (with_top ? 21 : 14) + s.gap.size() * 14 + 32);
    // Nine digits give every float back exactly, so that two replies can be compared bit by bit.
    auto append_values = [&](const std::vector<float>& values) {
        for (size_t i = 0; i < values.size(); ++i) {
            const int n = std::snprintf(b, sizeof(b), "%s%.9g", i ? "," : "", static_cast<double>(values[i]));
            out.append(b, static_cast<size_t>(n));
        }
        out += "]";
    };
    append_values(s.nll);
    if (with_top) {
        out += ",\"top\":[";
        for (size_t i = 0; i < s.top.size(); ++i) out += (i ? "," : "") + std::to_string(s.top[i]);
        out += "]";
    }
    if (!s.gap.empty()) {
        if (s.gap.size() != s.nll.size()) return af_error_reply("wrong number of score gaps");
        for (float v : s.gap) if (!std::isfinite(v) || v < 0) return af_error_reply("invalid score gap");
        out += ",\"gap\":[";
        append_values(s.gap);
    }
    return out + "}\n";
}

} // namespace nc
