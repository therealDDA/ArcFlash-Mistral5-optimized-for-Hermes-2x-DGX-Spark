#include "nc_json_constraint.h"

#include <cassert>
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

static bool bit_is_set(const std::vector<uint32_t>& bits, int id) {
    return ((bits[id >> 5] >> (id & 31)) & 1u) != 0u;
}

static void check_sequence(nc::JsonConstraint& jc, const nc::JsonVocab& v, const std::vector<int>& seq, bool expect_complete = true) {
    std::vector<uint32_t> bits;
    for (int tok : seq) {
        jc.fill_allowed_bitset(v, bits);
        if (!bit_is_set(bits, tok)) {
            std::fprintf(stderr, "Token %d (%s) unexpectedly disallowed!\n",
                         tok, tok < v.vocab_size ? v.tok_bytes[tok].c_str() : "?");
            std::abort();
        }
        assert(jc.advance(v, tok));
    }
    jc.fill_allowed_bitset(v, bits);
    assert(bit_is_set(bits, v.eos_id) == expect_complete);
}

static void test_json_object_synthetic() {
    nc::JsonVocab v;
    v.init_synthetic({"{", "}", "[", "]", ":", ",", "\"", "a", "b", "1", "0", " ", "true", "null", "hello", "\\n"}, 4, 2);
    auto tok = [&](const std::string& p) {
        for (int i = v.num_special; i < v.vocab_size; ++i)
            if (v.tok_bytes[i] == p) return i;
        std::abort();
    };
    nc::JsonConstraint jc;
    assert(jc.init(R"({"type":"object"})", false, 3, 2));
    // Must not allow EOS or non-'{' at start
    std::vector<uint32_t> bits;
    jc.fill_allowed_bitset(v, bits);
    assert(!bit_is_set(bits, 2));
    assert(bit_is_set(bits, tok("{")));
    assert(!bit_is_set(bits, tok("[")));
    assert(!bit_is_set(bits, tok("hello")));
    // Valid nested object
    check_sequence(jc, v, {
        tok("{"), tok("\""), tok("a"), tok("\""), tok(":"), tok("1"), tok("0"),
        tok(","), tok("\""), tok("b"), tok("\""), tok(":"), tok("["),
        tok("true"), tok(","), tok("null"), tok(","), tok("\""), tok("hello"), tok("\\n"), tok("\""),
        tok("]"), tok("}"),
    }, true);
}

static void test_json_schema_synthetic() {
    nc::JsonVocab v;
    v.init_synthetic({"{", "}", "[", "]", ":", ",", "\"", "name", "age", "ok", "cat", "dog", "1", "2", " ", "true", "null", "bad", "x"}, 4, 2);
    auto tok = [&](const std::string& p) {
        for (int i = v.num_special; i < v.vocab_size; ++i)
            if (v.tok_bytes[i] == p) return i;
        std::abort();
    };

    const char* schema = R"({
      "type": "object",
      "$defs": { "pet": { "enum": ["cat", "dog"] } },
      "properties": {
        "name": { "type": "string", "minLength": 1 },
        "age":  { "type": "integer" },
        "ok":   { "type": ["boolean", "null"] },
        "pet":  { "$ref": "#/$defs/pet" }
      },
      "required": ["name", "age"],
      "additionalProperties": false
    })";
    nc::JsonConstraint jc;
    assert(jc.init(schema, true, 3, 2)); // starts in_think=true!

    // While in_think, all tokens allowed
    std::vector<uint32_t> bits;
    jc.fill_allowed_bitset(v, bits);
    assert(bit_is_set(bits, tok("bad")));
    assert(jc.advance(v, tok("bad")));
    assert(jc.constraining() == false);
    assert(jc.advance(v, 3)); // [/THINK]
    assert(jc.constraining() == true);

    // Must open object and cannot close early before required keys
    jc.fill_allowed_bitset(v, bits);
    assert(bit_is_set(bits, tok("{")));
    assert(!bit_is_set(bits, tok("bad")));
    assert(jc.advance(v, tok("{")));
    jc.fill_allowed_bitset(v, bits);
    assert(!bit_is_set(bits, tok("}")));

    check_sequence(jc, v, {
        tok("\""), tok("name"), tok("\""), tok(":"), tok("\""), tok("x"), tok("\""),
        tok(","), tok("\""), tok("age"), tok("\""), tok(":"), tok("1"), tok("2"),
        tok("}")
    }, true);

    // Once root JSON is closed, ONLY EOS is allowed (no trailing whitespace loops at T=1.0)
    jc.fill_allowed_bitset(v, bits);
    assert(bit_is_set(bits, v.eos_id));
    assert(!bit_is_set(bits, tok(" ")));

    // Strict key must reject bogus '\n' escape when no property contains '\n'
    {
        nc::JsonVocab ve;
        ve.init_synthetic({"{", "}", ":", ",", "\"", "note", "n", "\\n", "\\\"", "null"}, 4, 2);
        auto te = [&](const std::string& p) {
            for (int i = ve.num_special; i < ve.vocab_size; ++i)
                if (ve.tok_bytes[i] == p) return i;
            std::abort();
        };
        nc::JsonConstraint je;
        assert(je.init(R"({"type":"object","properties":{"note":{"type":["string","null"]}},"required":["note"],"additionalProperties":false})", false, 3, 2));
        assert(je.advance(ve, te("{")));
        assert(je.advance(ve, te("\"")));
        assert(je.advance(ve, te("n")));
        std::vector<uint32_t> eb;
        je.fill_allowed_bitset(ve, eb);
        assert(!bit_is_set(eb, te("\\n")));
        assert(!bit_is_set(eb, te("\\\"")));
    }

    // Unsatisfiable / invalid schemas rejected
    nc::JsonConstraint bad;
    assert(!bad.init(R"({"type":"string","enum":[]})", false, 3, 2));
    assert(!bad.init(R"({"type":"bogus"})", false, 3, 2));
    assert(!bad.init(R"({"type":"object","required":["missing"],"additionalProperties":false})", false, 3, 2));
    assert(!bad.init("not json", false, 3, 2));
}

static void test_real_tekken_if_present() {
    const char* path = "/home/zurih/models/hf/NemoChonk-Nano-95B-A7B-Preview-Derisked/tekken.json";
    std::ifstream chk(path);
    if (!chk) {
        std::printf("SKIP real tekken.json test (not found)\n");
        return;
    }
    nc::JsonVocab v;
    auto t0 = std::chrono::steady_clock::now();
    assert(v.load_tekken_json(path, 262144));
    auto t1 = std::chrono::steady_clock::now();
    double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    nc::JsonConstraint jc;
    const char* schema = R"({"type":"object","properties":{"answer":{"type":"integer"},"note":{"type":"string"}},"required":["answer"],"additionalProperties":false})";
    assert(jc.init(schema, false, 3, 2));
    std::vector<uint32_t> bits;
    auto s0 = std::chrono::steady_clock::now();
    jc.fill_allowed_bitset(v, bits);
    auto s1 = std::chrono::steady_clock::now();
    double step_ms = std::chrono::duration<double, std::milli>(s1 - s0).count();
    assert(!bit_is_set(bits, 2)); // cannot stop before JSON
    int allowed = 0;
    for (uint32_t w : bits) allowed += __builtin_popcount(w);
    assert(allowed > 0 && allowed < 200000);
    auto find_tok = [&](const std::string& w) {
        for (int i = v.num_special; i < v.vocab_size; ++i)
            if (v.tok_bytes[i] == w) return i;
        return -1;
    };
    int nonempty = 0;
    for (int i = v.num_special; i < v.vocab_size; ++i)
        if (!v.tok_bytes[i].empty()) ++nonempty;
    assert(nonempty == 261144);
    for (const char* w : {"France", "Paris", " Tokyo", "priority", "city", "tags", "note", "}", "{"}) {
        assert(find_tok(w) >= v.num_special);
    }
    // Verify free-string step speed & that normal word tokens ("France", "Paris") are allowed
    assert(jc.advance(v, find_tok("{")));
    assert(jc.advance(v, find_tok("\"")));
    assert(jc.advance(v, find_tok("note")));
    assert(jc.advance(v, find_tok("\"")));
    assert(jc.advance(v, find_tok(":")));
    assert(jc.advance(v, find_tok("\"")));
    auto f0 = std::chrono::steady_clock::now();
    jc.fill_allowed_bitset(v, bits);
    auto f1 = std::chrono::steady_clock::now();
    double free_ms = std::chrono::duration<double, std::milli>(f1 - f0).count();
    assert(bit_is_set(bits, find_tok("France")));
    assert(bit_is_set(bits, find_tok("Paris")));
    std::printf("test_json_constraint: real tekken loaded %d/%d tokens in %.1f ms, start=%.2f ms (allowed=%d), free_str=%.2f ms\n",
                nonempty, 261144, load_ms, step_ms, allowed, free_ms);
}

int main() {
    test_json_object_synthetic();
    test_json_schema_synthetic();
    test_real_tekken_if_present();
    std::printf("test_json_constraint: ALL PASSED\n");
    return 0;
}
