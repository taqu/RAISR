#include "raisr/Json.h"

#include <cmath>
#include <cstdlib>

namespace raisr::json {

const Value& Value::At(const std::string& key) const
{
    const Value* v = Find(key);
    if (!v) throw ParseError("missing JSON field '" + key + "'");
    return *v;
}

const Value* Value::Find(const std::string& key) const
{
    if (type != Type::Object) return nullptr;
    auto it = object.find(key);
    return it == object.end() ? nullptr : &it->second;
}

double Value::AsNumber() const
{
    if (type != Type::Number) throw ParseError("JSON value is not a number");
    return number;
}

long long Value::AsInt() const
{
    double n = AsNumber();
    if (n != std::floor(n)) throw ParseError("JSON number is not an integer");
    return static_cast<long long>(n);
}

const std::string& Value::AsString() const
{
    if (type != Type::String) throw ParseError("JSON value is not a string");
    return string;
}

const std::vector<Value>& Value::AsArray() const
{
    if (type != Type::Array) throw ParseError("JSON value is not an array");
    return array;
}

namespace {

class Parser
{
public:
    explicit Parser(const std::string& t) : s_(t) {}

    Value ParseDocument()
    {
        Value v = ParseValue();
        SkipWs();
        if (pos_ != s_.size()) Fail("trailing characters");
        return v;
    }

private:
    const std::string& s_;
    size_t pos_ = 0;

    [[noreturn]] void Fail(const std::string& what) const
    {
        throw ParseError("JSON parse error at offset " + std::to_string(pos_) + ": " + what);
    }
    void SkipWs() { while (pos_ < s_.size() && (s_[pos_] == ' ' || s_[pos_] == '\n' || s_[pos_] == '\r' || s_[pos_] == '\t')) ++pos_; }
    char Peek() { SkipWs(); if (pos_ >= s_.size()) Fail("unexpected end"); return s_[pos_]; }
    void Expect(char c) { if (Peek() != c) Fail(std::string("expected '") + c + "'"); ++pos_; }
    bool Match(const char* lit)
    {
        size_t n = std::char_traits<char>::length(lit);
        if (s_.compare(pos_, n, lit) == 0) { pos_ += n; return true; }
        return false;
    }

    Value ParseValue()
    {
        char c = Peek();
        Value v;
        if (c == '{') return ParseObject();
        if (c == '[') return ParseArray();
        if (c == '"') { v.type = Value::Type::String; v.string = ParseString(); return v; }
        if (Match("true")) { v.type = Value::Type::Bool; v.boolean = true; return v; }
        if (Match("false")) { v.type = Value::Type::Bool; v.boolean = false; return v; }
        if (Match("null")) return v;
        // NaN / Infinity are rejected on purpose: they are not valid JSON and indicate a corrupted export.
        const char* begin = s_.c_str() + pos_;
        char* end = nullptr;
        double d = std::strtod(begin, &end);
        if (end == begin) Fail("invalid value");
        pos_ += static_cast<size_t>(end - begin);
        v.type = Value::Type::Number;
        v.number = d;
        return v;
    }

    std::string ParseString()
    {
        Expect('"');
        std::string out;
        while (true)
        {
            if (pos_ >= s_.size()) Fail("unterminated string");
            char c = s_[pos_++];
            if (c == '"') break;
            if (c != '\\') { out.push_back(c); continue; }
            if (pos_ >= s_.size()) Fail("bad escape");
            char e = s_[pos_++];
            switch (e)
            {
            case '"': out.push_back('"'); break;
            case '\\': out.push_back('\\'); break;
            case '/': out.push_back('/'); break;
            case 'b': out.push_back('\b'); break;
            case 'f': out.push_back('\f'); break;
            case 'n': out.push_back('\n'); break;
            case 'r': out.push_back('\r'); break;
            case 't': out.push_back('\t'); break;
            case 'u':
            {
                if (pos_ + 4 > s_.size()) Fail("bad \\u escape");
                unsigned cp = static_cast<unsigned>(std::strtoul(s_.substr(pos_, 4).c_str(), nullptr, 16));
                pos_ += 4;
                if (cp < 0x80) out.push_back(static_cast<char>(cp));
                else if (cp < 0x800) { out.push_back(static_cast<char>(0xC0 | (cp >> 6))); out.push_back(static_cast<char>(0x80 | (cp & 0x3F))); }
                else { out.push_back(static_cast<char>(0xE0 | (cp >> 12))); out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F))); out.push_back(static_cast<char>(0x80 | (cp & 0x3F))); }
                break;
            }
            default: Fail("unknown escape");
            }
        }
        return out;
    }

    Value ParseArray()
    {
        Value v; v.type = Value::Type::Array;
        Expect('[');
        if (Peek() == ']') { ++pos_; return v; }
        while (true)
        {
            v.array.push_back(ParseValue());
            char c = Peek();
            ++pos_;
            if (c == ']') break;
            if (c != ',') Fail("expected ',' or ']'");
        }
        return v;
    }

    Value ParseObject()
    {
        Value v; v.type = Value::Type::Object;
        Expect('{');
        if (Peek() == '}') { ++pos_; return v; }
        while (true)
        {
            Peek();
            std::string key = ParseString();
            Expect(':');
            v.object[key] = ParseValue();
            char c = Peek();
            ++pos_;
            if (c == '}') break;
            if (c != ',') Fail("expected ',' or '}'");
        }
        return v;
    }
};

}  // namespace

Value Parse(const std::string& text) { return Parser(text).ParseDocument(); }

}  // namespace raisr::json
