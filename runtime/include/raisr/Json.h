// Minimal JSON reader (objects, arrays, strings, numbers, bool, null). Enough for the Phase 2 export metadata; not a general library.
#pragma once
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace raisr::json {

struct ParseError : std::runtime_error { using std::runtime_error::runtime_error; };

class Value
{
public:
    enum class Type { Null, Bool, Number, String, Array, Object };
    Type type = Type::Null;
    bool boolean = false;
    double number = 0.0;
    std::string string;
    std::vector<Value> array;
    std::map<std::string, Value> object;

    bool IsObject() const { return type == Type::Object; }
    bool Has(const std::string& key) const { return type == Type::Object && object.count(key) != 0; }
    const Value& At(const std::string& key) const;          // throws ParseError when absent
    const Value* Find(const std::string& key) const;        // nullptr when absent
    double AsNumber() const;                                  // throws unless Number
    long long AsInt() const;                                  // throws unless Number holding an integer
    const std::string& AsString() const;                      // throws unless String
    const std::vector<Value>& AsArray() const;                // throws unless Array
};

Value Parse(const std::string& text);                         // throws ParseError

}  // namespace raisr::json
