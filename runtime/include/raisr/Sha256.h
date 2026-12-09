#pragma once
#include <cstddef>
#include <cstdint>
#include <string>

namespace raisr {
// Lower-case hex SHA-256 of a byte range (used to verify the exported coefficient file).
std::string Sha256Hex(const void* data, size_t size);
}
