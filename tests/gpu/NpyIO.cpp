#include "NpyIO.h"

#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace gpu {

NpyArray LoadNpy(const std::filesystem::path& path)
{
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path.string());
    char magic[6];
    f.read(magic, 6);
    if (!f || std::memcmp(magic, "\x93NUMPY", 6) != 0) throw std::runtime_error(path.string() + ": not an .npy file");
    uint8_t ver[2];
    f.read(reinterpret_cast<char*>(ver), 2);
    uint32_t headerLen = 0;
    if (ver[0] == 1) { uint16_t l; f.read(reinterpret_cast<char*>(&l), 2); headerLen = l; }
    else { f.read(reinterpret_cast<char*>(&headerLen), 4); }
    std::string header(headerLen, '\0');
    f.read(header.data(), headerLen);
    if (!f) throw std::runtime_error(path.string() + ": truncated header");

    NpyArray a;
    auto value = [&](const std::string& key) -> std::string {
        size_t k = header.find("'" + key + "'");
        if (k == std::string::npos) throw std::runtime_error(path.string() + ": header lacks " + key);
        size_t c = header.find(':', k);
        return header.substr(c + 1);
    };
    std::string d = value("descr");
    size_t q1 = d.find('\''), q2 = d.find('\'', q1 + 1);
    a.descr = d.substr(q1 + 1, q2 - q1 - 1);
    if (value("fortran_order").find("True") < value("fortran_order").find(',')) throw std::runtime_error(path.string() + ": Fortran order unsupported");
    std::string s = value("shape");
    size_t p1 = s.find('('), p2 = s.find(')');
    std::string dims = s.substr(p1 + 1, p2 - p1 - 1);
    std::stringstream ss(dims);
    std::string tok;
    while (std::getline(ss, tok, ','))
        if (tok.find_first_of("0123456789") != std::string::npos) a.shape.push_back(static_cast<size_t>(std::stoull(tok)));

    size_t item = 0;
    if (a.descr == "<f4" || a.descr == "<i4" || a.descr == "<u4") item = 4;
    else if (a.descr == "<f8" || a.descr == "<i8" || a.descr == "<u8") item = 8;
    else if (a.descr == "|u1" || a.descr == "|b1") item = 1;
    else throw std::runtime_error(path.string() + ": unsupported dtype " + a.descr);
    a.bytes.resize(a.Count() * item);
    f.read(reinterpret_cast<char*>(a.bytes.data()), static_cast<std::streamsize>(a.bytes.size()));
    if (!f) throw std::runtime_error(path.string() + ": truncated data");
    return a;
}

std::vector<float> NpyToFloat(const NpyArray& a)
{
    std::vector<float> out(a.Count());
    if (a.descr == "<f4") std::memcpy(out.data(), a.bytes.data(), a.bytes.size());
    else if (a.descr == "<f8") { for (size_t i = 0; i < out.size(); ++i) { double v; std::memcpy(&v, a.bytes.data() + 8 * i, 8); out[i] = static_cast<float>(v); } }
    else throw std::runtime_error("expected a float array, got " + a.descr);
    return out;
}

std::vector<uint32_t> NpyToUint32(const NpyArray& a)
{
    std::vector<uint32_t> out(a.Count());
    for (size_t i = 0; i < out.size(); ++i)
    {
        long long v = 0;
        if (a.descr == "<i8") { int64_t t; std::memcpy(&t, a.bytes.data() + 8 * i, 8); v = t; }
        else if (a.descr == "<i4") { int32_t t; std::memcpy(&t, a.bytes.data() + 4 * i, 4); v = t; }
        else if (a.descr == "<u4") { uint32_t t; std::memcpy(&t, a.bytes.data() + 4 * i, 4); v = t; }
        else if (a.descr == "<u8") { uint64_t t; std::memcpy(&t, a.bytes.data() + 8 * i, 8); v = static_cast<long long>(t); }
        else if (a.descr == "|u1") v = a.bytes[i];
        else throw std::runtime_error("expected an integer array, got " + a.descr);
        if (v < 0 || v > 0xFFFFFFFFll) throw std::runtime_error("integer value out of uint32 range");
        out[i] = static_cast<uint32_t>(v);
    }
    return out;
}

static void WriteNpy(const std::filesystem::path& path, const char* descr, const std::vector<size_t>& shape, const void* data, size_t bytes)
{
    std::filesystem::create_directories(path.parent_path().empty() ? "." : path.parent_path());
    std::string shp = "(";
    for (size_t i = 0; i < shape.size(); ++i) shp += std::to_string(shape[i]) + (shape.size() == 1 ? "," : (i + 1 < shape.size() ? ", " : ""));
    shp += ")";
    std::string h = std::string("{'descr': '") + descr + "', 'fortran_order': False, 'shape': " + shp + ", }";
    while ((10 + h.size() + 1) % 64 != 0) h.push_back(' ');
    h.push_back('\n');
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot write " + path.string());
    f.write("\x93NUMPY\x01\x00", 8);
    uint16_t l = static_cast<uint16_t>(h.size());
    f.write(reinterpret_cast<const char*>(&l), 2);
    f.write(h.data(), static_cast<std::streamsize>(h.size()));
    f.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
    if (!f) throw std::runtime_error("write failed: " + path.string());
}

void SaveNpy(const std::filesystem::path& p, const std::vector<size_t>& shape, const float* d)
{
    size_t n = 1; for (size_t s : shape) n *= s;
    WriteNpy(p, "<f4", shape, d, n * 4);
}

void SaveNpy(const std::filesystem::path& p, const std::vector<size_t>& shape, const uint32_t* d)
{
    size_t n = 1; for (size_t s : shape) n *= s;
    WriteNpy(p, "<u4", shape, d, n * 4);
}

}  // namespace gpu
