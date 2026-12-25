#pragma once
#include <charconv>
#include <cstdint>
#include <string>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>
using U = unsigned;
template <class T> struct Matrix {
    U rows, width;
    std::vector<T> data;
};
template <class T> Matrix<T> read_matrix(const std::filesystem::path &path) {
    std::ifstream in(path, std::ios::binary);
    U width = 0;
    in.read(reinterpret_cast<char *>(&width), 4);
    if (!in || width == 0 || width > 1048576)
        throw std::runtime_error("invalid matrix " + path.string());
    auto bytes = std::filesystem::file_size(path), stride = (uint64_t(width) + 1) * 4;
    if (!bytes || bytes % stride || bytes / stride > UINT32_MAX)
        throw std::runtime_error("invalid row count");
    Matrix<T> out{U(bytes / stride), width, {}};
    out.data.resize(size_t(out.rows) * width);
    in.seekg(0);
    for (U i = 0; i < out.rows; ++i) {
        U k = 0;
        in.read(reinterpret_cast<char *>(&k), 4);
        in.read(reinterpret_cast<char *>(&out.data[size_t(i) * width]), size_t(width) * 4);
        if (k != width || !in)
            throw std::runtime_error("invalid matrix record");
    }
    return out;
}
inline U parse(const char *v) {
    std::string s(v);
    U n;
    auto [p, e] = std::from_chars(s.data(), s.data() + s.size(), n);
    if (e != std::errc() || p != s.data() + s.size())
        throw std::invalid_argument("invalid unsigned integer");
    return n;
}
