#pragma once

#include "petsc8_io.hpp"
#include <algorithm>
#include <chrono>
#include <climits>
#include <cctype>
#include <complex>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace bench {
using Complex = std::complex<double>;
using Clock = std::chrono::steady_clock;
using Path = std::filesystem::path;

inline void require(bool valid, const std::string& message) {
    if (!valid) throw std::runtime_error(message);
}

inline std::string json(const std::string& value) {
    std::ostringstream out;
    out << '"';
    for (unsigned char c : value) {
        if (c == '"' || c == '\\') out << '\\' << c;
        else if (c < 32) out << "\\u00" << std::hex << std::setw(2) << std::setfill('0') << int(c) << std::dec;
        else out << c;
    }
    out << '"';
    return out.str();
}

inline std::string number(long double value) {
    if (!std::isfinite(value)) return "null";
    std::ostringstream out;
    out << std::setprecision(17) << value;
    return out.str();
}

inline void event(const std::string& name, const std::string& fields = "") {
    std::cout << "@bench {\"event\":" << json(name);
    if (!fields.empty()) std::cout << ',' << fields;
    std::cout << '}' << std::endl;
}

inline double seconds(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

inline void phase(const char* name, double elapsed, int code) {
    event("phase", "\"phase\":" + json(name) + ",\"seconds\":" + number(elapsed) + ",\"code\":" + std::to_string(code));
}

enum class Method { lu, cholesky, ldlt };
inline Method method(const std::string& name) {
    if (name == "lu") return Method::lu;
    if (name == "cholesky") return Method::cholesky;
    require(name == "ldlt", "unknown factorization");
    return Method::ldlt;
}

struct Unsupported : std::runtime_error { using std::runtime_error::runtime_error; };
struct SolverError : std::runtime_error { using std::runtime_error::runtime_error; };
struct AllocationError : std::runtime_error { using std::runtime_error::runtime_error; };
struct AuthorizationError : std::runtime_error { using std::runtime_error::runtime_error; };

struct Arguments {
    Path matrix, rhs, rhs_receipt;
    Method factorization;
    int threads;
    Arguments(int argc, char** argv) {
        require(argc == 7, "internal driver expects MATRIX RHS|- METHOD THREADS RHS_RECEIPT LIBRARY|-");
        matrix = argv[1];
        rhs = std::string(argv[2]) == "-" ? Path{} : Path(argv[2]);
        factorization = method(argv[3]);
        threads = std::stoi(argv[4]);
        require(threads > 0, "invalid thread count");
        rhs_receipt = argv[5];
    }
};

struct MarketHeader {
    std::string storage, field, symmetry;
};

inline std::string lower(std::string s) {
    for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

inline bool matrix_market(const Path& file) {
    std::ifstream stream(file, std::ios::binary);
    char prefix[14]{};
    stream.read(prefix, sizeof(prefix));
    require(stream.good() || stream.eof(), "cannot open input: " + file.string());
    return lower(std::string(prefix, sizeof(prefix))) == "%%matrixmarket";
}

inline MarketHeader market_header(std::istream& stream) {
    std::string line, magic, object, extra;
    std::getline(stream, line);
    std::istringstream input(line);
    MarketHeader h;
    require(bool(input >> magic >> object >> h.storage >> h.field >> h.symmetry)
            && !(input >> extra) && lower(magic) == "%%matrixmarket" && lower(object) == "matrix",
            "invalid Matrix Market header");
    h = {lower(h.storage),lower(h.field),lower(h.symmetry)};
    require(h.storage == "coordinate" || h.storage == "array", "unsupported Matrix Market storage");
    require(h.field == "real" || h.field == "integer" || h.field == "complex" || h.field == "pattern",
            "unsupported Matrix Market scalar field");
    require(h.symmetry == "general" || h.symmetry == "symmetric" || h.symmetry == "hermitian" ||
            h.symmetry == "skew-symmetric", "unsupported Matrix Market symmetry");
    return h;
}

inline std::string market_line(std::istream& stream) {
    std::string line;
    while (std::getline(stream, line)) {
        const auto content = line.find_first_not_of(" \t\r");
        if (content != std::string::npos && line[content] != '%') return line;
    }
    return {};
}

inline Complex market_value(std::istream& line, const MarketHeader& h) {
    double re = 1, im = 0;
    if (h.field != "pattern") require(bool(line >> re), "missing Matrix Market value");
    if (h.field == "complex") require(bool(line >> im), "missing imaginary Matrix Market value");
    require(std::isfinite(re) && std::isfinite(im), "nonfinite Matrix Market value");
    return {re, im};
}

template<class T> T cast_value(Complex value) {
    if constexpr (std::is_same_v<T, Complex>) return value;
    else {
        require(value.imag() == 0, "complex value in a real input");
        return value.real();
    }
}

inline bool complex_input(const Path& matrix, bool market) {
    if (market) {
        std::ifstream in(matrix);
        return market_header(in).field == "complex";
    }
    return petsc8::inspect_matrix(matrix.string()).is_complex;
}

template<class T> struct Matrix {
    int n = 0;
    std::vector<std::int64_t> offsets;
    std::vector<std::int32_t> columns;
    std::vector<T> values;
};

template<class T> Matrix<T> load_market(const Path& file) {
    std::ifstream stream(file);
    const auto header = market_header(stream);
    require(header.storage == "coordinate", "sparse Matrix Market matrices must use coordinate storage");
    std::istringstream dimensions(market_line(stream));
    std::int64_t rows, cols, count;
    require(bool(dimensions >> rows >> cols >> count) && rows > 0 && cols > 0 && rows <= INT_MAX && count >= 0,
            "invalid Matrix Market dimensions");
    if (rows != cols) throw Unsupported("matrix is not square");
    using Entry = std::tuple<std::int32_t, std::int32_t, T>;
    std::vector<Entry> entries;
    entries.reserve(static_cast<std::size_t>(count));
    for (std::int64_t k = 0; k < count; ++k) {
        std::istringstream line(market_line(stream));
        std::int64_t r, c;
        require(bool(line >> r >> c) && r >= 1 && r <= rows && c >= 1 && c <= cols,
                "invalid Matrix Market coordinate");
        const auto v = market_value(line, header);
        std::string extra;
        require(!(line >> extra), "extra Matrix Market coordinate fields");
        if (r == c && header.symmetry == "hermitian") require(v.imag() == 0, "nonreal Hermitian diagonal");
        if (r == c && header.symmetry == "skew-symmetric") require(v == Complex{}, "nonzero skew-symmetric diagonal");
        entries.emplace_back(r - 1, c - 1, cast_value<T>(v));
        if (r != c && header.symmetry != "general") {
            const auto mirror = header.symmetry == "hermitian" ? std::conj(v) :
                                header.symmetry == "skew-symmetric" ? -v : v;
            entries.emplace_back(c - 1, r - 1, cast_value<T>(mirror));
        }
    }
    require(market_line(stream).empty(), "extra Matrix Market coordinates");
    auto coordinate = [](const Entry& e) { return std::tie(std::get<0>(e), std::get<1>(e)); };
    std::stable_sort(entries.begin(), entries.end(), [&](const Entry& a, const Entry& b) { return coordinate(a) < coordinate(b); });
    Matrix<T> matrix;
    matrix.n = static_cast<int>(rows);
    matrix.offsets.assign(rows + 1, 0);
    for (auto it = entries.begin(); it != entries.end();) {
        const auto [r, c, first] = *it;
        T value = first;
        auto next = it + 1;
        while (next != entries.end() && coordinate(*next) == coordinate(*it)) value += std::get<2>(*next++);
        require(std::isfinite(std::real(value)) && std::isfinite(std::imag(value)), "nonfinite sum of repeated coordinates");
        ++matrix.offsets[r+1];
        matrix.columns.push_back(c);
        matrix.values.push_back(value);
        it = next;
    }
    for (int r = 0; r < matrix.n; ++r) matrix.offsets[r+1] += matrix.offsets[r];
    return matrix;
}

template<class T> Matrix<T> load_petsc(const Path& file) {
    auto csc = petsc8::read_csc<T>(file.string());
    if (csc.rows != csc.cols || csc.rows == 0 || csc.rows > INT_MAX) throw Unsupported("unsupported PETSc matrix dimensions");
    Matrix<T> matrix;
    matrix.n = static_cast<int>(csc.rows);
    matrix.offsets.assign(csc.rows + 1, 0);
    matrix.columns.resize(csc.nnz());
    matrix.values.resize(csc.nnz());
    for (auto r : csc.rowidx) ++matrix.offsets[r+1];
    for (int r = 0; r < matrix.n; ++r) matrix.offsets[r+1] += matrix.offsets[r];
    auto cursor = matrix.offsets;
    for (std::uint64_t c = 0; c < csc.cols; ++c)
        for (auto k = csc.colptr[c]; k < csc.colptr[c+1]; ++k) {
            auto p = cursor[csc.rowidx[k]]++;
            matrix.columns[p] = static_cast<int>(c);
            matrix.values[p] = csc.values[k];
        }
    return matrix;
}

template<class T> std::vector<T> load_rhs(const Path& file, int n) {
    if (!matrix_market(file)) {
        using namespace petsc8::detail;
        const File raw(file.string());
        const auto width = int_width(raw.fd,0,raw.size,1211214);
        unsigned char header[16];
        pread_exact(raw.fd,header,2*width,0);
        const auto count = positive_int(header+width,width);
        require(count == static_cast<unsigned>(n), "PETSc Vec order differs from the matrix");
        if constexpr (std::is_same_v<T,Complex>) {
            if (raw.size == 2*width + 8*count) {
                const auto real = petsc8::read_rhs<double>(file.string());
                return {real.values.begin(),real.values.end()};
            }
        }
        auto data = petsc8::read_rhs<T>(file.string());
        require(data.rows == unsigned(n) && data.cols == 1, "provide one PETSc Vec with matrix order elements");
        return std::move(data.values);
    }
    std::ifstream stream(file);
    const auto header = market_header(stream);
    require(header.symmetry == "general", "Matrix Market RHS must be general");
    std::istringstream dimensions(market_line(stream));
    std::int64_t rows, cols, count = n;
    require(bool(dimensions >> rows >> cols) && rows == n && cols == 1, "provide one Matrix Market column vector");
    const bool sparse = header.storage == "coordinate";
    if (sparse) require(bool(dimensions >> count) && count >= 0, "invalid Matrix Market RHS count");
    require(sparse || header.field != "pattern", "dense Matrix Market RHS requires values");
    std::vector<T> rhs(n);
    for (std::int64_t k = 0; k < count; ++k) {
        std::istringstream line(market_line(stream));
        std::int64_t r = k + 1, c;
        if (sparse) require(bool(line >> r >> c) && r >= 1 && r <= n && c == 1, "invalid RHS coordinate");
        rhs[r-1] += cast_value<T>(market_value(line, header));
    }
    require(market_line(stream).empty(), "extra Matrix Market RHS entries");
    return rhs;
}

template<class T> using Accumulator = std::conditional_t<std::is_same_v<T, Complex>,std::complex<long double>,long double>;

template<class T> std::vector<T> make_rhs(const Matrix<T>& a) {
    std::vector<T> rhs(a.n);
    for (int r = 0; r < a.n; ++r) {
        Accumulator<T> sum{};
        for (auto k = a.offsets[r]; k < a.offsets[r+1]; ++k) sum += a.values[k];
        rhs[r] = static_cast<T>(sum);
    }
    return rhs;
}

inline void receipt_value(std::ostream& out, double value) {
    std::uint64_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    for (int shift = 56; shift >= 0; shift -= 8) out.put(static_cast<char>(bits >> shift));
}

template<class T> void write_rhs_receipt(const Path& file, const std::vector<T>& rhs) {
    std::ofstream out(file, std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    auto header=[](std::ostream& s, std::uint32_t x) {
        for (int shift = 24; shift >= 0; shift -= 8) s.put(static_cast<char>(x >> shift));
    };
    header(out, 1211214);
    header(out, static_cast<std::uint32_t>(rhs.size()));
    for (auto value : rhs) {
        require(std::isfinite(std::real(value)) && std::isfinite(std::imag(value)), "nonfinite RHS");
        receipt_value(out, std::real(value));
        if constexpr (std::is_same_v<T, Complex>) receipt_value(out, value.imag());
    }
    out.close();
}

template<class T> struct Input {
    Matrix<T> matrix;
    std::vector<T> rhs;
    explicit Input(const Arguments& args, bool market)
        : matrix(market ? load_market<T>(args.matrix) : load_petsc<T>(args.matrix)),
          rhs(args.rhs.empty() ? make_rhs(matrix) : load_rhs<T>(args.rhs, matrix.n)) {
        write_rhs_receipt(args.rhs_receipt, rhs);
        event("input", "\"n\":" + std::to_string(matrix.n) + ",\"nnz\":" + std::to_string(matrix.values.size()) +
              ",\"scalar\":" + json(std::is_same_v<T,Complex> ? "complex128" : "float64"));
    }
};

template<class T> struct Structure { bool symmetric = true, hermitian = true; };

template<class T> Structure<T> inspect_structure(const Matrix<T>& a) {
    Structure<T> result;
    for (int r=0; r<a.n; ++r) {
        for (auto k=a.offsets[r]; k<a.offsets[r+1]; ++k) {
            const auto c = a.columns[k];
            const auto begin = a.columns.begin() + a.offsets[c], end = a.columns.begin() + a.offsets[c+1];
            const auto j = std::lower_bound(begin, end, r);
            const T other = j == end || *j != r ? T{} : a.values[j-a.columns.begin()];
            result.symmetric &= a.values[k] == other;
            if constexpr (std::is_same_v<T,Complex>) result.hermitian &= a.values[k] == std::conj(other);
            else result.hermitian &= a.values[k] == other;
        }
    }
    return result;
}

template<class T> Matrix<T> upper_triangle(const Matrix<T>& a) {
    Matrix<T> upper;
    upper.n = a.n;
    upper.offsets.assign(a.offsets.size(), 0);
    for (int r = 0; r < a.n; ++r) {
        for (auto k = a.offsets[r]; k < a.offsets[r+1]; ++k) {
            if (a.columns[k] < r) continue;
            upper.columns.push_back(a.columns[k]);
            upper.values.push_back(a.values[k]);
        }
        upper.offsets[r+1] = upper.values.size();
    }
    return upper;
}

template<class T> void emit_residual(const Input<T>& input, const std::vector<T>& x) {
    const auto& a = input.matrix;
    long double norm_r = 0, norm_b = 0;
    for (int r = 0; r < a.n; ++r) {
        Accumulator<T> ax{};
        for (auto k = a.offsets[r]; k < a.offsets[r+1]; ++k)
            ax += Accumulator<T>(a.values[k]) * Accumulator<T>(x[a.columns[k]]);
        const auto b = Accumulator<T>(input.rhs[r]);
        norm_r += std::norm(ax - b);
        norm_b += std::norm(b);
    }
    const auto relative = norm_b == 0 ? std::numeric_limits<long double>::quiet_NaN() : std::sqrt(norm_r/norm_b);
    event("residual", "\"relative_l2\":" + number(relative) + ",\"rhs_norm_l2\":" + number(std::sqrt(norm_b)) +
          ",\"zero_rhs\":" + (norm_b == 0 ? "true" : "false"));
}

template<class Run> int single_process(int argc, char** argv, Run run) {
    try {
        const Arguments args(argc, argv);
        const bool market = matrix_market(args.matrix);
        if (complex_input(args.matrix, market)) run(Input<Complex>(args,market), args, argv[6]);
        else run(Input<double>(args,market), args, argv[6]);
        return 0;
    } catch (const Unsupported& ex) {
        event("failure", "\"status\":\"not_applicable\",\"message\":" + json(ex.what()));
        return 3;
    } catch (const AuthorizationError& ex) {
        event("failure", "\"status\":\"license_error\",\"message\":" + json(ex.what()));
    } catch (const AllocationError& ex) {
        event("failure", "\"status\":\"allocation_failed\",\"message\":" + json(ex.what()));
    } catch (const std::bad_alloc& ex) {
        event("failure", "\"status\":\"allocation_failed\",\"message\":" + json(ex.what()));
    } catch (const std::exception& ex) {
        event("failure", "\"status\":\"failed\",\"message\":" + json(ex.what()));
    }
    return 2;
}
}
