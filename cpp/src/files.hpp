#pragma once
// Small reader for the JSON metadata and NumPy's uncompressed, C-order arrays.
// It never evaluates Python expressions or object arrays.
#include <cctype>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <sstream>
#include "bus.hpp"

namespace bus::files {
namespace fs = std::filesystem;
inline void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

struct Json {
    char type = 'n';
    std::string text;
    std::map<std::string, Json> fields;
    std::vector<Json> items;
    const Json& at(const std::string& key) const {
        auto it = fields.find(key);
        require(it != fields.end(), "missing key: " + key);
        return it->second;
    }
    const std::string& str() const {
        require(type == '"', "expected a string");
        return text;
    }
    double number() const {
        require(type == 'd', "expected a number");
        double x = std::stod(text);
        require(std::isfinite(x), "nonfinite number");
        return x;
    }
    int integer() const {
        double x = number();
        require(x >= 0 && x <= 2147483647 && x == std::floor(x), "expected a nonnegative integer");
        return static_cast<int>(x);
    }
    bool flag() const {
        require(type == 'b', "expected a boolean");
        return text == "true";
    }
};

class Parser {
    std::string s;
    size_t i = 0;
    char peek() const { return i < s.size() ? s[i] : '\0'; }
    void ws() { while (std::isspace(static_cast<unsigned char>(peek()))) ++i; }
    bool take(char c) { if (peek() != c) return false; ++i; return true; }
    static void check(bool ok) { require(ok, "invalid instance.json"); }
    unsigned hex() {
        unsigned code = 0;
        for (int k = 0; k < 4; ++k) {
            unsigned char c = peek();
            check(std::isxdigit(c));
            code = 16 * code + (std::isdigit(c) ? c - '0' : std::tolower(c) - 'a' + 10);
            ++i;
        }
        return code;
    }
    std::string string() {
        check(take('"'));
        std::string out;
        while (!take('"')) {
            check(static_cast<unsigned char>(peek()) >= 32);
            if (!take('\\')) { out += s[i++]; continue; }
            if (take('u')) {
                unsigned c = hex();
                if (c >= 0xd800 && c <= 0xdbff) {
                    check(take('\\') && take('u'));
                    unsigned b = hex();
                    check(b >= 0xdc00 && b <= 0xdfff);
                    c = 65536 + (c - 0xd800) * 1024 + b - 0xdc00;
                }
                check(c < 0xd800 || c > 0xdfff);
                if (c < 128) out += char(c);
                else {
                    if (c < 2048) out += char(192 | c >> 6);
                    else {
                        if (c < 65536) out += char(224 | c >> 12);
                        else {
                            out += char(240 | c >> 18);
                            out += char(128 | ((c >> 12) & 63));
                        }
                        out += char(128 | ((c >> 6) & 63));
                    }
                    out += char(128 | (c & 63));
                }
            } else {
                auto pos = std::string("\"\\/bfnrt").find(peek());
                check(pos != std::string::npos);
                out += "\"\\/\b\f\n\r\t"[pos];
                ++i;
            }
        }
        return out;
    }
    void digits() {
        check(std::isdigit(static_cast<unsigned char>(peek())));
        while (std::isdigit(static_cast<unsigned char>(peek()))) ++i;
    }
    Json value(int depth) {
        check(depth < 100);
        ws();
        Json v;
        v.type = peek();
        if (take('{')) {
            ws();
            if (!take('}')) {
                do {
                    ws();
                    std::string key = string();
                    ws(); check(take(':'));
                    check(v.fields.emplace(key, value(depth+1)).second);
                    ws();
                } while (take(','));
                check(take('}'));
            }
        } else if (take('[')) {
            ws();
            if (!take(']')) {
                do { v.items.push_back(value(depth+1)); ws(); } while (take(','));
                check(take(']'));
            }
        } else if (peek() == '"') v.text = string();
        else if (s.compare(i, 4, "null") == 0) i += 4;
        else if (s.compare(i, 4, "true") == 0 || s.compare(i, 5, "false") == 0) {
            v.type = 'b'; v.text = peek() == 't' ? "true" : "false"; i += v.text.size();
        } else {
            size_t begin = i;
            take('-');
            if (!take('0')) digits();
            if (take('.')) digits();
            if (take('e') || take('E')) { if (!take('+')) take('-'); digits(); }
            v.type = 'd'; v.text = s.substr(begin, i-begin);
        }
        return v;
    }
public:
    Json read_string(std::string input) {
        s=std::move(input);
        i = 0;
        auto v = value(0); ws(); check(i == s.size());
        return v;
    }
    Json read(const fs::path& file) {
        std::ifstream f(file, std::ios::binary);
        require(bool(f), "cannot open instance.json");
        return read_string(std::string(std::istreambuf_iterator<char>(f), {}));
    }
};

struct Arrays {
    fs::path dir;
    const Json& names;
    template<class T>
    std::vector<T> get(const std::string& key, const std::string& dtype, int cols = 0, int rows = -1) const {
        fs::path name = fs::u8path(names.at(key).str());
        require(!name.has_parent_path() && !name.has_root_path(), "expected a local array filename");
        std::ifstream f(dir / name, std::ios::binary);
        char prefix[8];
        require(bool(f.read(prefix, 8)) && std::string(prefix, 6) == "\x93NUMPY" &&
                prefix[6] >= 1 && prefix[6] <= 3, "bad NPY prefix: " + key);
        unsigned len = 0;
        for (int k=0; k<(prefix[6]==1 ? 2 : 4); ++k) {
            int b = f.get();
            require(b >= 0, "truncated header");
            len |= unsigned(b) << (8*k);
        }
        require(len > 0 && len <= 65536, "invalid NPY header length");
        std::string h(len, ' ');
        require(bool(f.read(h.data(), len)), "short header");
        auto field = [&](const std::string& label) {
            auto pos = h.find("'" + label + "'");
            require(pos != std::string::npos, "bad NPY header");
            pos = h.find(':', pos);
            require(pos != std::string::npos, "bad NPY field");
            return h.find_first_not_of(" \t", pos+1);
        };
        require(h.compare(field("descr"), dtype.size()+2, "'"+dtype+"'")==0, "wrong dtype: "+key);
        require(h.compare(field("fortran_order"), 5, "False")==0, "expected C-order: "+key);
        std::istringstream shape(h.substr(field("shape")));
        char a, b, c;
        int n, width = 1;
        require(bool(shape >> a >> n >> b) && a=='(' && n>=0 && b==',', "invalid shape: "+key);
        if (cols) require(bool(shape >> width) && width==cols, "wrong column count: "+key);
        require(bool(shape >> c) && c==')' && (rows<0 || n==rows), "wrong shape: "+key);
        size_t count = size_t(n) * width;
        require(count <= 2147483647 && fs::file_size(dir/name) == size_t(f.tellg())+count*sizeof(T),
                "array size mismatch: "+key);
        std::vector<T> values(count);
        if (count) require(bool(f.read(reinterpret_cast<char*>(values.data()), count*sizeof(T))), "truncated "+key);
        return values;
    }
};
} // namespace bus::files
