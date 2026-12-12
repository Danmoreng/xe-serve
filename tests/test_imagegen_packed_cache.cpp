// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#include "imagegen/packed_cache.hpp"
#include <cstdlib>
#include <fstream>
#include <vector>

using xe2::imagegen::PackedCache;
namespace fs = std::filesystem;
namespace {
void require(bool ok) {
    if (!ok) throw std::runtime_error("packed cache regression");
}
template<typename F>
void reject(F f) {
    try { f(); } catch (const std::runtime_error&) { return; }
    throw std::runtime_error("invalid cache entry accepted");
}
struct Temp {
    fs::path dir;
    Temp() {
        auto path = (fs::temp_directory_path() / "xe-packed-cache.XXXXXX").string();
        require(::mkdtemp(path.data()) != nullptr);
        dir = path;
    }
    ~Temp() { std::error_code ec; fs::remove_all(dir, ec); }
};

using Bytes = std::vector<uint8_t>;
Bytes reference(const Bytes& data, size_t n, size_t k) {
    Bytes out(data.size());
    // Independent byte-wise form of id46_qkv_pack's uint32 permutation.
    for (size_t r = 0; r < n; ++r)
        for (size_t c = 0; c < k; ++c)
            out[(((r/16)*(k/4) + c/4)*16 + r%16)*4 + c%4] = data[r*k+c];
    return out;
}
void flip(const fs::path& file, size_t i) {
    require(!::chmod(file.c_str(), 0600));
    std::fstream f(file, std::ios::binary | std::ios::in | std::ios::out);
    char byte{};
    require(bool(f.seekg(i).get(byte)));
    require(bool(f.seekp(i).put(char(byte ^ 1)).flush()));
    f.close();
    require(!::chmod(file.c_str(), 0400));
}
} // namespace

int main() try {
    Temp temp;
    const auto dir = temp.dir / "entries";
    const std::string sha(64, 'b'), name = "layers.0.attention.qkv.weight";
    reject([&] { PackedCache bad(dir, ""); });
    reject([&] { PackedCache bad(dir, std::string(64, 'F')); });
    require(!fs::exists(dir));
    constexpr size_t n = 144, k = 512; // nine panels across eight hashing stripes
    Bytes input(n*k);
    for (size_t i = 0; i < input.size(); ++i) input[i] = uint8_t(i*197 + i/k + i/7);
    auto expected = reference(input,n,k);
    auto get = [&](PackedCache& c) { return c.get(name,n,k,input); };
    {
        PackedCache cache(dir,sha);
        reject([&] { cache.get("",n,k,input); });
        reject([&] { cache.get(name,0,k,{}); });
        reject([&] { cache.get(name,n,0,{}); });
        reject([&] { cache.get(name,n-1,k,{input.data(),(n-1)*k}); });
        reject([&] { cache.get(name,n,128,{input.data(),n*128}); });
        reject([&] { cache.get(name,n,k,{input.data(),input.size()-1}); });
        require(fs::is_empty(dir));
        require(std::ranges::equal(get(cache), expected));
        require(cache.hits() == 0 && cache.misses() == 1 && cache.bytes() == n*k);
    }
    auto file = fs::directory_iterator(dir)->path();
    struct stat st{};
    require(!::stat(dir.c_str(), &st) && (st.st_mode & 0777) == 0700);
    require(!::stat(file.c_str(), &st) && (st.st_mode & 0777) == 0400 &&
            fs::file_size(file) == n*k + 64);
    {
        // Known v1 bytes, cross-checked independently with hashlib. Both
        // portable SHA and OpenSSL builds must be able to read each other.
        std::ifstream in(file, std::ios::binary);
        xe2::Sha256Digest id{}, root{};
        in.seekg(n*k);
        in.read(reinterpret_cast<char*>(id.data()), id.size());
        in.read(reinterpret_cast<char*>(root.data()), root.size());
        require(in && file.stem() == xe2::sha256_hex(id));
        require(xe2::sha256_hex(id) == "7e9dd5ee02f8609e4871057478849b3ca307455f30261f57add335c27d6d1e65");
        require(xe2::sha256_hex(root) == "fb9179451e5ed8f9331dd21ccaceb6847d675d69679f7b70c494d8da7e83d438");
    }
    {
        PackedCache cache(dir,sha);
        require(std::ranges::equal(get(cache), expected));
        require(cache.hits() == 1 && !cache.misses() && cache.bytes() == n*k);
        // Same byte count, different matrix shape, name or checkpoint.
        require(std::ranges::equal(cache.get(name,2*n,k/2,input),reference(input,2*n,k/2)));
        require(std::ranges::equal(cache.get(name+"2",n,k,input),expected));
        require(cache.misses() == 2 && cache.bytes() == 3*n*k);
        PackedCache other(dir,std::string(64,'c'));
        require(std::ranges::equal(get(other),expected) && other.misses() == 1);
        Bytes small(input.begin(),input.begin()+16*256);
        for (int i = 0; i < 2; ++i)
            require(std::ranges::equal(other.get(name,16,256,small),reference(small,16,256)));
    }
    auto rejected = [&] {
        PackedCache cache(dir,sha);
        reject([&]{ get(cache); });
        require(!cache.hits() && !cache.misses() && !cache.bytes());
    };
    for (const size_t index : {size_t(0),n*k/2,n*k-1,n*k,n*k+63}) {
        flip(file,index);
        rejected();
        flip(file,index);
    }
    require(!::chmod(file.c_str(),0644));
    rejected();
    require(!::chmod(file.c_str(),0400));
    const auto alias = temp.dir / "alias";
    fs::create_hard_link(file,alias);
    rejected();
    fs::remove(alias);
    fs::rename(file,alias);
    fs::create_symlink(alias,file);
    rejected();
    fs::remove(file);
    fs::rename(alias,file);
    require(!::chmod(file.c_str(),0600));
    fs::resize_file(file,n*k+63);
    require(!::chmod(file.c_str(),0400));
    rejected();
    require(!::chmod(dir.c_str(),0755));
    reject([&]{ PackedCache bad(dir,sha); });
    require(!::chmod(dir.c_str(),0700));
    fs::create_directory_symlink(dir,alias);
    reject([&]{ PackedCache bad(alias,sha); });

    // A competing builder must see either the complete winner or an
    // absent entry. Both callers receive identical, verified content.
    const auto race = temp.dir / "race";
    PackedCache a(race,sha), b(race,sha);
    std::exception_ptr error;
    std::jthread worker([&] {
        try { require(std::ranges::equal(get(a),expected)); }
        catch (...) { error = std::current_exception(); }
    });
    require(std::ranges::equal(get(b),expected));
    worker.join();
    if (error) std::rethrow_exception(error);
    require(a.hits()+b.hits() == 1 && a.misses()+b.misses() == 1);
    require(std::distance(fs::directory_iterator(race),fs::directory_iterator()) == 1);

    std::puts("PASS private VNNI cache, exact layout, reuse, corruption and atomic publication");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
