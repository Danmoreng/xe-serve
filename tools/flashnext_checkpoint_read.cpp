// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "qwen4_ngram.hpp"
#include "safetensors.hpp"
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc,char** argv) {
    if (argc!=4) return 2;
    std::string dir=argv[1], path=dir+"/ngram_lm4_row160.bin";
    xe2::SafetensorsStore st;
    if (std::string(argv[2])!="table-only") {
        st.open_dir(dir);
        if (st.num_tensors()!=std::stoul(argv[2])) throw std::runtime_error("index count");
    }
    xe2::Qwen4NgramTable tbl;
    tbl.load(path,false,"mmap");
    xe2::Qwen4NgramTable::check_geometry(tbl.num_heads,tbl.heads_per_ngram,tbl.head_dim,2560,8,3);
    if (tbl.row_bytes!=80 || tbl.num_rows!=320001536 || tbl.format!=xe2::Qwen4NgramFormat::LM4_GLOBAL_ROW128)
        throw std::runtime_error("LM4 metadata");
    int32_t tokens[]={248044,17,42,248044,22102};
    std::vector<uint16_t> out(5*2560), ref(out.size());
    tbl.gather_batch(tokens,0,5,out.data());
    std::ifstream oracle(argv[3],std::ios::binary);
    oracle.read(reinterpret_cast<char*>(ref.data()),ref.size()*2);
    if (!oracle || out!=ref) throw std::runtime_error("source oracle does not match engine gather");
    std::printf("PASS xe-serve SafetensorsStore: %zu files, %zu tensors; LM4 v2: 16x160, 80 B/row, all %zu BF16 gather values match pinned HF oracle\n",
                st.num_files(),st.num_tensors(),out.size());
}
