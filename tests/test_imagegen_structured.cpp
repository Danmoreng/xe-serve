// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#include "imagegen/structured.hpp"
#include <iostream>

namespace {
using xe2::imagegen::structured_prompt;

void check(bool valid, const char* message) {
    if (!valid) throw std::runtime_error(message);
}

std::string convert(const std::string& spec) {
    return structured_prompt(JsonParser::parse_document(spec,true));
}

void test_pixel_boxes() {
    // ComfyUI 35415ae CreateBoundingBoxes -> BuildJsonPromptIdeogram
    // -> ConvertDictionaryToString. Keep this exact text, including spaces,
    // Unicode, order, empty fields and Python's nearest-even tie behavior.
    const std::string spec = R"({
        "width": 800, "height": 400, "high_level_description": " Bücher ",
        "style": "art_style", "art_style":"minimal",
        "medium":"graphic_design", "aesthetics":"bright", "lighting":"flat",
        "background":"navy", "color_palette":["#FFffff","#00bBcC"],
        "boxes":[
            {"x":-2,"y":0,"width":802,"height":800,
             "metadata":{"type":"obj","desc":"orange circle",
                         "palette":["#ffee00","#aaaaaa","aaaabb","#cc0000","#012345","#ffcccc"]}},
            {"x":10,"y":250,"width":500,"height":-100,"type":"text",
             "text":"ORBIT 42","desc":"serif","color_palette":["#ffffff"]}
        ]
    })";
    const std::string expected = R"({
  "high_level_description": " Bücher ",
  "style_description": {
    "aesthetics": "bright",
    "lighting": "flat",
    "medium": "graphic_design",
    "art_style": "minimal",
    "color_palette": [
      "#FFFFFF",
      "#00BBCC"
    ]
  },
  "compositional_deconstruction": {
    "background": "navy",
    "elements": [
      {
        "type": "obj",
        "bbox": [
          0,
          0,
          1000,
          1000
        ],
        "desc": "orange circle",
        "color_palette": [
          "#FFEE00",
          "#AAAAAA",
          "AAAABB",
          "#CC0000",
          "#012345"
        ]
      },
      {
        "type": "text",
        "bbox": [
          375,
          12,
          625,
          638
        ],
        "text": "ORBIT 42",
        "desc": "serif",
        "color_palette": [
          "#FFFFFF"
        ]
      }
    ]
  }
})";
    check(convert(spec) == expected, "pixel box or ordered output mismatch");
}

void test_normalized_elements() {
    check(convert(R"({"high_level_description":"   \n", "indent":0})") ==
        R"({"compositional_deconstruction": {"background": "", "elements": []}})", "empty defaults");
    check(convert(R"({"indent":0,"style":{"style":"photo","photo":"35mm"},"medium":"photograph",
                       "background":"A \"quiet\" street","elements":[
                         {"bbox":[900,250,10,750],"desc":"sign"},
                         {"type":"text","text":"🌿\nHELLO","bbox":[100,270,500,700],"color_palette":["","#ccffee"]}
                       ]})") ==
        R"({"style_description": {"aesthetics": "", "lighting": "", "photo": "35mm", "medium": "photograph"}, )"
        R"("compositional_deconstruction": {"background": "A \"quiet\" street", "elements": )"
        R"([{"type": "obj", "bbox": [10, 250, 900, 750], "desc": "sign"}, )"
        R"({"type": "text", "bbox": [100, 270, 500, 700], "text": "🌿\nHELLO", "desc": "", "color_palette": ["#CCFFEE"]}]}})",
        "normalized element or UTF-8 output mismatch");
}

void test_invalid() {
    for (const auto* bad : {
        R"([])", R"({"extra":"unrecognized"})", R"({"style":"sketch"})",
        R"({"style":"photo","color_palette":["#ffxyz0"]})", R"({"indent":1.5})",
        R"({"elements":[],"boxes":[]})", R"({"width":0})", R"({"indent":9})",
        R"({"elements":[{"bbox":[1,2,3]}]})", R"({"elements":[{"bbox":[1,2,"3",4]}]})",
        R"({"elements":[{"type":"unknown","bbox":[1,2,3,4]}]})",
        R"({"boxes":[{"x":0,"y":1,"width":2}]})", R"({"high_level_description":23})",
        R"({"boxes":[{"x":0,"y":0,"width":3,"height":4,"metadata":{},"desc":"ignored"}]})"
    }) {
        try { convert(bad); }
        catch (const std::exception&) { continue; }
        throw std::runtime_error("expected invalid structured input: " + std::string(bad));
    }
}
} // namespace

int main() try {
    test_pixel_boxes();
    test_normalized_elements();
    test_invalid();
    std::cout << "imagegen structured prompt tests passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
