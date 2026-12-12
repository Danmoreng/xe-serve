// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// See ComfyUI 35415ae, nodes_json_prompt, nodes_bounding_boxes, nodes_string.
#include "structured.hpp"
#include <algorithm>
#include <array>
#include <string_view>

namespace xe2::imagegen {
namespace {

using Items = std::vector<std::string>;

void require(bool ok, const std::string& reason) {
    if (!ok) throw std::invalid_argument("structured prompt: " + reason);
}

void fields(const JsonVal& v, std::initializer_list<std::string_view> names) {
    require(v.type == JsonVal::Object, "expected an object");
    for (const auto& [key, _] : v.obj)
        require(std::find(names.begin(), names.end(), key) != names.end(), "unknown field " + key);
}

std::string text(const JsonVal& v, const std::string& key, const std::string& fallback = {}) {
    if (!v.has(key)) return fallback;
    const auto& item = v.at(key);
    require(item.type == JsonVal::String, key + " must be a string");
    return item.str;
}

int integer(const JsonVal& v, const std::string& key, int fallback, int low, int high) {
    if (!v.has(key)) return fallback;
    const auto n = v.at(key).req_int(key);
    require(n >= low && n <= high, "invalid " + key);
    return int(n);
}

// JsonVal's map sorts object members. Here order, separators, newlines and
// escaping must all survive tokenization exactly as in Python's json.dumps.
struct Writer {
    int indent;
    std::string join(const Items& values, int depth, char open = '{', char close = '}') const {
        std::string result(1,open);
        if (!values.empty()) {
            const auto line = "\n" + std::string((depth+1)*indent,' ');
            for (std::size_t i = 0; i < values.size(); ++i) {
                if (i) result += indent ? "," : ", ";
                if (indent) result += line;
                result += values[i];
            }
            if (indent) result += "\n" + std::string(depth*indent,' ');
        }
        result += close;
        return result;
    }
    std::string array(const Items& items, int depth) const {
        return join(items, depth, '[', ']');
    }
};

std::string field(const std::string& key, const std::string& value) {
    return json_escape(key) + ": " + json_escape(value);
}

void palette(const Writer& out, Items& fields, const JsonVal& source, int depth, bool element) {
    require(!source.has("palette") || !source.has("color_palette"), "ambiguous palette");
    const auto key = source.has("palette") ? "palette" : "color_palette";
    if (!source.has(key)) return;
    const auto& list = source.at(key);
    require(list.type == JsonVal::Array, "palette must be an ordered array");
    Items colors;
    for (const auto& entry : list.arr) {
        require(entry.type == JsonVal::String, "expected a hex color");
        auto color = entry.str;
        if (color.empty()) continue;
        const std::size_t start = color[0] == '#' ? 1 : 0;
        require(color.size() == start + 6, "expected RRGGBB or #RRGGBB");
        for (std::size_t i = start; i < color.size(); ++i) {
            char& c = color[i];
            if (c >= 'a' && c <= 'f') c -= 'a'-'A';
            require((c >= 'A' && c <= 'F') || (c >= '0' && c <= '9'), "invalid hex color");
        }
        if (!element || colors.size() < 5) colors.push_back(json_escape(color));
    }
    require(colors.size() <= 16, "global palette exceeds 16 colors");
    if (!colors.empty()) fields.push_back("\"color_palette\": " + out.array(colors,depth));
}

double coordinate(const JsonVal& v) {
    require(v.type == JsonVal::Number && std::isfinite(v.num), "expected a finite box coordinate");
    return v.num;
}

Items bounds(const JsonVal& v, bool pixel, int width, int height) {
    // ComfyUI rounds to nearest with ties to even, clamps, then sorts.
    auto round_grid = [](double x) {
        const double clamped = std::clamp(x,0.,1000.);
        const int base = int(clamped);
        const double f = clamped-base;
        return base + int(f > 0.5 || (f == 0.5 && base%2));
    };
    std::array<int,4> box{};
    if (pixel) {
        const double x = coordinate(v.at("x"))/width, y = coordinate(v.at("y"))/height;
        const double w = coordinate(v.at("width"))/width, h = coordinate(v.at("height"))/height;
        box = {round_grid(y*1000), round_grid(x*1000), round_grid((y+h)*1000), round_grid((x+w)*1000)};
    } else {
        const auto& xy = v.at("bbox");
        require(xy.type == JsonVal::Array && xy.arr.size() == 4, "expected bbox [ymin,xmin,ymax,xmax]");
        for (int i = 0; i < 4; ++i) box[i] = round_grid(coordinate(xy.arr[i]));
    }
    if (box[0] > box[2]) std::swap(box[0],box[2]);
    if (box[1] > box[3]) std::swap(box[1],box[3]);
    Items result;
    for (int value : box) result.push_back(std::to_string(value));
    return result;
}

Items elements(const Writer& out, const JsonVal& spec) {
    const bool pixel = spec.has("boxes");
    require(!pixel || !spec.has("elements"), "choose either boxes or elements");
    const int width = integer(spec,"width",1024,64,16384), height = integer(spec,"height",1024,64,16384);
    if (!pixel && !spec.has("elements")) return {};
    const auto& list = spec.at(pixel ? "boxes" : "elements");
    require(list.type == JsonVal::Array, "expected an ordered list of elements");
    Items result;
    for (const auto& box : list.arr) {
        if (pixel && box.has("metadata")) {
            fields(box, {"x","y","width","height","metadata"});
            fields(box.at("metadata"), {"type","text","desc","palette","color_palette"});
        } else if (pixel)
            fields(box, {"x","y","width","height","type","text","desc","palette","color_palette"});
        else
            fields(box, {"bbox","type","text","desc","palette","color_palette"});
        const auto& source = box.has("metadata") ? box.at("metadata") : box;
        const auto type = text(source,"type","obj");
        require(type == "obj" || type == "text", "element type must be obj or text");
        Items item{field("type",type), "\"bbox\": " + out.array(bounds(box,pixel,width,height),4)};
        if (type == "text") item.push_back(field("text",text(source,"text")));
        else require(text(source,"text").empty(), "use type=text for lettering");
        item.push_back(field("desc",text(source,"desc")));
        palette(out,item,source,4,true);
        result.push_back(out.join(item,3));
    }
    return result;
}

} // namespace

std::string structured_prompt(const JsonVal& spec) {
    fields(spec, {"high_level_description","background","style","photo","art_style","aesthetics","lighting",
                  "medium","color_palette","elements","boxes","width","height","indent"});
    const Writer out{integer(spec,"indent",2,0,8)};
    Items result;
    const auto description = text(spec,"high_level_description");
    if (description.find_first_not_of(" \t\r\n\v\f") != std::string::npos)
        result.push_back(field("high_level_description",description));

    const bool nested = spec.has("style") && spec.at("style").type == JsonVal::Object;
    const auto& style = nested ? spec.at("style") : spec;
    if (nested) {
        fields(style, {"style","photo","art_style"});
        require(!spec.has("photo") && !spec.has("art_style"), "put style details inside the style object");
    }
    const auto kind = text(style,"style","none");
    require(kind == "none" || kind == "photo" || kind == "art_style", "unknown style");
    if (kind != "none") {
        Items details{field("aesthetics",text(spec,"aesthetics")), field("lighting",text(spec,"lighting"))};
        if (kind == "photo") details.push_back(field(kind,text(style,kind)));
        details.push_back(field("medium",text(spec,"medium")));
        if (kind == "art_style") details.push_back(field(kind,text(style,kind)));
        palette(out,details,spec,2,false);
        result.push_back("\"style_description\": " + out.join(details,1));
    }
    Items composition{field("background",text(spec,"background")),
                      "\"elements\": " + out.array(elements(out,spec),2)};
    result.push_back("\"compositional_deconstruction\": " + out.join(composition,1));
    return out.join(result,0);
}

} // namespace xe2::imagegen
