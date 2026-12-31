// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "../src/updater.hpp"

#include <cassert>
#include <cstdio>
#include <sstream>
#include <string>

int main() {
    // 1. SemVer ordering including pre-releases
    assert(xe2::is_newer_version("v0.17.1", "0.17.0"));
    assert(xe2::is_newer_version("v0.17.0", "0.17.0-rc.3"));
    assert(xe2::is_newer_version("v0.17.0-rc.3", "0.17.0-rc.2"));
    assert(!xe2::is_newer_version("v0.17.0-rc.3", "0.17.0"));
    assert(!xe2::is_newer_version("v0.17.1", "0.17.1"));
    assert(!xe2::is_newer_version("v0.16.1", "0.17.1"));

    // 2. Parse GitHub Release JSON object (stable with prebuilt bundle + kernel pack)
    const std::string rel_json = R"json({
        "tag_name": "v0.18.0",
        "name": "xe-serve v0.18.0",
        "prerelease": false,
        "html_url": "https://github.com/SergiioB/xe-serve/releases/tag/v0.18.0",
        "assets": [
            {"name": "xe-serve-kernels-v0.18.0.tar.gz"},
            {"name": "xe-serve-v0.18.0-linux-x86_64.tar.gz"},
            {"name": "xe-serve-v0.18.0-linux-x86_64.tar.gz.sha256"}
        ]
    })json";
    const auto info = xe2::updater::parse_release_json(rel_json);
    assert(info.valid);
    assert(info.tag == "v0.18.0");
    assert(!info.prerelease);
    assert(info.has_prebuilt_bundle);
    assert(info.has_kernel_pack);

    // 3. Parse array response (?per_page=1 with pre-release)
    const std::string pre_json = R"json([{
        "tag_name": "v0.18.0-rc.1",
        "name": "xe-serve v0.18.0-rc.1",
        "prerelease": true,
        "assets": []
    }])json";
    const auto pre = xe2::updater::parse_release_json(pre_json);
    assert(pre.valid);
    assert(pre.prerelease);
    assert(!pre.has_prebuilt_bundle);

    // 4. --check does not execute any upgrade command
    {
        bool executed = false;
        xe2::updater::Options opt;
        opt.check_only = true;
        opt.current_version = "0.17.1";
        opt.fetch_fn = [&](const std::string&) { return rel_json; };
        opt.exec_fn = [&](const std::string&) { executed = true; return 0; };
        std::ostringstream out, err;
        const int rc = xe2::updater::run_update(opt, out, err);
        assert(rc == 0);
        assert(!executed);
        assert(out.str().find("Update available") != std::string::npos);
        assert(out.str().find("Weights compatible: Yes") != std::string::npos);
    }

    // 5. --json produces valid strict JSON
    {
        xe2::updater::Options opt;
        opt.json = true;
        opt.check_only = true;
        opt.current_version = "0.17.1";
        opt.fetch_fn = [&](const std::string&) { return rel_json; };
        std::ostringstream out, err;
        const int rc = xe2::updater::run_update(opt, out, err);
        assert(rc == 0);
        JsonVal parsed;
        assert(JsonParser::try_parse_strict(out.str(), parsed));
        assert(parsed.at("update_available").b == true);
        assert(parsed.at("weights_compatible").b == true);
        assert(parsed.at("has_prebuilt_bundle").b == true);
    }

    // 6. Up to date never invokes exec_fn
    {
        bool executed = false;
        xe2::updater::Options opt;
        opt.check_only = false;
        opt.current_version = "0.18.0";
        opt.fetch_fn = [&](const std::string&) { return rel_json; };
        opt.exec_fn = [&](const std::string&) { executed = true; return 0; };
        std::ostringstream out, err;
        const int rc = xe2::updater::run_update(opt, out, err);
        assert(rc == 0);
        assert(!executed);
        assert(out.str().find("Already up to date") != std::string::npos);
    }

    // 7. Upgrade invokes exec_fn with --update
    {
        std::string ran_cmd;
        xe2::updater::Options opt;
        opt.check_only = false;
        opt.prebuilt = true;
        opt.current_version = "0.17.1";
        opt.fetch_fn = [&](const std::string&) { return rel_json; };
        opt.exec_fn = [&](const std::string& c) { ran_cmd = c; return 0; };
        std::ostringstream out, err;
        const int rc = xe2::updater::run_update(opt, out, err);
        assert(rc == 0);
        assert(ran_cmd.find("--update") != std::string::npos);
        assert(ran_cmd.find("--prebuilt") != std::string::npos);
    }

    // 8. Release tags may contain only SemVer characters: anything else must be rejected before the
    // tag is interpolated into the upgrade shell command (e.g. when no local install.sh is found).
    {
        assert(!xe2::parse_semver("v9.9.9;touch /tmp/x").valid);
        assert(!xe2::parse_semver("v9.9.9 extra").valid);
        assert(!xe2::parse_semver("v9.9.9-rc.1;id").valid);
        assert(!xe2::parse_semver("v1.2").valid);
        assert(!xe2::parse_semver("-1.2.3").valid);
        assert(!xe2::parse_semver("v99999999999999999999.1.1").valid);
        assert(xe2::parse_semver("v0.18.0").valid);
        assert(xe2::parse_semver("v0.18.0-rc.1").valid);
        assert(xe2::parse_semver("0.18.0").valid);

        const std::string bad_json = R"json({"tag_name":"v9.9.9;touch /tmp/x","name":"x"})json";
        const auto bad = xe2::updater::parse_release_json(bad_json);
        assert(!bad.valid);
        std::string ran_cmd;
        xe2::updater::Options opt;
        opt.current_version = "0.17.1";
        opt.fetch_fn = [&](const std::string&) { return bad_json; };
        opt.exec_fn = [&](const std::string& c) { ran_cmd = c; return 0; };
        std::ostringstream out, err;
        assert(xe2::updater::run_update(opt, out, err) == 1);
        assert(ran_cmd.empty());
    }

    std::printf("test_updater_cpu: ALL PASS\n");
    return 0;
}
