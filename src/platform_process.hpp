// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Cross-platform env, paths, process spawn/exec and browser helpers (included by platform_compat.hpp).

#include "platform_compat.hpp"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <initializer_list>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

// ---- Cross-platform env, paths, process spawn/exec and browser helpers -------------------------------
// One getenv() call site keeps the raw_getenv_calls ratchet flat while Windows checks
// USERPROFILE/TEMP before HOME/TMP and POSIX uses HOME/XDG_RUNTIME_DIR.

inline const char* xe_env_first(std::initializer_list<const char*> names) {
    for (const char* name : names) {
        const char* v = std::getenv(name);
        if (v && v[0] != '\0') return v;
    }
    return nullptr;
}

inline std::string xe_user_home_dir() {
#if defined(_WIN32)
    if (const char* v = xe_env_first({"USERPROFILE", "HOME"})) return v;
#else
    if (const char* v = xe_env_first({"HOME"})) return v;
#endif
    return {};
}

inline std::string xe_runtime_base_dir() {
    if (const char* v = xe_env_first({"XDG_RUNTIME_DIR"})) return v;
#if defined(_WIN32)
    if (const char* v = xe_env_first({"TEMP", "TMP"})) return v;
    return ".";
#else
    if (const char* v = xe_env_first({"TMPDIR"})) return v;
    return "/tmp";
#endif
}

// Strict browser-URL allowlist: only http:// and https:// URLs with no control characters,
// whitespace, shell/protocol-handler punctuation or quotes reach ShellExecuteA / xdg-open.
inline bool xe_is_safe_http_url(std::string_view url) {
    size_t prefix = 0;
    if (url.starts_with("http://")) prefix = 7;
    else if (url.starts_with("https://")) prefix = 8;
    else return false;
    if (url.size() <= prefix) return false;
    const char first = url[prefix];
    if (first == '/' || first == '\\' || first == ':') return false;
    for (char ch : url) {
        const unsigned char c = static_cast<unsigned char>(ch);
        if (c <= 0x20u || c == 0x7Fu) return false;
        switch (ch) {
            case '"': case '\'': case '`': case '\\':
            case '<': case '>': case '|': case '^':
                return false;
            default:
                break;
        }
    }
    return true;
}

// Case-insensitive ASCII comparison helpers for Windows environment blocks.
inline char xe_ascii_lower_char(char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

inline int xe_ascii_icompare(std::string_view a, std::string_view b) noexcept {
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        const unsigned char ca = static_cast<unsigned char>(xe_ascii_lower_char(a[i]));
        const unsigned char cb = static_cast<unsigned char>(xe_ascii_lower_char(b[i]));
        if (ca != cb) return ca < cb ? -1 : 1;
    }
    if (a.size() != b.size()) return a.size() < b.size() ? -1 : 1;
    return 0;
}

inline bool xe_ascii_iequals(std::string_view a, std::string_view b) noexcept {
    return a.size() == b.size() && xe_ascii_icompare(a, b) == 0;
}

// Merge override variables over a base environment with case-insensitive key replacement,
// then serialize a sorted, null-terminated environment block for CreateProcessA.
inline std::string xe_win_merge_env_block(const std::vector<std::pair<std::string, std::string>>& base_env,
                                          const std::vector<std::pair<std::string, std::string>>& overrides,
                                          std::initializer_list<std::string_view> omit_keys = {}) {
    std::vector<std::pair<std::string, std::string>> vars;
    auto put = [&](const std::string& key, const std::string& value) {
        if (key.empty()) return;
        for (auto name : omit_keys) {
            if (xe_ascii_iequals(key, name)) return;
        }
        for (auto& e : vars) {
            if (xe_ascii_iequals(e.first, key)) { e.second = value; return; }
        }
        vars.emplace_back(key, value);
    };
    for (const auto& kv : base_env) put(kv.first, kv.second);
    for (const auto& kv : overrides) put(kv.first, kv.second);
    std::sort(vars.begin(), vars.end(), [](const auto& a, const auto& b) {
        const int c = xe_ascii_icompare(a.first, b.first);
        if (c != 0) return c < 0;
        return a.first < b.first;
    });
    std::string block;
    if (vars.empty()) block.push_back('\0');
    for (const auto& kv : vars) {
        block += kv.first;
        block.push_back('=');
        block += kv.second;
        block.push_back('\0');
    }
    block.push_back('\0');
    return block;
}

#if defined(_WIN32)

inline std::string xe_win_quote_arg(const std::string& a) {
    if (!a.empty() && a.find_first_of(" \t\n\v\"") == std::string::npos) return a;
    std::string out = "\"";
    for (size_t i = 0; i < a.size();) {
        size_t bs = 0;
        while (i < a.size() && a[i] == '\\') { ++bs; ++i; }
        if (i == a.size()) { out.append(bs * 2, '\\'); break; }
        if (a[i] == '"') {
            out.append(bs * 2 + 1, '\\');
            out.push_back('"');
            ++i;
        } else {
            out.append(bs, '\\');
            out.push_back(a[i++]);
        }
    }
    out.push_back('"');
    return out;
}

inline std::string xe_win_cmdline(const std::string& exe, const std::vector<std::string>& argv) {
    std::string line;
    if (argv.empty()) return xe_win_quote_arg(exe);
    for (size_t i = 0; i < argv.size(); ++i) {
        if (i) line.push_back(' ');
        line += xe_win_quote_arg(argv[i]);
    }
    return line;
}

inline std::string xe_win_build_env(const std::vector<std::pair<std::string, std::string>>& env_vars,
                                    std::initializer_list<std::string_view> omit_keys = {}) {
    std::vector<std::pair<std::string, std::string>> base;
    LPCH env = GetEnvironmentStringsA();
    if (env) {
        for (LPCH p = env; *p;) {
            const std::string s(p);
            const size_t eq = s.find('=', s[0] == '=' ? 1 : 0);
            if (eq != std::string::npos) base.emplace_back(s.substr(0, eq), s.substr(eq + 1));
            p += s.size() + 1;
        }
        FreeEnvironmentStringsA(env);
    }
    return xe_win_merge_env_block(base, env_vars, omit_keys);
}

#endif // _WIN32

// Spawn a child with stdin=/dev/null (NUL) and stdout+stderr on a pipe; POSIX child leads its own
// process group. Returns child pid or -1 with `error` set.
inline pid_t xe_spawn_captured(const std::string& path, const std::vector<std::string>& argv,
                               int& out_fd, std::string& error) {
    out_fd = -1;
#if defined(_WIN32)
    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;
    HANDLE rd = nullptr, wr = nullptr;
    if (!CreatePipe(&rd, &wr, &sa, 0)) {
        error = "CreatePipe failed: " + std::to_string(GetLastError());
        return -1;
    }
    SetHandleInformation(rd, HANDLE_FLAG_INHERIT, 0);
    HANDLE nul = CreateFileA("NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa,
                             OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    STARTUPINFOA si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = (nul != INVALID_HANDLE_VALUE) ? nul : nullptr;
    si.hStdOutput = wr;
    si.hStdError = wr;
    PROCESS_INFORMATION pi{};
    std::string cmdline = xe_win_cmdline(path, argv);
    std::vector<char> cmd(cmdline.begin(), cmdline.end());
    cmd.push_back('\0');
    const BOOL ok = CreateProcessA(path.c_str(), cmd.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW,
                                   nullptr, nullptr, &si, &pi);
    const DWORD create_err = ok ? 0 : GetLastError();
    CloseHandle(wr);
    if (nul != INVALID_HANDLE_VALUE && nul) CloseHandle(nul);
    if (!ok) {
        CloseHandle(rd);
        error = "CreateProcess failed: " + std::to_string(create_err);
        return -1;
    }
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    const int fd = _open_osfhandle(reinterpret_cast<intptr_t>(rd), _O_RDONLY | _O_BINARY);
    if (fd < 0) {
        CloseHandle(rd);
        error = "_open_osfhandle failed";
        return -1;
    }
    out_fd = fd;
    return static_cast<pid_t>(pi.dwProcessId);
#else
    std::vector<char*> cargv;
    cargv.reserve(argv.size() + 1);
    for (const auto& a : argv) cargv.push_back(const_cast<char*>(a.c_str()));
    cargv.push_back(nullptr);
    const int devnull = ::open("/dev/null", O_RDONLY | O_CLOEXEC);
    if (devnull < 0) {
        error = std::string("open /dev/null: ") + std::strerror(errno);
        return -1;
    }
    int fds[2];
    if (::pipe2(fds, O_CLOEXEC) != 0) {
        error = std::string("pipe2: ") + std::strerror(errno);
        ::close(devnull);
        return -1;
    }
    const pid_t pid = ::fork();
    if (pid < 0) {
        error = std::string("fork: ") + std::strerror(errno);
        ::close(devnull);
        ::close(fds[0]);
        ::close(fds[1]);
        return -1;
    }
    if (pid == 0) {
        ::setpgid(0, 0);
        sigset_t all;
        sigemptyset(&all);
        ::sigprocmask(SIG_SETMASK, &all, nullptr);
        ::signal(SIGPIPE, SIG_DFL);
        ::dup2(devnull, 0);
        ::dup2(fds[1], 1);
        ::dup2(fds[1], 2);
        ::execv(path.c_str(), cargv.data());
        static const char msg[] = "launcher: execv failed\n";
        const ssize_t ignored = ::write(2, msg, sizeof(msg) - 1);
        (void)ignored;
        ::_exit(127);
    }
    ::setpgid(pid, pid);
    ::close(devnull);
    ::close(fds[1]);
    out_fd = fds[0];
    return pid;
#endif
}

// Spawn a child with stdin=/dev/null (NUL), stdout+stderr captured on `out_fd`, and `env_vars`
// merged onto the child's environment without mutating the parent process. Exclusions
// apply to both the inherited environment and explicit overrides.
inline pid_t xe_spawn_captured_env(const std::string& path, const std::vector<std::string>& argv,
                                   const std::vector<std::pair<std::string, std::string>>& env_vars,
                                   int& out_fd, std::string& error, std::initializer_list<std::string_view> omit_keys = {}) {
    if (env_vars.empty() && omit_keys.size() == 0) return xe_spawn_captured(path, argv, out_fd, error);
    out_fd = -1;
#if defined(_WIN32)
    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;
    HANDLE rd = nullptr, wr = nullptr;
    if (!CreatePipe(&rd, &wr, &sa, 0)) {
        error = "CreatePipe failed: " + std::to_string(GetLastError());
        return -1;
    }
    SetHandleInformation(rd, HANDLE_FLAG_INHERIT, 0);
    HANDLE nul = CreateFileA("NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa,
                             OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    STARTUPINFOA si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = (nul != INVALID_HANDLE_VALUE) ? nul : nullptr;
    si.hStdOutput = wr;
    si.hStdError = wr;
    PROCESS_INFORMATION pi{};
    std::string cmdline = xe_win_cmdline(path, argv);
    std::vector<char> cmd(cmdline.begin(), cmdline.end());
    cmd.push_back('\0');
    std::string env_block = xe_win_build_env(env_vars, omit_keys);
    const BOOL ok = CreateProcessA(path.c_str(), cmd.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW,
                                   env_block.empty() ? nullptr : &env_block[0], nullptr, &si, &pi);
    const DWORD create_err = ok ? 0 : GetLastError();
    CloseHandle(wr);
    if (nul != INVALID_HANDLE_VALUE && nul) CloseHandle(nul);
    if (!ok) {
        CloseHandle(rd);
        error = "CreateProcess failed: " + std::to_string(create_err);
        return -1;
    }
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    const int fd = _open_osfhandle(reinterpret_cast<intptr_t>(rd), _O_RDONLY | _O_BINARY);
    if (fd < 0) {
        CloseHandle(rd);
        error = "_open_osfhandle failed";
        return -1;
    }
    out_fd = fd;
    return static_cast<pid_t>(pi.dwProcessId);
#else
    std::vector<char*> cargv;
    cargv.reserve(argv.size() + 1);
    for (const auto& a : argv) cargv.push_back(const_cast<char*>(a.c_str()));
    cargv.push_back(nullptr);

    // Prepare child envp before fork() so the child calls only async-signal-safe execve().
    auto omitted = [&](std::string_view key) {
        return std::find(omit_keys.begin(), omit_keys.end(), key) != omit_keys.end();
    };
    std::vector<std::string> env_storage;
    if (environ) {
        for (char** ep = environ; *ep != nullptr; ++ep) {
            const std::string_view entry(*ep);
            const size_t eq = entry.find('=');
            const std::string_view key = (eq == std::string_view::npos) ? entry : entry.substr(0, eq);
            if (omitted(key)) continue;
            bool overridden = false;
            for (const auto& kv : env_vars) {
                if (kv.first == key) { overridden = true; break; }
            }
            if (!overridden) env_storage.emplace_back(*ep);
        }
    }
    for (const auto& kv : env_vars) {
        if (omitted(kv.first)) continue;
        env_storage.push_back(kv.first + "=" + kv.second);
    }
    std::vector<char*> cenvp;
    cenvp.reserve(env_storage.size() + 1);
    for (auto& s : env_storage) cenvp.push_back(const_cast<char*>(s.c_str()));
    cenvp.push_back(nullptr);

    const int devnull = ::open("/dev/null", O_RDONLY | O_CLOEXEC);
    if (devnull < 0) {
        error = std::string("open /dev/null: ") + std::strerror(errno);
        return -1;
    }
    int fds[2];
    if (::pipe2(fds, O_CLOEXEC) != 0) {
        error = std::string("pipe2: ") + std::strerror(errno);
        ::close(devnull);
        return -1;
    }
    const pid_t pid = ::fork();
    if (pid < 0) {
        error = std::string("fork: ") + std::strerror(errno);
        ::close(devnull);
        ::close(fds[0]);
        ::close(fds[1]);
        return -1;
    }
    if (pid == 0) {
        ::setpgid(0, 0);
        sigset_t all;
        sigemptyset(&all);
        ::sigprocmask(SIG_SETMASK, &all, nullptr);
        ::signal(SIGPIPE, SIG_DFL);
        ::dup2(devnull, 0);
        ::dup2(fds[1], 1);
        ::dup2(fds[1], 2);
        ::execve(path.c_str(), cargv.data(), cenvp.data());
        static const char msg[] = "router: execve failed\n";
        const ssize_t ignored = ::write(2, msg, sizeof(msg) - 1);
        (void)ignored;
        ::_exit(127);
    }
    ::setpgid(pid, pid);
    ::close(devnull);
    ::close(fds[1]);
    out_fd = fds[0];
    return pid;
#endif
}

// Spawn a detached child (new session / no window) with stdin=/dev/null and stdout+stderr written to
// `log_path` (truncated on both platforms), applying `env_vars` only to the child. Returns child pid
// or -1 with `error` set.
inline pid_t xe_spawn_detached(const std::string& exe, const std::vector<std::string>& argv,
                               const std::string& log_path,
                               const std::vector<std::pair<std::string, std::string>>& env_vars,
                               std::string& error) {
#if defined(_WIN32)
    (void)exe;
    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;
    HANDLE log_h = CreateFileA(log_path.c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa,
                               CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (log_h == INVALID_HANDLE_VALUE) {
        error = "CreateFile log failed: " + std::to_string(GetLastError());
        return -1;
    }
    HANDLE nul = CreateFileA("NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa,
                             OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    STARTUPINFOA si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = (nul != INVALID_HANDLE_VALUE) ? nul : nullptr;
    si.hStdOutput = log_h;
    si.hStdError = log_h;
    PROCESS_INFORMATION pi{};
    const std::string executable = argv.empty() ? exe : argv[0];
    std::string cmdline = xe_win_cmdline(executable, argv);
    std::vector<char> cmd(cmdline.begin(), cmdline.end());
    cmd.push_back('\0');
    std::string env_block = env_vars.empty() ? std::string() : xe_win_build_env(env_vars);
    const BOOL ok = CreateProcessA(executable.c_str(), cmd.data(), nullptr, nullptr, TRUE,
                                   DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP,
                                   env_block.empty() ? nullptr : &env_block[0], nullptr, &si, &pi);
    const DWORD create_err = ok ? 0 : GetLastError();
    CloseHandle(log_h);
    if (nul != INVALID_HANDLE_VALUE && nul) CloseHandle(nul);
    if (!ok) {
        error = "CreateProcess failed: " + std::to_string(create_err);
        return -1;
    }
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return static_cast<pid_t>(pi.dwProcessId);
#else
    std::vector<char*> cargv;
    cargv.reserve(argv.size() + 1);
    for (const auto& a : argv) cargv.push_back(const_cast<char*>(a.c_str()));
    cargv.push_back(nullptr);
    const pid_t child = ::fork();
    if (child < 0) {
        error = std::string("fork: ") + std::strerror(errno);
        return -1;
    }
    if (child == 0) {
        ::setsid();
        int devnull = ::open("/dev/null", O_RDONLY);
        if (devnull >= 0) {
            ::dup2(devnull, STDIN_FILENO);
            if (devnull > 2) ::close(devnull);
        }
        int logfd = ::open(log_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
        if (logfd >= 0) {
            ::dup2(logfd, STDOUT_FILENO);
            ::dup2(logfd, STDERR_FILENO);
            if (logfd > 2) ::close(logfd);
        }
        for (const auto& kv : env_vars) ::setenv(kv.first.c_str(), kv.second.c_str(), 1);
        ::execv(exe.c_str(), cargv.data());
        ::_exit(127);
    }
    return child;
#endif
}

// Replace the current process with argv (POSIX execvp). Returns -1 with errno set on POSIX failure.
// Windows cannot exec in place: it spawns argv with inherited console handles, waits, and returns a
// non-negative exit code (NTSTATUS crash codes are normalized to stay >= 0), or -1 with errno set if
// the process could not be started.
inline int xe_exec_interactive(const std::vector<std::string>& argv) {
    if (argv.empty()) {
        errno = EINVAL;
        return -1;
    }
#if defined(_WIN32)
    std::string cmdline = xe_win_cmdline(argv[0], argv);
    std::vector<char> cmd(cmdline.begin(), cmdline.end());
    cmd.push_back('\0');
    STARTUPINFOA si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    if (!CreateProcessA(nullptr, cmd.data(), nullptr, nullptr, TRUE, 0, nullptr, nullptr, &si, &pi)) {
        const DWORD err = GetLastError();
        if (err == ERROR_FILE_NOT_FOUND || err == ERROR_PATH_NOT_FOUND) errno = ENOENT;
        else if (err == ERROR_ACCESS_DENIED) errno = EACCES;
        else errno = EINVAL;
        return -1;
    }
    const DWORD waited = WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD code = 0;
    const BOOL got_code = GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    if (waited != WAIT_OBJECT_0 || !got_code) {
        errno = EIO;
        return -1;
    }
    if (code >= 0x80000000u) {
        const int normalized = static_cast<int>(code & 0x7FFFFFFFu);
        return normalized != 0 ? normalized : 1;
    }
    return static_cast<int>(code);
#else
    std::vector<char*> cargv;
    cargv.reserve(argv.size() + 1);
    for (const auto& a : argv) cargv.push_back(const_cast<char*>(a.c_str()));
    cargv.push_back(nullptr);
    ::execvp(cargv[0], cargv.data());
    return -1;
#endif
}

// Kill a child process (and its process group on POSIX); force uses SIGKILL / TerminateProcess.
inline int xe_kill_child_tree(pid_t pid, bool force) {
    if (pid <= 0) {
        errno = ESRCH;
        return -1;
    }
#if defined(_WIN32)
    HANDLE h = OpenProcess(PROCESS_TERMINATE, FALSE, static_cast<DWORD>(pid));
    if (!h) {
        errno = ESRCH;
        return -1;
    }
    const BOOL ok = TerminateProcess(h, force ? 1 : 0);
    CloseHandle(h);
    if (!ok) {
        errno = EPERM;
        return -1;
    }
    return 0;
#else
    return ::kill(-pid, force ? SIGKILL : SIGTERM);
#endif
}

// Open a URL in the platform default browser without a shell string.
inline bool xe_open_url(const std::string& url) {
    if (!xe_is_safe_http_url(url)) return false;
#if defined(_WIN32)
    const HINSTANCE r = ShellExecuteA(nullptr, "open", url.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
    return reinterpret_cast<intptr_t>(r) > 32;
#else
    return false;
#endif
}
