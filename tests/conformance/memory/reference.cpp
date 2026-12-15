#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <chrono>
#include <cstdio>
#include <future>
#include <mutex>
#include <stdexcept>
#include <system_error>

namespace {

constexpr SIZE_T page = 64 * 1024;

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void checked(bool ok, const char* operation) {
    if (!ok) {
        const auto error = GetLastError();
        throw std::system_error(static_cast<int>(error), std::system_category(), operation);
    }
}

class Section {
public:
    explicit Section(DWORD size)
        : handle_(CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0, size, nullptr)) {
        checked(handle_ != nullptr, "CreateFileMappingW");
    }

    ~Section() { CloseHandle(handle_); }
    Section(const Section&) = delete;
    Section& operator=(const Section&) = delete;

    HANDLE handle() const { return handle_; }

private:
    HANDLE handle_;
};

class View {
public:
    View()
        : address_(VirtualAlloc2(GetCurrentProcess(), nullptr, page, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                                 PAGE_NOACCESS, nullptr, 0)) {
        checked(address_ != nullptr, "VirtualAlloc2 placeholder");
    }

    ~View() {
        if (mapped_) {
            UnmapViewOfFile2(GetCurrentProcess(), address_, MEM_PRESERVE_PLACEHOLDER);
        }
        VirtualFree(address_, 0, MEM_RELEASE);
    }

    View(const View&) = delete;
    View& operator=(const View&) = delete;

    bool try_map(const Section& section, ULONG64 offset) {
        require(!mapped_, "a placeholder must be empty before installation");
        void* result = MapViewOfFile3(section.handle(), GetCurrentProcess(), address_, offset, page,
                                      MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE, nullptr, 0);
        if (result == nullptr) {
            return false;
        }
        mapped_ = true;
        require(result == address_, "mapped view unexpectedly moved");
        return true;
    }

    void map(const Section& section, ULONG64 offset) {
        checked(try_map(section, offset), "MapViewOfFile3");
    }

    void unmap() {
        require(mapped_, "expected a mapped view before unmapping");
        checked(UnmapViewOfFile2(GetCurrentProcess(), address_, MEM_PRESERVE_PLACEHOLDER) != 0,
                "UnmapViewOfFile2 preserving placeholder");
        mapped_ = false;
    }

    MEMORY_BASIC_INFORMATION query() const {
        MEMORY_BASIC_INFORMATION info{};
        checked(VirtualQuery(address_, &info, sizeof(info)) == sizeof(info), "VirtualQuery");
        require(info.BaseAddress == address_, "VirtualQuery returned unexpected base");
        return info;
    }

    DWORD protect(DWORD protection) {
        DWORD previous = 0;
        checked(VirtualProtect(address_, page, protection, &previous) != 0, "VirtualProtect");
        return previous;
    }

    bool try_read(unsigned char& value) const {
        SIZE_T read = 0;
        return ReadProcessMemory(GetCurrentProcess(), address_, &value, sizeof(value), &read) != 0
            && read == sizeof(value);
    }

    unsigned char read() const {
        unsigned char value = 0;
        checked(try_read(value), "ReadProcessMemory");
        return value;
    }

    void write(unsigned char value) {
        require(query().Protect == PAGE_READWRITE, "expected writable view");
        *static_cast<unsigned char*>(address_) = value;
    }

private:
    void* address_;
    bool mapped_ = false;
};

void aliasing_and_remap() {
    Section backing(2 * page);
    View first;
    View alias;
    first.map(backing, 0);
    alias.map(backing, 0);
    first.write(11);
    require(alias.read() == 11, "alias did not observe original write");
    alias.write(22);
    require(first.read() == 22, "original did not observe alias write");

    alias.unmap();
    alias.map(backing, page);
    alias.write(33);
    require(first.read() == 22, "different section offset still aliases original");
    alias.unmap();
    alias.map(backing, 0);
    require(alias.read() == 22, "remap lost backing contents");
}

void view_protection() {
    Section backing(page);
    View first;
    View alias;
    first.map(backing, 0);
    alias.map(backing, 0);
    require(first.protect(PAGE_READONLY) == PAGE_READWRITE, "unexpected previous protection");
    require(first.query().Protect == PAGE_READONLY, "read-only setting was not retained");
    require(alias.query().Protect == PAGE_READWRITE, "protection changed on another view");
    alias.write(44);
    require(first.read() == 44, "read-only view lost alias coherence");

    first.unmap();
    first.map(backing, 0);
    require(first.query().Protect == PAGE_READWRITE, "a recreated view did not use requested protection");
    require(first.read() == 44, "recreating a view changed data in the section");
}

void concurrent_remap() {
    using namespace std::chrono_literals;
    Section backing(2 * page);
    View changing;
    View next;
    changing.map(backing, 0);
    changing.write(55);
    next.map(backing, page);
    next.write(66);

    std::mutex access;
    std::promise<bool> attempt;
    auto reached_gap = attempt.get_future();
    std::future<unsigned char> reader;
    {
        std::lock_guard writer(access);
        changing.unmap();
        require(changing.query().State == MEM_RESERVE, "placeholder was not reserved during remap");
        unsigned char ignored = 0;
        require(!changing.try_read(ignored), "read without guard unexpectedly succeeded in the gap");
        reader = std::async(std::launch::async, [&] {
            std::unique_lock lock(access, std::try_to_lock);
            attempt.set_value(!lock.owns_lock());
            if (!lock.owns_lock()) {
                lock.lock();
            }
            return changing.read();
        });
        require(reached_gap.wait_for(5s) == std::future_status::ready, "reader did not reach the remap gap");
        require(reached_gap.get(), "guard allowed the reader to enter the gap");
        changing.map(backing, page);
    }
    require(reader.get() == 66, "guarded reader did not observe the new mapping");
}

void failed_install_leaves_placeholder() {
    Section backing(page);
    View changing;
    changing.map(backing, 0);
    changing.write(77);

    changing.unmap();
    require(!changing.try_map(backing, page), "Windows accepted a view beyond the section");
    require(changing.query().State == MEM_RESERVE, "failed installation implicitly restored the old view");
    unsigned char ignored = 0;
    require(!changing.try_read(ignored), "mapping is unexpectedly readable after failed installation");

    changing.map(backing, 0);
    require(changing.read() == 77, "explicit restoration lost backing contents");
}

void rollback_restores_distinct_protections() {
    Section backing(3 * page);
    View first;
    View second;
    View witness;
    first.map(backing, 0);
    second.map(backing, page);
    witness.map(backing, page);
    first.write(91);
    second.write(92);
    first.protect(PAGE_READONLY);
    second.protect(PAGE_NOACCESS);
    require(first.query().Protect == PAGE_READONLY, "first view did not start read-only");
    require(second.query().Protect == PAGE_NOACCESS, "second view did not start inaccessible");

    first.unmap();
    second.unmap();
    first.map(backing, 2 * page);
    first.write(93);
    require(!second.try_map(backing, 3 * page), "injected install unexpectedly succeeded");
    require(second.query().State == MEM_RESERVE, "failed install lost its placeholder");

    first.unmap();
    first.map(backing, 0);
    second.map(backing, page);
    require(first.protect(PAGE_READONLY) == PAGE_READWRITE, "restored first view was not newly writable");
    require(second.protect(PAGE_NOACCESS) == PAGE_READWRITE, "restored second view was not newly writable");
    require(first.query().Protect == PAGE_READONLY, "rollback did not restore first protection");
    require(second.query().Protect == PAGE_NOACCESS, "rollback did not restore second protection");
    require(first.read() == 91, "rollback lost first backing byte");
    unsigned char ignored = 0;
    require(!second.try_read(ignored), "restored no-access view was readable");
    require(witness.query().Protect == PAGE_READWRITE, "rollback changed a separate alias's protection");
    require(witness.read() == 92, "rollback lost second backing byte");
}

} // namespace

int main() {
    int failures = 0;
    const struct { const char* name; void (*test)(); } tests[] = {
        {"aliasing_and_remap", aliasing_and_remap},
        {"view_protection", view_protection},
        {"concurrent_remap", concurrent_remap},
        {"failed_install_leaves_placeholder", failed_install_leaves_placeholder},
        {"rollback_restores_distinct_protections", rollback_restores_distinct_protections},
    };
    for (const auto& test : tests) {
        try {
            test.test();
            std::printf("PASS %s\n", test.name);
        } catch (const std::exception& error) {
            std::fprintf(stderr, "FAIL %s: %s\n", test.name, error.what());
            ++failures;
        }
    }
    return failures == 0 ? 0 : 1;
}
