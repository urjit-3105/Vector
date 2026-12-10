#pragma once

#include <iostream>
#include <string>
#include <vector>
#include <functional>
#include <cmath>
#include <exception>
#include <stdexcept>

namespace hnsw::test {

struct TestCase {
    std::string name;
    std::function<void()> func;
};

inline std::vector<TestCase>& get_registry() {
    static std::vector<TestCase> registry;
    return registry;
}

inline bool register_test(std::string name, std::function<void()> func) {
    get_registry().push_back({std::move(name), std::move(func)});
    return true;
}

#define TEST_CASE(name) \
    void name(); \
    static const bool registered_##name = ::hnsw::test::register_test(#name, name); \
    void name()

#define ASSERT_TRUE(cond) \
    do { \
        if (!(cond)) { \
            std::cerr << "Assertion failed at " << __FILE__ << ":" << __LINE__ \
                      << ": " #cond " is false\n"; \
            throw std::runtime_error("Assertion failed: " #cond); \
        } \
    } while (0)

#define ASSERT_FALSE(cond) \
    do { \
        if (cond) { \
            std::cerr << "Assertion failed at " << __FILE__ << ":" << __LINE__ \
                      << ": " #cond " is true\n"; \
            throw std::runtime_error("Assertion failed: NOT " #cond); \
        } \
    } while (0)

#define ASSERT_EQ(a, b) \
    do { \
        if (!((a) == (b))) { \
            std::cerr << "Assertion failed at " << __FILE__ << ":" << __LINE__ \
                      << ": " #a " == " #b " (" << (a) << " != " << (b) << ")\n"; \
            throw std::runtime_error("Assertion failed: " #a " == " #b); \
        } \
    } while (0)

#define ASSERT_NEAR(a, b, tol) \
    do { \
        const auto diff = std::abs((a) - (b)); \
        if (diff > (tol)) { \
            std::cerr << "Assertion failed at " << __FILE__ << ":" << __LINE__ \
                      << ": |" #a " - " #b "| <= " #tol " (|" \
                      << (a) << " - " << (b) << "| = " << diff << " > " << (tol) << ")\n"; \
            throw std::runtime_error("Assertion failed: near equality"); \
        } \
    } while (0)

#define ASSERT_THROW(expr, ExceptionType) \
    do { \
        bool caught = false; \
        try { \
            (void)(expr); \
        } catch (const ExceptionType&) { \
            caught = true; \
        } catch (...) {} \
        if (!caught) { \
            std::cerr << "Assertion failed at " << __FILE__ << ":" << __LINE__ \
                      << ": " #expr " did not throw " #ExceptionType "\n"; \
            throw std::runtime_error("Assertion failed: expected exception not thrown"); \
        } \
    } while (0)

inline int run_all_tests() {
    int passed = 0;
    int failed = 0;
    const auto& tests = get_registry();

    std::cout << "========================================\n";
    std::cout << "Running " << tests.size() << " test cases\n";
    std::cout << "========================================\n";

    for (const auto& test : tests) {
        std::cout << "[ RUN      ] " << test.name << "\n";
        try {
            test.func();
            std::cout << "[       OK ] " << test.name << "\n";
            passed++;
        } catch (const std::exception& e) {
            std::cerr << "[  FAILED  ] " << test.name << " (" << e.what() << ")\n";
            failed++;
        } catch (...) {
            std::cerr << "[  FAILED  ] " << test.name << " (unknown exception)\n";
            failed++;
        }
    }

    std::cout << "========================================\n";
    std::cout << "Test Summary: " << passed << " passed, " << failed << " failed\n";
    std::cout << "========================================\n";

    return (failed == 0) ? 0 : 1;
}

} // namespace hnsw::test
