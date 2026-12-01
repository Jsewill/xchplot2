#pragma once

#include <memory>
#include <mutex>
#include <utility>

namespace group_grow {

// Readers retain a snapshot while a new connection or capability report replaces
// it. Ubuntu 22.04's libstdc++ lacks the C++20 atomic shared_ptr specialization.
template<class T>
class SharedSnapshot {
    mutable std::mutex mutex_;
    std::shared_ptr<T> value_;

public:
    SharedSnapshot() = default;
    explicit SharedSnapshot(std::shared_ptr<T> initial) : value_(std::move(initial)) {}

    std::shared_ptr<T> load() const
    {
        std::lock_guard lock(mutex_);
        return value_;
    }
    void store(std::shared_ptr<T> next)
    {
        std::lock_guard lock(mutex_);
        value_.swap(next);
    }
};

} // namespace group_grow
