#pragma once

#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <vector>

namespace pos2gpu {

// A single producer and a FIFO writer share the admitted output slots. The
// writer acknowledges a plot after its last read, including a failed write.
class BatchOutputSlots {
public:
    class Stopped : public std::runtime_error {
    public:
        Stopped() : std::runtime_error("batch output consumer stopped") {}
    };

    BatchOutputSlots(std::size_t count, bool reuse_idle)
        : last_push_(count), reuse_idle_(reuse_idle)
    {
        if (!count) throw std::invalid_argument("batch output requires at least one slot");
    }

    // An automatic pool prefers the lowest idle slot before growing its
    // allocation. Fixed rings wait for the next slot in rotation.
    int acquire() {
        auto first = last_push_.begin();
        auto end = last_push_.end();
        if (!reuse_idle_) {
            first += pushed_ % last_push_.size();
            end = first + 1;
        }
        auto slot = end;
        std::unique_lock lock(mutex_);
        ready_.wait(lock, [&] {
            slot = std::find_if(first, end, [&](std::size_t push) { return push <= consumed_; });
            return stopped_ || slot != end;
        });
        if (stopped_) throw Stopped{};
        return static_cast<int>(slot - last_push_.begin());
    }

    // A busy automatic ring may need another allocation. If the
    // allocator declines it, every lower slot is already allocated and the
    // same member can wait for one of them.
    template<class TryGrow>
    int acquire(TryGrow try_grow) {
        int const slot = acquire();
        if (!reuse_idle_ || !slot || last_push_[slot] || try_grow(slot)) return slot;
        last_push_.resize(static_cast<std::size_t>(slot));
        return acquire();
    }

    // Producer only. A failed generation or a closed queue never transfers
    // ownership, so the same slot can be chosen again without an acknowledgment.
    void pushed(int slot) { last_push_[slot] = ++pushed_; }

    void signal_consumed() {
        { std::lock_guard lock(mutex_); ++consumed_; }
        ready_.notify_one();
    }

    void abort() {
        { std::lock_guard lock(mutex_); stopped_ = true; }
        ready_.notify_one();
    }

private:
    std::vector<std::size_t> last_push_;
    bool reuse_idle_;
    std::size_t pushed_ = 0;
    std::mutex mutex_;
    std::condition_variable ready_;
    std::size_t consumed_ = 0;
    bool stopped_ = false;
};

// After a failed writer has joined, the closed channel can still hold
// claimed plots. The producer can also have one blocked on a slot or push.
// Only count these when continuing with the unclaimed suffix. A stop on
// first error, like cancellation, leaves unattempted publications unfinished.
template<class Item, class Channel, class Fail>
void fail_abandoned_batch_outputs(Channel& channel, std::optional<std::size_t> unqueued,
                                  bool continue_on_error, bool cancelled, Fail fail)
{
    if (!continue_on_error || cancelled) return;
    Item item;
    while (channel.pop(item)) fail(item.index);
    if (unqueued) fail(*unqueued);
}

} // namespace pos2gpu
