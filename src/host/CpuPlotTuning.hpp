// Learn CPU table placement from successive real members with the same grant.
#pragma once

#include "host/CpuPlotMemory.hpp"
#include "host/NumaTopology.hpp"
#include "host/PlotRuntimeOptions.hpp"
#include <array>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <list>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <type_traits>
#ifdef __linux__
#include <sys/mman.h>
#include <sys/prctl.h>
#include <unistd.h>
#endif

namespace pos2gpu::cpu {

struct Placement {
    bool physical = false, small_pages = false;
    bool operator==(Placement const&) const = default;
};

// Sample in forward and reverse order. Recheck the baseline after a loss
// and defer that candidate so a short job avoids consecutive slow members.
class PlacementTrials {
public:
    using Clock = std::chrono::steady_clock;
    PlacementTrials(bool physical, bool small_pages)
    {
        if (physical) choices_[count_++].placement = {true, false};
        if (small_pages) choices_[count_++].placement = {false, true};
        if (physical && small_pages) choices_[count_++].placement = {true, true};
    }

    unsigned sequence() const { return completed_; }
    Placement next() const { return choices_[refresh_ ? 0 : index()].placement; }
    void observe(unsigned sequence, Clock::duration elapsed)
    {
        // Several workers with the same grant can start the same trial.
        if (sequence != completed_ || count_ == 1) return;
        ++completed_;
        if (refresh_) { reference_ = elapsed; refresh_ = false; return; }
        auto const i = index();
        auto& choice = choices_[i];
        if (step_ < count_) {
            choice.first = elapsed;
            if (i == 0) reference_ = elapsed;
            else choice.deferred = elapsed >= reference_;
        } else choice.second = elapsed;
        ++step_;
        while (step_ >= count_ && step_ < 2 * count_ - 1 && choices_[index()].deferred) ++step_;
        // The last reverse sample is already a fresh baseline.
        refresh_ = choice.deferred && step_ < 2 * count_ - 1;
        if (step_ == 2 * count_) finish_round();
    }

private:
    unsigned index() const { return step_ < count_ ? step_ : 2 * count_ - step_ - 1; }
    void finish_round()
    {
        unsigned best = 0;
        for (unsigned i = 1; i < count_; ++i)
            if (!choices_[i].deferred && choices_[i].first < choices_[best].first &&
                choices_[i].second < choices_[best].second) best = i;
        // A longer run can revisit a first loss against the confirmed winner.
        // Require two wins again. A failed pin has no timing to reconsider.
        std::array<Choice, 4> next{};
        next[0].placement = choices_[best].placement;
        unsigned n = 1;
        if (!retry_) for (unsigned i = 1; i < count_; ++i)
            if (choices_[i].deferred && choices_[i].first != Clock::duration::max())
                next[n++].placement = choices_[i].placement;
        choices_ = next;
        count_ = n; step_ = 0; retry_ = true;
    }
    struct Choice {
        Placement placement;
        Clock::duration first{}, second{};
        bool deferred = false;
    };
    std::array<Choice, 4> choices_{};
    Clock::duration reference_{};
    unsigned count_ = 1, step_ = 0, completed_ = 0;
    bool refresh_ = false, retry_ = false;
};

inline bool automatic_table_huge_pages()
{
#if defined(__linux__) && defined(MADV_NOHUGEPAGE) && defined(PR_GET_THP_DISABLE)
    // The measured Linux case allocates THPs for ordinary anonymous memory.
    // A process that already disabled THP needs no allocation trial.
    auto const page = ::sysconf(_SC_PAGESIZE);
    std::string modes;
    return page > 0 && uint64_t(page) <= table_page_bound && ::prctl(PR_GET_THP_DISABLE, 0L, 0L, 0L, 0L) == 0 &&
        std::getline(std::ifstream("/sys/kernel/mm/transparent_hugepage/enabled"), modes) &&
        modes.find("[always]") != modes.npos;
#else
    return false;
#endif
}

class ScopedPlotPlacement {
    using Clock = PlacementTrials::Clock;
    struct Scope {
        unsigned k, strength, lanes;
        bool small_pages;
        std::vector<int> allowed, physical;
        bool operator==(Scope const&) const = default;
    };
    struct Profile {
        explicit Profile(Scope s) : scope(std::move(s)), trials(!scope.physical.empty(), scope.small_pages) {}
        Scope scope;
        PlacementTrials trials;
        std::mutex mutex;
    };
    static std::shared_ptr<Profile> profile(Scope scope)
    {
        // Network generation requests can arrive on a new thread for every
        // member. Retain recent settings across them, including the NUMA mask.
        static std::mutex mutex;
        static std::list<std::shared_ptr<Profile>> recent;
        std::lock_guard lock(mutex);
        auto const it = std::find_if(recent.begin(), recent.end(), [&](auto const& p) { return p->scope == scope; });
        if (it != recent.end()) recent.splice(recent.begin(), recent, it);
        else {
            recent.push_front(std::make_shared<Profile>(std::move(scope)));
            if (recent.size() > 16) recent.pop_back();
        }
        return recent.front();
    }

    std::shared_ptr<Profile> profile_;
    unsigned sequence_ = 0;
    Placement requested_;
    std::optional<ScopedThreadAffinity> affinity_;
    Clock::time_point started_;
    unsigned strength_;
public:
    Layout layout;
    ScopedPlotPlacement(unsigned k, unsigned strength, unsigned grant, uint64_t ram_bytes, bool fixed_threads)
        : strength_(strength), layout(k, grant)
    {
        uint64_t peak = layout.peak_bytes(strength);
        auto const capacity = available_cpu_threads();
        if (capacity && capacity < layout.lanes) {
            layout = Layout(k, capacity);
            peak = std::max(peak, layout.peak_bytes(strength));
        }
        if (peak > ram_bytes)
            throw std::length_error("CPU plotting exceeds the available RAM grant");
        auto allowed = current_thread_cpus();
        auto physical = layout.lanes > 1 ? physical_core_cpus(allowed) : std::vector<int>{};
        unsigned const width = std::min(layout.lanes, unsigned(physical.size()));
        if (physical == allowed || (fixed_threads && width < layout.lanes) ||
            (width && Layout(k, width).peak_bytes(strength) > ram_bytes)) physical.clear();
        bool const small = automatic_table_huge_pages();
        if (!physical.empty() || small) {
            profile_ = profile({k, strength, layout.lanes, small, std::move(allowed), std::move(physical)});
            {
                std::lock_guard lock(profile_->mutex);
                sequence_ = profile_->trials.sequence();
                requested_ = profile_->trials.next();
            }
            if (requested_.physical) {
                affinity_.emplace();
                if (pin_thread_to_cpus(profile_->scope.physical) && current_thread_cpus() == profile_->scope.physical)
                    layout = Layout(k, width);
                else affinity_.reset();
            }
            layout.small_pages = requested_.small_pages;
        }
        started_ = Clock::now();
    }
    void finish() const
    {
        auto const elapsed = Clock::now() - started_;
        if (profile_) {
            std::lock_guard lock(profile_->mutex);
            bool const applied = requested_ == Placement{affinity_.has_value(), layout.small_pages};
            profile_->trials.observe(sequence_, applied ? elapsed : Clock::duration::max());
        }
        if (plot_runtime_options().phase_timing)
            std::fprintf(stderr, "[cpu-tables] k=%u strength=%u lanes=%u affinity=%s table_pages=%s generation_ms=%.3f\n",
                layout.k, strength_, layout.lanes, affinity_ ? "physical" : "inherited", layout.small_pages ? "small" : "system",
                std::chrono::duration<double, std::milli>(elapsed).count());
    }
};

template<class T> struct TableRowDelete {
    size_t bytes = 0;
    void operator()(T* rows) const noexcept
    {
#ifdef __linux__
        if (bytes) { ::munmap(rows, bytes); return; }
#endif
        delete[] rows;
    }
};

template<class T> std::unique_ptr<T[], TableRowDelete<T>> table_rows(size_t count, bool& small_pages)
{
    static_assert(std::is_trivial_v<T>);
#if defined(__linux__) && defined(MADV_NOHUGEPAGE)
    if (small_pages) {
        if (count > SIZE_MAX / sizeof(T)) throw std::bad_array_new_length();
        size_t const bytes = count * sizeof(T);
        // A private mapping keeps the advice out of allocator arenas and
        // neighboring objects. Table rows remain first-touched by their lanes.
        void* region = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (region != MAP_FAILED) {
            if (::madvise(region, bytes, MADV_NOHUGEPAGE) == 0)
                return {::new (region) T[count], TableRowDelete<T>{bytes}};
            ::munmap(region, bytes);
        }
        small_pages = false;
    }
#else
    small_pages = false;
#endif
    return {new T[count], TableRowDelete<T>{}};
}

} // namespace pos2gpu::cpu
