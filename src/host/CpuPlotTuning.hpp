// Learn CPU table placement from successive real members with the same grant.
#pragma once

#include "host/CpuPlotMemory.hpp"
#include "host/NumaTopology.hpp"
#include "host/PlotRuntimeOptions.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <list>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <sstream>
#include <type_traits>
#ifdef __linux__
#include <sys/mman.h>
#include <sys/prctl.h>
#include <unistd.h>
#endif

namespace pos2gpu::cpu {

struct Placement {
    bool physical = false;
    TablePages pages = TablePages::system;
    bool operator==(Placement const&) const = default;
};

// Compare each challenger with the fastest confirmed placement in both
// orders. A first loss returns to the winner on the very next member.
class PlacementTrials {
public:
    using Clock = std::chrono::steady_clock;
    PlacementTrials(bool physical, TablePages advice) : physical_(physical), advice_(advice)
    {
        if (advice == TablePages::prefer_large) best_.pages = advice;
        start_pass();
    }

    unsigned sequence() const { return completed_; }
    Placement next() const
    {
        return phase_ == Phase::trial || phase_ == Phase::repeat ? trials_[index_] : best_;
    }

    void observe(unsigned sequence, Clock::duration elapsed)
    {
        // Several workers with the same grant can start the same trial.
        if (sequence != completed_ || !count_) return;
        ++completed_;
        if (index_ == count_) {
            observe_winner(elapsed);
            return;
        }
        if (hold_) { --hold_; return; }
        switch (phase_) {
        case Phase::baseline:
            reference_ = elapsed;
            phase_ = Phase::trial;
            return;
        case Phase::trial:
            if (elapsed < reference_) { phase_ = Phase::repeat; return; }
            // A failed pin or mapping has no timing to reconsider.
            if (index_ < first_pass_ && elapsed != Clock::duration::max())
                trials_[count_++] = trials_[index_];
            break;
        case Phase::repeat:
            reference_ = elapsed;
            phase_ = Phase::confirm;
            return;
        case Phase::confirm:
            if (reference_ < elapsed) best_ = trials_[index_];
            break;
        }

        phase_ = Phase::baseline;
        ++index_;
        // Try the alternative page policy on the winning CPU mask first.
        if (index_ == 1 && first_pass_ == 3 && best_.physical != trials_[1].physical)
            std::swap(trials_[1], trials_[2]);
        // Give short jobs the benefit of the winner. A long job can retry
        // first losses once, after as many members as the initial pass took.
        if (index_ == first_pass_ && index_ < count_) hold_ = completed_ - pass_start_;
    }

private:
    void start_pass()
    {
        // Keep the last winner as the baseline. Preserve the sequence so
        // late members from a previous pass cannot count as fresh samples.
        pass_start_ = completed_;
        index_ = count_ = 0;
        if (physical_) trials_[count_++] = {!best_.physical, best_.pages};
        if (advice_ != TablePages::system) {
            const auto other = best_.pages == TablePages::system ? advice_ : TablePages::system;
            trials_[count_++] = {best_.physical, other};
            if (physical_) trials_[count_++] = {!best_.physical, other};
        }
        first_pass_ = count_;
        steady_ = {};
        samples_ = 0;
    }

    void observe_winner(Clock::duration elapsed)
    {
        // The selected affinity or page mapping may no longer be available.
        if (elapsed == Clock::duration::max()) {
            best_ = {};
            start_pass();
            return;
        }
        recent_[samples_++] = elapsed;
        if (samples_ != recent_.size()) return;
        samples_ = 0;
        std::sort(recent_.begin(), recent_.end());
        const auto median = recent_[3] + (recent_[4] - recent_[3]) / 2;
        // Recheck under a substantially different load. Compare whole
        // windows so a slow first allocation or one interrupt cannot do it.
        if (steady_ == Clock::duration{}) steady_ = median;
        const auto smaller = std::min(median, steady_);
        if (std::max(median, steady_) - smaller > smaller / 4) start_pass();
    }

    enum class Phase { baseline, trial, repeat, confirm };
    Phase phase_ = Phase::baseline;
    Placement best_;
    // Two CPU masks and two page policies give at most three challengers.
    std::array<Placement, 3 * 2> trials_{};
    Clock::duration reference_{};
    bool physical_;
    TablePages advice_;
    std::array<Clock::duration, 8> recent_{};
    Clock::duration steady_{};
    unsigned samples_ = 0, pass_start_ = 0;
    unsigned index_ = 0, count_ = 0, first_pass_ = 0, completed_ = 0, hold_ = 0;
};

// Free bytes alone do not tell us whether a large-page fault has to compact
// memory. Count only already contiguous blocks big enough for a PMD mapping.
inline bool large_pages_available(std::istream& buddy, uint64_t page, uint64_t pmd, uint64_t bytes)
{
    if (!bytes || !std::has_single_bit(page) || !std::has_single_bit(pmd) || pmd <= page) return false;
    std::string line;
    while (std::getline(buddy, line)) {
        std::istringstream row(line);
        std::string node, id, zone, name;
        if (!(row >> node >> id >> zone >> name) || node != "Node" || zone != "zone" ||
            (name != "Normal" && name != "Movable")) continue;
        uint64_t count;
        for (uint64_t block = page; block && row >> count; block *= 2) {
            if (block < pmd) continue;
            if (count > (bytes - 1) / block) return true;
            bytes -= count * block;
        }
    }
    return false;
}

inline TablePages table_page_advice(unsigned k)
{
#if defined(__linux__) && defined(MADV_NOHUGEPAGE) && defined(PR_GET_THP_DISABLE)
    // Compare the host default with one alternative. Respect process and
    // kernel opt-outs, and limit large-page requests to the k28 workload.
    auto const page = ::sysconf(_SC_PAGESIZE);
    std::string modes;
    if (page > 0 && uint64_t(page) <= table_page_bound && ::prctl(PR_GET_THP_DISABLE, 0L, 0L, 0L, 0L) == 0 &&
        std::getline(std::ifstream("/sys/kernel/mm/transparent_hugepage/enabled"), modes)) {
        if (modes.find("[always]") != modes.npos) return TablePages::prefer_small;
#ifdef MADV_HUGEPAGE
        if (plot_format::k28_layout(k) && modes.find("[madvise]") != modes.npos) {
            // One Xs table is the first large allocation. On a fragmented
            // host even a single trial can stall thousands of page faults.
            std::ifstream buddy("/proc/buddyinfo");
            std::ifstream size("/sys/kernel/mm/transparent_hugepage/hpage_pmd_size");
            uint64_t pmd;
            if (size >> pmd && large_pages_available(buddy, page, pmd, uint64_t{sizeof(uint64_t)} << k))
                return TablePages::prefer_large;
        }
#endif
    }
#endif
    return TablePages::system;
}

// Fewer destination buckets improve locality while appending. The tradeoff
// is a larger random-access right index for every active lane. Size for
// the widest input row (T2) and keep the original admission envelope.
inline Layout cache_layout(Layout layout, unsigned strength, uint64_t ram_bytes, uint64_t cache_bytes,
    uint64_t l2_bytes = 0)
{
    if (!plot_format::k28_layout(layout.k) || layout.dense || !cache_bytes) return layout;
    Layout wider(layout.k, layout.lanes, true);
    uint64_t const per_lane = uint64_t(wider.right_tile) * 16 + uint64_t(wider.heads) * sizeof(uint32_t);
    // Direct indexing reserves one slot per target, then more slots for
    // duplicates. Counting just the input rows understates the footprint,
    // especially on CPUs where several lanes share the reported L2.
    const auto bitmap = ((uint64_t(wider.n) / 16 + 63) / 64) * sizeof(uint64_t);
    if ((per_lane * wider.lanes + bitmap > cache_bytes && per_lane > l2_bytes) ||
        wider.peak_bytes(strength) > ram_bytes) return layout;
    wider.pages = layout.pages;
    return wider;
}

class ScopedPlotPlacement {
    using Clock = PlacementTrials::Clock;
    struct Scope {
        unsigned k, strength, lanes;
        bool dense;
        TablePages advice;
        std::vector<int> allowed, physical;
        bool operator==(Scope const&) const = default;
    };
    struct Profile {
        explicit Profile(Scope s) : scope(std::move(s)), trials(!scope.physical.empty(), scope.advice) {}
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
        if (plot_format::k28_layout(k) && layout.peak_bytes(strength) > ram_bytes)
            layout = Layout::low_memory(grant);
        auto resize = [&](unsigned width) { return layout.dense ? Layout::low_memory(width) : Layout(k, width); };
        uint64_t peak = layout.peak_bytes(strength);
        auto const capacity = available_cpu_threads();
        if (capacity && capacity < layout.lanes) {
            layout = resize(capacity);
            peak = std::max(peak, layout.peak_bytes(strength));
        }
        if (peak > ram_bytes)
            throw std::length_error("CPU plotting exceeds the available RAM grant");
        auto allowed = current_thread_cpus();
        auto physical = layout.lanes > 1 ? physical_core_cpus(allowed) : std::vector<int>{};
        unsigned const width = std::min(layout.lanes, unsigned(physical.size()));
        if (physical == allowed || (fixed_threads && width < layout.lanes) ||
            (width && resize(width).peak_bytes(strength) > ram_bytes)) physical.clear();
        auto const advice = table_page_advice(k);
        if (!physical.empty() || advice != TablePages::system) {
            profile_ = profile({k, strength, layout.lanes, layout.dense, advice, std::move(allowed), std::move(physical)});
            {
                std::lock_guard lock(profile_->mutex);
                sequence_ = profile_->trials.sequence();
                requested_ = profile_->trials.next();
            }
            if (requested_.physical) {
                affinity_.emplace();
                if (pin_thread_to_cpus(profile_->scope.physical) && current_thread_cpus() == profile_->scope.physical)
                    layout = resize(width);
                else affinity_.reset();
            }
            layout.pages = requested_.pages;
        }
#if defined(__linux__) && defined(_SC_LEVEL3_CACHE_SIZE)
        if (plot_format::k28_layout(k)) {
            auto const cache = ::sysconf(_SC_LEVEL3_CACHE_SIZE);
            uint64_t l2 = 0;
#ifdef _SC_LEVEL2_CACHE_SIZE
            l2 = std::max(0L, ::sysconf(_SC_LEVEL2_CACHE_SIZE));
#endif
            if (cache > 0) layout = cache_layout(layout, strength, ram_bytes, uint64_t(cache), l2);
        }
#endif
        started_ = Clock::now();
    }
    void finish(unsigned lanes) const
    {
        auto const elapsed = Clock::now() - started_;
        // A helper refused by the host says nothing about the placement.
        if (profile_ && lanes == layout.lanes) {
            std::lock_guard lock(profile_->mutex);
            bool const applied = requested_ == Placement{affinity_.has_value(), layout.pages};
            profile_->trials.observe(sequence_, applied ? elapsed : Clock::duration::max());
        }
        if (plot_runtime_options().phase_timing)
            std::fprintf(stderr, "[cpu-tables] k=%u strength=%u lanes=%u affinity=%s table_pages=%s tables=%s generation_ms=%.3f\n",
                layout.k, strength_, lanes, affinity_ ? "physical" : "inherited",
                layout.pages == TablePages::prefer_small ? "small" : layout.pages == TablePages::prefer_large ? "prefer-large" : "system",
                layout.dense ? "dense" : "direct", std::chrono::duration<double, std::milli>(elapsed).count());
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

template<class T> std::unique_ptr<T[], TableRowDelete<T>> table_rows(size_t count, TablePages& pages)
{
    static_assert(std::is_trivial_v<T>);
#if defined(__linux__) && defined(MADV_NOHUGEPAGE)
    int advice = 0;
    if (pages == TablePages::prefer_small) advice = MADV_NOHUGEPAGE;
#ifdef MADV_HUGEPAGE
    if (pages == TablePages::prefer_large) advice = MADV_HUGEPAGE;
#endif
    // Slabs are also returned before the output is sorted. Do not
    // leave gigabytes of dead rows in the allocator's per-thread caches.
    static const long page = ::sysconf(_SC_PAGESIZE);
    if (count > SIZE_MAX / sizeof(T)) throw std::bad_array_new_length();
    if (page > 0 && count * sizeof(T) % page == 0) {
        size_t const bytes = count * sizeof(T);
        // A private mapping keeps the advice out of allocator arenas and
        // neighboring objects. Table rows remain first-touched by their lanes.
        void* region = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (region != MAP_FAILED) {
            if (!advice || ::madvise(region, bytes, advice) == 0)
                return {::new (region) T[count], TableRowDelete<T>{bytes}};
            ::munmap(region, bytes);
        }
    }
#endif
    pages = TablePages::system;
    return {new T[count], TableRowDelete<T>{}};
}

} // namespace pos2gpu::cpu
