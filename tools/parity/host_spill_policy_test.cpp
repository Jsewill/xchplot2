// host_spill_policy_test — the host-RAM disk-offload budget policy.
//
// plan_host_ram_spill() decides which pinned tables go to disk and how many
// D2H drain slots survive. Get it wrong in one direction and a host that could
// have plotted is refused; get it wrong in the other and the process is
// admitted, allocates past what the box has, and is OOM-killed mid-plot — with
// a partial .plot2 on disk and no diagnostic pointing here.
//
// Reaching these branches for real needs a GPU, a k=28-sized host AND a
// specific free-RAM reading, which is why the policy shipped untested: on the
// 63 GiB dev box every path below is unreachable. The fixtures supply free memory directly.
// branch per run. This covers all of them, in milliseconds, on any machine.
//
// Pure arithmetic over integers — no SYCL, no CUDA, no device, no filesystem.

#include "host/HostRamPolicy.hpp"
#include "host/GpuDrainTrial.hpp"
#include "host/CpuPlotMemory.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <stdexcept>

namespace {

int failures = 0;

void check(bool ok, char const* what)
{
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++failures;
}

void check_eq(uint64_t got, uint64_t want, char const* what)
{
    bool const ok = (got == want);
    std::printf("%s %s (got %llu, want %llu)\n", ok ? "PASS" : "FAIL", what,
                static_cast<unsigned long long>(got),
                static_cast<unsigned long long>(want));
    if (!ok) ++failures;
}

// The real k=28 shape, so the numbers below are the ones that ship.
// cap = 2^28 + 2^22; the tier constants are GpuBufferPool's B/entry.
constexpr uint64_t kCap      = (uint64_t{1} << 28) + (uint64_t{1} << 22);
constexpr uint64_t kTable8   = 8 * kCap;
constexpr uint64_t kTable4   = 4 * kCap;
constexpr uint64_t kFixed    = uint64_t(1300) << 20;
constexpr uint64_t kTinyNeed = kCap * 80 + kFixed;   // 21.58 GiB
constexpr uint64_t kMinNeed  = kCap * 68 + kFixed;   // 18.54 GiB
constexpr uint64_t kPlainNeed = kCap * 24 + kFixed;   //  7.39 GiB
constexpr uint64_t kGiB      = uint64_t{1} << 30;

// Baseline drain slots (GpuBufferPool::kNumPinnedBuffers). Hard-coded rather
// than included so this test stays free of the GPU headers; if the constant
// moves, the "slots untouched" cases below start failing, which is the
// intended signal.
constexpr int kSlots = 3;

pos2gpu::HostRamSpillInputs tiny_at(uint64_t budget)
{
    pos2gpu::HostRamSpillInputs in;
    in.host_required  = kTinyNeed;
    in.cap_entries    = kCap;
    in.budget         = budget;
    in.tier_tiny      = true;
    in.tier_streams   = true;
    in.tier_tiled_gather = true;
    in.pinned_slots   = kSlots;
    in.baseline_slots = kSlots;
    return in;
}

pos2gpu::HostRamSpillInputs minimal_at(uint64_t budget)
{
    pos2gpu::HostRamSpillInputs in = tiny_at(budget);
    in.host_required = kMinNeed;
    in.tier_tiny     = false;
    return in;
}

pos2gpu::HostRamSpillInputs plain_at(uint64_t budget)
{
    pos2gpu::HostRamSpillInputs in = tiny_at(budget);
    in.host_required = kPlainNeed;
    in.tier_tiny     = false;
    in.tier_streams  = false;
    return in;
}

// ---- tier gating -----------------------------------------------------------
// Which tables are routable is a property of the TIER, never of the budget.
// Routing a table the tier cannot service is the corruption case: the pipeline
// would read a buffer nobody wrote, or strand an alias.

void test_tier_gating()
{
    // Plain parks nothing on the host, so there is nothing to route. Even
    // "min" must leave it alone — spilling a table Plain never allocates
    // would leave the pipeline reading an empty TempFile.
    auto const p = pos2gpu::plan_host_ram_spill(plain_at(0));
    check(!p.tables.any(), "plain: nothing routable even at min");
    check_eq(p.spilled_bytes, 0, "plain: nothing spilled");
    check_eq(p.floor_bytes, kPlainNeed - 2 * kTable8,
             "plain: floor is drain slots only");

    // Minimal: h_t3 + h_frags + h_t2_xbits. NOT h_t1_meta, and NOT
    // h_t2_meta — there it ALIASES h_meta, so routing it strands the alias.
    auto const m = pos2gpu::plan_host_ram_spill(minimal_at(0));
    check(!m.tables.h_t1_meta, "minimal: h_t1_meta stays (tiny-only buffer)");
    check(!m.tables.h_t2_meta, "minimal: h_t2_meta stays (aliases h_meta)");
    check(m.tables.h_t3 && m.tables.h_frags && m.tables.h_t2_xbits,
          "minimal: h_t3 + h_frags + h_t2_xbits routed");

    auto shared = minimal_at(0);
    shared.reuse_fragment_storage = true;
    shared.host_required -= pos2gpu::streaming_table_reuse_bytes(kCap, false);
    auto const reuse = pos2gpu::plan_host_ram_spill(shared);
    check(!reuse.tables.any() && !reuse.reclaimable && !reuse.spilled_bytes,
          "minimal: shared X-bits, keys and merge buffers cannot also be spilled");
    check_eq(reuse.resident + kTable4, m.resident, "minimal: sharing the merged keys reduces the floor");
    check_eq(reuse.resident + 3 * kTable8, kMinNeed - 2 * kTable8, "minimal: reuse frees three tables");
    auto const bounded = pos2gpu::plan_host_ram_spill(shared, 0, false);
    check_eq(bounded.resident, reuse.resident, "minimal: reuse works without scratch space");
    shared.resident_tables = true;
    shared.budget = reuse.resident - kTable8;
    auto const single = pos2gpu::plan_host_ram_spill(shared);
    check(single.meets_budget && single.pinned_slots == 1 && single.share_writer_slot &&
          !single.tables.any() && single.resident == shared.budget,
          "packed minimal: one writer can share retired metadata");
    --shared.budget;
    check(!pos2gpu::plan_host_ram_spill(shared).meets_budget, "packed minimal: one byte below the shared floor");
    auto windowed = shared;
    windowed.writer_window_bytes = 32u << 20;
    windowed.host_required += windowed.writer_window_bytes;
    windowed.prefer_shared_output = true;
    windowed.budget = windowed.host_required;
    windowed.pending = 10;
    auto const direct = pos2gpu::plan_host_ram_spill(windowed);
    check(direct.share_writer_slot && direct.pinned_slots == 1 && direct.resident == single.resident,
          "packed: prefer the shared table and release the pageable window");
    windowed.forced_slots = true;
    windowed.pinned_slots = 2;
    auto const forced = pos2gpu::plan_host_ram_spill(windowed);
    check(!forced.share_writer_slot && forced.pinned_slots == 2 &&
          forced.resident == reuse.resident + kTable8 + windowed.writer_window_bytes,
          "packed: explicit multi-slot writers still include the transfer window");
    shared.pinned_slots = 2;
    shared.forced_slots = true;
    auto const separate = pos2gpu::plan_host_ram_spill(shared);
    check(!separate.meets_budget && !separate.share_writer_slot && separate.resident == reuse.resident + kTable8,
          "packed minimal: two forced slots keep their own storage");

    // Tiny: h_t1_meta + h_t3 + h_t2_meta + h_t2_xbits. NOT h_frags — tiny
    // aliases the rotating D2H slots as device-visible working memory, so the
    // fragment buffer cannot become an mmap.
    auto const t = pos2gpu::plan_host_ram_spill(tiny_at(0));
    check(t.tables.h_t1_meta && t.tables.h_t3 && t.tables.h_t2_meta
              && t.tables.h_t2_xbits,
          "tiny: all four DMA tables routed");
    check(!t.tables.h_frags, "tiny: h_frags stays device-visible");

    auto tiny = tiny_at(0);
    tiny.shared_t3 = true;
    tiny.host_required -= pos2gpu::streaming_table_reuse_bytes(kCap, true);
    auto packed = tiny;
    packed.resident_tables = true;
    auto const pinned = pos2gpu::plan_host_ram_spill(packed);
    check(!pinned.spilled_bytes && pinned.share_writer_slot && !pinned.tables.any(),
          "packed tiny: keep mapped tables resident, allow writer slot reuse");
    auto const shared_tiny = pos2gpu::plan_host_ram_spill(tiny);
    check(shared_tiny.share_writer_slot && shared_tiny.tables.h_t2_xbits &&
          !shared_tiny.tables.h_t3 && !shared_tiny.tables.h_t1_meta && !shared_tiny.tables.h_t2_meta,
          "tiny: minimum RAM only needs to spill X-bits when the writer can borrow T1");
    check_eq(shared_tiny.resident + kTable4, t.resident, "tiny: reuse saves the temporary Xbits table");
    check_eq(shared_tiny.spilled_bytes, kTable4, "tiny: no metadata scratch extent");
    check_eq(shared_tiny.traffic_written, 2 * kTable4, "tiny: write the original and sorted X-bits");
    check_eq(shared_tiny.traffic_read, 3 * kTable4, "tiny: read X-bits for the sort and both match inputs");
    check_eq(shared_tiny.released_bytes, kTable8 + kTable4, "tiny: only charge the shared slot once");
    tiny.forced_slots = true;
    tiny.pinned_slots = 1;
    tiny.budget = tiny.host_required - 2 * kTable8;
    auto const resident = pos2gpu::plan_host_ram_spill(tiny, false);
    check(resident.meets_budget && !resident.share_writer_slot && !resident.tables.any() && resident.resident == tiny.budget,
          "tiny: both idle metadata tables replace the T3 allocation without scratch");
    tiny.budget -= kTable8;
    auto const borrowed = pos2gpu::plan_host_ram_spill(tiny, false);
    check(borrowed.meets_budget && borrowed.share_writer_slot && !borrowed.tables.any() &&
          borrowed.resident == tiny.budget, "tiny: one writer borrows T1 before spilling anything");
    tiny.budget -= kTable4;
    auto const xbits = pos2gpu::plan_host_ram_spill(tiny, kTable4, false);
    check(xbits.meets_budget && xbits.share_writer_slot && xbits.tables.h_t2_xbits && xbits.spilled_bytes == kTable4 &&
          xbits.resident == tiny.budget, "tiny: keep both metadata tables and spill only X-bits");
    --tiny.budget;
    auto const narrow = pos2gpu::plan_host_ram_spill(tiny, kTable8 + kTable4, false);
    check(!narrow.meets_budget && narrow.resident == tiny.budget + 1,
          "tiny: spilling only one metadata table cannot lower the resident floor");
    tiny.pinned_slots = 2;
    tiny.budget = tiny.host_required - 2 * kTable8;
    auto const pair = pos2gpu::plan_host_ram_spill(tiny, 2 * kTable8, false);
    check(pair.meets_budget && !pair.share_writer_slot && pair.tables.h_t1_meta && pair.tables.h_t2_meta && !pair.tables.h_t2_xbits &&
          pair.released_bytes == kTable8 && pair.spilled_bytes == 2 * kTable8,
          "tiny: both metadata spills still leave room for their replacement workspace");
}

// ---- no-op case ------------------------------------------------------------

void test_fits_without_spilling()
{
    // A budget above the requirement must cost nothing: no I/O, no lost
    // overlap. This is the case an over-eager policy would silently make
    // slower for every user with enough RAM.
    auto const r = pos2gpu::plan_host_ram_spill(tiny_at(kTinyNeed + kGiB));
    check(!r.tables.any(), "fits: nothing routed");
    check_eq(r.pinned_slots, kSlots, "fits: drain slots untouched");
    check_eq(r.resident, kTinyNeed, "fits: peak unchanged");
    check(r.meets_budget, "fits: budget met");
}

void test_output_overlap_and_scratch_cost()
{
    auto input = tiny_at(kTinyNeed - 1);
    auto p = pos2gpu::plan_host_ram_spill(input);
    check(!p.tables.any() && p.pinned_slots == 2, "two RAM slots overlap generation and publication without spill");
    check_eq(p.resident, kTinyNeed - kTable8, "RAM savings are one slot");

    input.budget -= kTable8;
    p = pos2gpu::plan_host_ram_spill(input);
    check(p.pinned_slots == 1 && !p.spilled_bytes,
          "keep all tables resident when one output slot can overlap publication");
    input.pending = 1;
    p = pos2gpu::plan_host_ram_spill(input);
    check(p.meets_budget && p.pinned_slots == 1 && !p.spilled_bytes, "one remaining member gets no speculative overlap");

    auto compact = minimal_at(kMinNeed - kTable8 - 1);
    compact.tier_tiled_gather = false;
    auto c = pos2gpu::plan_host_ram_spill(compact);
    check(c.pinned_slots == 1 && !c.spilled_bytes, "keep Compact in RAM when one output slot fits");
    auto minimal = minimal_at(kMinNeed - 3 * kTable8 - kTable4);
    auto const resident = pos2gpu::plan_host_ram_spill(minimal);
    minimal.pinned_slots = 2;
    minimal.forced_slots = true;
    auto const mapped = pos2gpu::plan_host_ram_spill(minimal);
    check(resident.meets_budget && resident.pinned_slots == 1 && !resident.reclaimable &&
          mapped.meets_budget && mapped.pinned_slots == 2 && mapped.reclaimable == kTable8 &&
          resident.traffic_written == mapped.traffic_written && resident.traffic_read == mapped.traffic_read,
          "automatic planning keeps the fragment table resident when both layouts have the same scratch traffic");
    auto const all_tables = kTinyNeed - 3 * kTable8 - kTable4;
    auto const floor = pos2gpu::plan_host_ram_spill(tiny_at(all_tables - kTable8 - 1));
    check_eq(floor.pinned_slots, 1, "single slot supports a grant below the two-slot floor");
    check(floor.meets_budget, "single-slot grant is reachable");
}

void test_measured_publication()
{
    pos2gpu::GpuDrainTiming early;
    early.add(4, 2, 0, 0, 0.5);
    early.add(4, 2, 0, 0, 0.5);
    check(early.seconds_per_member(1, 0, 2) == 5.25, "release input before the writer finishes");
    check(early.seconds_per_member(2, 0, 2) == 5, "the last publication still counts");
    pos2gpu::GpuDrainTiming delayed;
    delayed.add(4, 2, 3);
    delayed.add(4, 2, 3);
    check(delayed.seconds_per_member(1, 0, 2) == 5, "one output slot overlaps generation before the handoff");
    delayed.add(4, 2, 1);
    check(delayed.seconds_per_member(1, 0, 2) == 5.5, "only the unhidden publication tail blocks generation");
    check(delayed.seconds_per_member(2, 0, 2) == 5, "a second output slot can hide the remaining wait");
    // With one slot, sharing T1 avoids a trip to scratch but can delay
    // matching while the previous publication is still using that slot.
    pos2gpu::GpuDrainTiming handoff;
    for (unsigned i = 0; i < 8; ++i) handoff.add(7, 3, 6, 0.5);
    check(handoff.seconds_per_member(1, 0, 2, true) == 9.75 &&
          handoff.seconds_per_member(1, 0, 2) == 8.5,
          "shared and independent slots have different handoff deadlines");
    auto constrained = tiny_at(0);
    constrained.shared_t3 = true;
    constrained.host_required -= 2 * kTable8 + kTable4;
    constrained.budget = constrained.host_required - 2 * kTable8 - kTable4;
    constrained.timing = &handoff;
    handoff.scratch_bytes_per_second = 1e10;
    auto const fast = pos2gpu::plan_host_ram_spill(constrained, kTable4, false);
    check(fast.meets_budget && !fast.share_writer_slot && fast.tables.h_t2_xbits && fast.pinned_slots == 1,
          "fast scratch buys a later handoff without a second writer slot");
    handoff.scratch_bytes_per_second = 1e8;
    auto const slow = pos2gpu::plan_host_ram_spill(constrained, kTable4, false);
    check(slow.meets_budget && slow.share_writer_slot && !slow.spilled_bytes,
          "slow scratch costs more than waiting for a shared slot");
    pos2gpu::GpuDrainTiming tail;
    for (size_t i = 1; i <= tail.capacity + 2; ++i) tail.add(1, double(i));
    check(tail.seconds_per_member(1, 0, 2) == 10.5, "a short tail uses the most recent publications after wraparound");
    pos2gpu::GpuDrainTiming timing;
    for (size_t i = 0; i < 8; ++i) timing.add(i == 5 ? 8 : 1, i == 3 ? 8 : 1);
    auto input = tiny_at(kTinyNeed - 1);
    input.timing = &timing;
    timing.scratch_bytes_per_second = 1e12;
    auto p = pos2gpu::plan_host_ram_spill(input);
    check(p.pinned_slots == 3 && p.tables.h_t3, "fast scratch can buy back an observed writer stall");
    timing.scratch_bytes_per_second = 1e7;
    p = pos2gpu::plan_host_ram_spill(input);
    check(p.pinned_slots == 2 && !p.spilled_bytes, "slow scratch costs more than the observed wait");
    p = pos2gpu::plan_host_ram_spill(input, false);
    check(p.meets_budget && !p.spilled_bytes, "measured performance cannot authorize unavailable scratch");

    input.timing = nullptr;
    pos2gpu::GpuDrainTrial trial;
    trial.track(input, p, 1);
    auto& row = trial.begin_work();
    for (; row < 8; ++row)
        trial.observe("drive-a", false, row == 5 ? 8 : 1, row == 3 ? 8 : 1, 0, 0, 0, 1ull << 40);
    check(!trial.begin_review("drive-b", false), "a new destination cannot consume the previous sample");
    check(trial.begin_review("drive-a", false), "review after eight comparable publications");
    check(!trial.begin_review("drive-a", false), "unchanged samples cannot trigger another filesystem probe");
    check(!trial.reconsider("drive-b", false, 100, UINT64_MAX, true, true, 0), "a different destination has its own writer");
    check(!trial.reconsider("drive-a", true, 100, UINT64_MAX, true, true, 0), "raw and encoded publication require separate samples");
    check(!trial.reconsider("drive-a", false, 100, UINT64_MAX, true, false, 0), "another volume cannot supply an unmeasured scratch rate");
    check(!trial.reconsider("drive-a", false, 1, UINT64_MAX, true, true, 0), "rebuilding cannot pay on the final member");
    check(trial.reconsider("drive-a", false, 100, UINT64_MAX, true, true, 0), "a measured improvement pays for a safe handoff");
    trial.start_next_layout();
    check(trial.sample_for("drive-a", false, 1) && !trial.sample_for("drive-a", true, 1) &&
          !trial.sample_for("drive-b", false, 1) && !trial.sample_for("drive-a", false, 2),
          "only the same destination, encoding and tier inherit the measured layout");
    check(!trial.tracking() && trial.resumed && !trial.work_started, "handoff releases the previous grant and samples");
    auto& replay_row = trial.begin_work();
    auto const claimed = replay_row++;
    check(trial.work_started && claimed == 8 && trial.local_index == replay_row,
          "synchronous replay takes the next pending row and prevents a setup retry");
    {
        auto const retryable = [](std::exception const&) { return false; };
        pos2gpu::GpuDrainTrial handoff;
        handoff.begin_work() = 8;
        handoff.next_layout.emplace();
        unsigned attempts = 0;
        bool refused = false;
        try {
            handoff.readmit([&] {
                ++attempts;
                check(!handoff.tracking() && handoff.previous_sample.has_value() == (attempts == 1),
                      "the fallback starts without the failed layout's grant or calibration");
                handoff.track(input, p, 1);
                throw std::runtime_error("cannot allocate");
            }, retryable);
        } catch (std::runtime_error const&) { refused = true; }
        check(refused && attempts == 2 && !handoff.work_started && handoff.local_index == 8,
              "two failed layouts leave the first eight publications intact and the suffix untouched");
        attempts = 0;
        refused = false;
        try {
            handoff.readmit([&] {
                ++attempts;
                throw std::runtime_error("device lost");
            }, [](std::exception const&) { return true; });
        } catch (std::runtime_error const&) { refused = true; }
        check(refused && attempts == 1 && !handoff.work_started && handoff.local_index == 8,
              "stopping during setup propagates the error without retrying or claiming another row");
        attempts = 0;
        try {
            handoff.readmit([&] {
                ++attempts;
                ++handoff.begin_work();
                throw std::runtime_error("writer failed");
            }, retryable);
        } catch (std::runtime_error const&) {}
        check(attempts == 1 && handoff.work_started && handoff.local_index == 9,
              "a failure after claiming never starts a second producer");
    }
    trial.track(input, p, 1);
    check(trial.tracking() && !trial.begin_review("drive-a", false), "a new allocation collects fresh timings");
    for (size_t i = 0; i < 8; ++i)
        trial.observe("drive-a", false, i == 5 ? 8 : 1, i == 3 ? 8 : 1, 1ull << 40, 0.1, 0.01, 1ull << 40);
    for (size_t i = 0; i < 8; ++i)
        trial.observe("drive-a", false, i == 5 ? 8 : 1, i == 3 ? 8 : 1, 0, 0, 0, 1ull << 40);
    check(!trial.reconsider("drive-a", false, 100, UINT64_MAX, true, false, 0),
          "scratch I/O older than the current measurement window cannot price an independent volume");
}

// ---- "min" ----------------------------------------------------------------

void test_min_takes_everything()
{
    // budget == 0 means "min": route everything and drive the drain to one
    // slot regardless of headroom. It must NOT be read as "a budget of zero
    // bytes, which is unreachable" — that would turn --max-host-ram min into
    // a hard error instead of the most aggressive setting.
    auto const r = pos2gpu::plan_host_ram_spill(tiny_at(0));
    check_eq(r.spilled_bytes, 3 * kTable8 + kTable4, "min: every table routed");
    check_eq(r.pinned_slots, 1, "min: drain cut to one slot");
    check(r.meets_budget, "min: never reports an unmet budget");
    check_eq(r.resident, r.floor_bytes, "min: lands exactly on the floor");
}

// ---- the mmap class is not the unswappable class --------------------------

void test_mmap_class_accounting()
{
    // h_frags spills to a MAP_SHARED file. Those bytes leave the unswappable
    // class (they are written back and evicted under pressure instead of
    // getting the process killed) but stay RESIDENT while there is no
    // pressure. `resident` is the budgeted class; RSS is resident +
    // reclaimable. Report only the first and a user watching top sees a
    // number the tool said would not happen.
    auto const m = pos2gpu::plan_host_ram_spill(minimal_at(0));
    check_eq(m.reclaimable, kTable8, "mmap: h_frags counted as reclaimable");
    check_eq(m.spilled_bytes, 2 * kTable8 + kTable4,
             "mmap: h_frags still counted as spilled I/O");

    // Tiny routes no mmap-class table at all.
    auto const t = pos2gpu::plan_host_ram_spill(tiny_at(0));
    check_eq(t.reclaimable, 0, "mmap: tiny has no reclaimable class");
}

// ---- an unreachable budget reports the floor, and does not lie ------------

void test_unreachable_budget()
{
    // 1 GiB is below anything tiny can reach at k=28. The policy must say so
    // rather than silently returning a plan that does not meet the budget:
    // the caller turns meets_budget==false into either a hard error (explicit
    // --max-host-ram) or a stand-down (automatic spill).
    auto const r = pos2gpu::plan_host_ram_spill(tiny_at(kGiB));
    check(!r.meets_budget, "unreachable: budget reported unmet");
    check(r.resident > kGiB, "unreachable: peak really is over budget");

    // Everything was tried before giving up.
    check_eq(r.spilled_bytes, 3 * kTable8 + kTable4, "unreachable: all routed");
    check_eq(r.pinned_slots, 1, "unreachable: drain walked to the floor");

    // The floor is what the error message quotes. 11177820160 B = 10.41 GiB
    // at k=28 tiny — this exact figure is what a user sees, so pin it.
    check_eq(r.floor_bytes, 11177820160ull, "unreachable: k=28 tiny floor");
    check_eq(r.resident, r.floor_bytes, "unreachable: peak IS the floor");
}

void test_floor_is_budget_independent()
{
    // The floor describes the tier, not the request. If it moved with the
    // budget, the "still needs ~N GiB" in the error would change depending on
    // what the user asked for, which is exactly when they are least able to
    // tell a real limit from a bad guess.
    uint64_t const f_min   = pos2gpu::plan_host_ram_spill(tiny_at(0)).floor_bytes;
    uint64_t const f_low   = pos2gpu::plan_host_ram_spill(tiny_at(kGiB)).floor_bytes;
    uint64_t const f_high  =
        pos2gpu::plan_host_ram_spill(tiny_at(kTinyNeed + kGiB)).floor_bytes;
    check(f_min == f_low && f_low == f_high, "floor: same for any budget");
    check_eq(f_min, 11177820160ull, "floor: k=28 tiny");
    // Two retired output slots, T3, the fragment merge and X-bits.
    check_eq(pos2gpu::plan_host_ram_spill(minimal_at(0)).floor_bytes,
             kMinNeed - 4 * kTable8 - kTable4, "floor: k=28 minimal");
}

// ---- a forced drain-slot count outranks the policy ------------------------

void test_forced_slots()
{
    // --drain-slots pins the count. The policy must not walk it —
    // neither down (the user's number is explicit) nor, by arithmetic
    // accident, into a credit for slots that were never given up.
    pos2gpu::HostRamSpillInputs in = tiny_at(0);
    in.pinned_slots = 2;
    in.forced_slots = true;
    auto const r = pos2gpu::plan_host_ram_spill(in);
    check_eq(r.pinned_slots, 2, "forced: count left alone at min");
    check_eq(r.drain_freed, kTable8, "forced: credited the one slot below baseline");
    check_eq(r.floor_bytes, r.resident, "forced: minimum includes the requested ring");

    in.budget = kTinyNeed - kTable8;
    auto const fits = pos2gpu::plan_host_ram_spill(in);
    check(fits.meets_budget, "forced: configured ring fits the budget");
    check_eq(fits.resident, in.budget, "forced: one slot accounts for the whole reduction");
    check_eq(fits.spilled_bytes, 0, "forced: fitting the budget does not route a table");
    check_eq(fits.traffic_read + fits.traffic_written, 0, "forced: no spill I/O");

    --in.budget;
    auto const spills = pos2gpu::plan_host_ram_spill(in);
    check_eq(spills.spilled_bytes, kTable8, "forced: route only one extra table below the configured peak");

    // Forced at the baseline: no credit at all.
    pos2gpu::HostRamSpillInputs in3 = tiny_at(0);
    in3.pinned_slots = kSlots;
    in3.forced_slots = true;
    auto const r3 = pos2gpu::plan_host_ram_spill(in3);
    check_eq(r3.drain_freed, 0, "forced: baseline earns no credit");
    check_eq(r3.resident, kTinyNeed - 3 * kTable8 - kTable4,
             "forced: tables only, no drain relief");
}

// ---- saturation ------------------------------------------------------------

void test_no_underflow()
{
    // Small k: the fixed term dominates and the routable total can exceed the
    // requirement. Both subtractions saturate, so neither `resident` nor
    // `floor_bytes` may wrap into a colossal number — which would read as
    // "this needs 16 exabytes" in an error message, or as "peak is fine"
    // depending on which one wrapped.
    pos2gpu::HostRamSpillInputs in = tiny_at(0);
    in.host_required = kTable8;          // less than the routable total
    auto const r = pos2gpu::plan_host_ram_spill(in);
    check_eq(r.resident, 0, "saturate: peak floors at zero, not wrap");
    check_eq(r.floor_bytes, 0, "saturate: floor floors at zero, not wrap");
    check(r.meets_budget, "saturate: min still reports met");

    // Same shape with a real (non-min) budget: still no wrap, still met.
    pos2gpu::HostRamSpillInputs in2 = tiny_at(kGiB);
    in2.host_required = kTable8;
    auto const r2 = pos2gpu::plan_host_ram_spill(in2);
    check(r2.resident <= kTable8, "saturate: bounded peak with a real budget");
    check(r2.meets_budget, "saturate: budget met once everything is routed");

    // INVERTED SLOT COUNTS. BatchPlotter cannot produce these — drain_slots_env
    // returns 0 or a value already clamped to [1, kNumPinnedBuffers] — but this
    // is a public pure function with its own test binary, and the whole reason
    // it was pulled out of BatchPlotter is that callers can now reach it. The
    // slot credit is an int subtraction cast to uint64_t; unfloored, kept >
    // baseline wraps to ~1.8e19, saturates `est` to zero and reports a modelled
    // peak of ZERO for a plan that frees nothing. That is the one direction a
    // budget bug must never fail in: it looks like success.
    {
        pos2gpu::HostRamSpillInputs bad = tiny_at(kGiB);
        bad.host_required  = 40 * kGiB;   // far above anything routable
        bad.forced_slots   = true;        // takes the credit branch directly
        bad.pinned_slots   = 8;
        bad.baseline_slots = 4;           // kept > baseline: inverted
        auto const r3 = pos2gpu::plan_host_ram_spill(bad);
        check(r3.resident > 0,
              "inverted slots: peak does not collapse to zero");
        check_eq(r3.drain_freed, 0,
                 "inverted slots: no drain credit is claimed");
        check(!r3.meets_budget,
              "inverted slots: an unreachable budget still reports unmet");
    }

    // baseline_slots = 0 is the other end of the same hazard: `baseline - 1`
    // would wrap and make `reachable` colossal, so floor_bytes would come back
    // as 0 — "you can get this to nothing" — for a tier that cannot.
    {
        pos2gpu::HostRamSpillInputs bad = tiny_at(0);
        bad.host_required  = 40 * kGiB;
        bad.pinned_slots   = 0;
        bad.baseline_slots = 0;
        auto const r4 = pos2gpu::plan_host_ram_spill(bad);
        check(r4.floor_bytes > 0,
              "zero baseline: floor stays honest instead of wrapping to zero");
        check_eq(r4.drain_freed, 0, "zero baseline: no drain credit");
    }
}

// ---- the ladder this feature shipped for ----------------------------------

void test_k28_tiny_ladder()
{
    // The rungs the release notes quote, in bytes, for k=28 tiny. Measured
    // 21.453 GiB unspilled against 21.58 modelled; the model is the contract
    // the policy enforces, so it is what is pinned here.
    check_eq(kTinyNeed, 23173529600ull, "ladder: tiny k=28 requirement");

    // One spilled full table and two fewer output slots.
    auto const r1 = pos2gpu::plan_host_ram_spill(
        tiny_at(kTinyNeed - 3 * kTable8));
    check_eq(r1.resident, kTinyNeed - 3 * kTable8, "ladder: 3x 8-B tables");
    check_eq(r1.pinned_slots, 1, "ladder: rung 1 leaves one output slot");

    // The extra half-table of RAM comes from X-bits.
    auto const r2 = pos2gpu::plan_host_ram_spill(
        tiny_at(kTinyNeed - 3 * kTable8 - kTable4));
    check_eq(r2.spilled_bytes, kTable8 + kTable4, "ladder: two tables need scratch");
    check_eq(r2.pinned_slots, 1, "ladder: rung 2 leaves one output slot");

    // Rung 3 — the drain walk, ending on the floor.
    auto const r3 = pos2gpu::plan_host_ram_spill(tiny_at(0));
    check_eq(r3.resident, 11177820160ull, "ladder: floor is 10.41 GiB");
}

// Keep the per-table pass counts in sync with the GPU pipeline.
void test_traffic_estimate()
{
    // Tiny, min: h_t1_meta 2W+3R, h_t2_meta 2W+3R, h_t3 1W+1R (all 8-B),
    // h_t2_xbits 2W+3R (4-B). h_frags is not routable in Tiny.
    // These match the MEASURED k=28 figures (12.00 W / 17.00 R GiB) to within
    // cap-versus-count slack; see the derivation in HostRamPolicy.cpp.
    auto const t = pos2gpu::plan_host_ram_spill(tiny_at(0));
    check_eq(t.traffic_written, (2 + 2 + 1) * kTable8 + 2 * kTable4,
             "traffic: tiny writes 5x8-B + 2x4-B");
    check_eq(t.traffic_read, (3 + 3 + 1) * kTable8 + 3 * kTable4,
             "traffic: tiny reads 7x8-B + 3x4-B");

    // The claim that motivated the fix: it is NOT 2x the spilled bytes.
    check(t.traffic_written + t.traffic_read > 2 * t.spilled_bytes,
          "traffic: tiny exceeds the old flat 2x model");

    // Minimal parks unsorted X-bits once. The sorted values replace
    // the index column on the device, even when the source was spilled.
    auto min_in = minimal_at(0);
    min_in.tier_tiled_gather = true;
    auto const m = pos2gpu::plan_host_ram_spill(min_in);
    check_eq(m.traffic_written, kTable8 + kTable4, "traffic: minimal writes T3 and X-bits once");
    check_eq(m.traffic_read, m.traffic_written, "traffic: minimal reads T3 and X-bits once");

    auto cmp_in = minimal_at(0);
    cmp_in.tier_tiled_gather = false;
    auto const c = pos2gpu::plan_host_ram_spill(cmp_in);
    check(!c.tables.h_frags, "compact sorts its fragments on the device");
    check_eq(c.traffic_written, 2 * kTable4, "traffic: compact parks half of T3 and all xbits");
    check_eq(c.traffic_read, c.traffic_written, "traffic: compact reloads the two parked columns");
    check_eq(m.traffic_read - c.traffic_read, kTable4, "traffic: compact saves half of T3");

    // A table that stays pinned costs no disk I/O — a budget that needs no
    // spill must estimate zero, not "the tables it would have routed".
    auto const none = pos2gpu::plan_host_ram_spill(tiny_at(kTinyNeed + kGiB));
    check_eq(none.traffic_written, 0, "traffic: no spill means no writes");
    check_eq(none.traffic_read,    0, "traffic: no spill means no reads");

    // h_frags is the mmap class: routed, counted in reclaimable, but it moves
    // no bytes through the engine, so it must not inflate the estimate.
    check(m.tables.h_frags, "traffic: minimal does route h_frags");
    check(m.reclaimable > 0, "traffic: h_frags lands in the mmap class");
}

void test_ram_only_and_temp_space()
{
    auto in = tiny_at(kTinyNeed);
    auto ram = [&] { return pos2gpu::plan_host_ram_spill(in, /*allow_disk=*/false); };
    check_eq(ram().pinned_slots, kSlots, "RAM-only: keep all slots at the exact baseline");
    in.budget = kTinyNeed - 1;
    auto plan = ram();
    check(plan.meets_budget && !plan.spilled_bytes, "RAM-only: two slots fit without temporary storage");
    check_eq(plan.pinned_slots, 2, "RAM-only: retain the largest fitting ring");
    check_eq(plan.resident, kTinyNeed - kTable8, "RAM-only: exact two-slot peak");
    in.budget = kTinyNeed - kTable8 - 1;
    check_eq(ram().pinned_slots, 1, "RAM-only: reduce to one slot across the next boundary");
    in.budget = kTinyNeed - 2*kTable8;
    check(ram().meets_budget, "RAM-only: one slot fits its exact floor");
    --in.budget;
    check(!ram().meets_budget, "RAM-only: refuse below the one-slot floor");
    check_eq(ram().floor_bytes, kTinyNeed - 2*kTable8, "RAM-only: report the true minimum");
    in.forced_slots = true;
    in.pinned_slots = 2;
    check(!ram().meets_budget, "RAM-only: refuse an explicit two-slot ring rather than shrinking it");
    check_eq(ram().floor_bytes, kTinyNeed - kTable8, "RAM-only: forced depth defines the floor");

    in.forced_slots = false;
    in.pinned_slots = kSlots;
    in.budget = 0;
    auto const disk = pos2gpu::plan_host_ram_spill(in);
    auto const memory = ram();
    check_eq(pos2gpu::minimum_host_ram_for_temp_space(in, 0), memory.resident, "missing scratch: reserve the RAM-only floor");
    check_eq(pos2gpu::minimum_host_ram_for_temp_space(in, disk.spilled_bytes), disk.resident, "sufficient scratch: preserve the full spill floor");
    auto const space = disk.spilled_bytes - 1;
    auto const floor = pos2gpu::minimum_host_ram_for_temp_space(in, space);
    in.budget = floor;
    auto partial = pos2gpu::plan_host_ram_spill(in, space, true);
    check(ram().meets_budget || (partial.meets_budget && partial.spilled_bytes <= space), "limited scratch: admitted floor fits");
    --in.budget;
    partial = pos2gpu::plan_host_ram_spill(in, space, true);
    check(!ram().meets_budget && (!partial.meets_budget || partial.spilled_bytes > space), "limited scratch: a smaller grant cannot fit");

    in = minimal_at(0);
    in.forced_slots = true;
    check_eq(pos2gpu::minimum_host_ram_for_temp_space(in, UINT64_MAX, false), kMinNeed - kTable8 - kTable4,
             "no writable mapping: Minimal can stream both tables with a fixed drain");
    std::vector<pos2gpu::SpillSpaceRequest> const peers{{3, false}, {4, true}, {2, true}};
    check(pos2gpu::share_spill_space(peers, 0) == std::vector<uint64_t>{0, 0, 0},
          "full shared volume: no worker receives scratch");
    check(pos2gpu::share_spill_space(peers, 7) == std::vector<uint64_t>{1, 4, 2},
          "shared scratch: required extents precede optional overlap and never reuse space");
    check(pos2gpu::share_spill_space(peers, 12) == std::vector<uint64_t>{4, 5, 3},
          "shared scratch: keep room for every preferred plan when it fits");
}

void test_minimal_scratch_grants()
{
    auto in = minimal_at(0);
    in.cap_entries = 8;          // 64-byte T3 and fragment tables, 32-byte X-bits
    in.host_required = 512;
    in.budget = 288;
    auto other = in;
    other.budget = 352;
    auto const shares = pos2gpu::share_spill_space({{96, true, in}, {96, true, other}}, 128, false);
    check_eq(shares[0], 96, "first required worker receives both streamed tables");
    check_eq(shares[1], 32, "second worker receives the remaining scratch");

    for (auto space : shares) {
        auto const floor = pos2gpu::minimum_host_ram_for_temp_space(in, space, false);
        in.budget = floor;
        auto const plan = pos2gpu::plan_host_ram_spill(in, space, false);
        check_eq(floor, in.host_required - space - 2 * 64, "admission credits streamed tables and two released slots");
        check(plan.meets_budget && plan.tables.h_t2_xbits && !plan.tables.h_frags &&
              plan.tables.h_t3 == (space == 96), "worker selects the supported tables that fit its share");
        check_eq(plan.pinned_slots, 1, "worker keeps one drain slot at the floor");
        check_eq(plan.spilled_bytes, space, "worker reserves only its own scratch");
        check_eq(plan.reclaimable, 0, "retained fragment merge has no mapped RSS credit");
        --in.budget;
        check(!pos2gpu::plan_host_ram_spill(in, space, false).meets_budget, "worker rejects one byte below the admitted floor");
    }
    in.budget = 352;
    check(!pos2gpu::plan_host_ram_spill(in, 31, false).meets_budget, "partial X-bits extent cannot earn host credit");
    in.forced_slots = true;
    check(!pos2gpu::plan_host_ram_spill(in, 32, false).meets_budget, "a constrained worker retains an explicit drain depth");

    // With two fixed drain slots, the initial host split asks Compact for
    // only X-bits. Giving it a second extent can keep a stream-only Minimal
    // worker admitted when that worker needs more of the shared host RAM.
    in.pinned_slots = 2;
    in.budget = 320;
    auto compact = in;
    compact.tier_tiled_gather = false;
    compact.budget = 416;
    auto request = [](auto const& host) {
        return pos2gpu::SpillSpaceRequest{pos2gpu::plan_host_ram_spill(host, 160, false).spilled_bytes, true, host};
    };
    check_eq(request(compact).bytes, 32, "Compact's first grant needs one extent");
    auto const balanced = pos2gpu::share_spill_space({request(in), request(compact)}, 160, false);
    check(balanced == std::vector<uint64_t>{96, 64}, "shared spare scratch funds Compact's second extent");
    check_eq(pos2gpu::minimum_host_ram_for_temp_space(in, balanced[0], false) +
             pos2gpu::minimum_host_ram_for_temp_space(compact, balanced[1], false), in.budget + compact.budget,
             "both workers fit after reassigning their host grants");
}

} // namespace

int main()
{
    // Minimum admission runs one GPU, in selection order. Every table in
    // that tier's full plan must fit, even when a partial plan would use less.
    {
        auto const mapped = minimal_at(0);
        auto stream = mapped;
        stream.tier_tiled_gather = false;
        auto const plain = plain_at(0);
        std::array plans{pos2gpu::plan_host_ram_spill(mapped), pos2gpu::plan_host_ram_spill(stream),
                         pos2gpu::plan_host_ram_spill(plain)};
        auto first = [&](uint64_t bytes, bool can_map) {
            return std::find_if(plans.begin(), plans.end(), [&](auto const& plan) {
                return plan.fits_temp_space(bytes, can_map);
            }) - plans.begin();
        };
        auto const stream_extent = plans[1].spilled_bytes;
        check_eq(first(plans[0].spilled_bytes, true), 0, "min device: first full mapped extent fits exactly");
        check(!plans[0].fits_temp_space(plans[0].spilled_bytes - 1, true), "min device: partial mapped layout cannot qualify");
        check_eq(first(stream_extent, false), 1, "min device: stream-only scratch admits the next GPU");
        check_eq(first(stream_extent - 1, false), 2, "min device: partial stream layout yields to the RAM-only GPU");
        check_eq(first(0, false), 2, "min device: RAM-only GPU needs no scratch");
    }

    // The group adapter uses the RAM-only one-output floor. Every tier keeps
    // its working tables and the complete fixed/runtime and writer allowances.
    {
        uint64_t const writer = (uint64_t(1) << (28 - 6)) * 32;
        for (unsigned bytes_per_entry : {24u, 52u, 68u, 80u}) {
            pos2gpu::HostRamSpillInputs in{};
            in.cap_entries = kCap;
            in.host_required = kCap * bytes_per_entry + kFixed + writer;
            in.baseline_slots = 3;
            in.forced_slots = true;
            auto const retained_tables = kCap * (bytes_per_entry - 3 * sizeof(uint64_t));
            for (int outputs : {1, 3}) {
                in.pinned_slots = outputs;
                in.budget = retained_tables + outputs * kTable8 + kFixed + writer;
                auto const plan = pos2gpu::plan_host_ram_spill(in, false);
                check_eq(plan.resident, in.budget, "fixed output count preserves tier working tables and writer");
                check(plan.meets_budget && !plan.spilled_bytes, "group output budget never needs a disk route");
                --in.budget;
                check(!pos2gpu::plan_host_ram_spill(in, false).meets_budget,
                      "group output budget refuses one byte below its complete resident floor");
            }
        }
    }

    test_ram_only_and_temp_space();
    test_minimal_scratch_grants();
    // At the one-worker ceiling, outside allocations shrink the physical
    // headroom first. Severe pressure may exhaust it, and can later relent.
    using pos2gpu::cpu::live_worker_budget;
    check_eq(live_worker_budget(800, 100, 1200, 900), 100, "CPU process cap survives external allocations with headroom");
    check_eq(live_worker_budget(800, 100, 1200, 450), 50, "CPU worker sees physical pressure below the cap");
    check_eq(live_worker_budget(800, 100, 1200, 390), 0, "CPU physical budget saturates at zero");
    check_eq(live_worker_budget(800, 1000, 1200, 1300), 900, "CPU worker can use returned physical capacity");
    test_tier_gating();
    test_fits_without_spilling();
    test_output_overlap_and_scratch_cost();
    test_measured_publication();
    test_min_takes_everything();
    test_mmap_class_accounting();
    test_unreachable_budget();
    test_floor_is_budget_independent();
    test_forced_slots();
    test_no_underflow();
    test_k28_tiny_ladder();
    test_traffic_estimate();

    if (failures) {
        std::printf("\n%d FAILURE(S)\n", failures);
        return 1;
    }
    std::printf("\nAll host-RAM spill policy checks passed.\n");
    return 0;
}
