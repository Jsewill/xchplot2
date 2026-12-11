#include "host/GroupFarmReplotResources.hpp"
#include <iostream>
#ifndef _WIN32
#include <sys/resource.h>
#endif
using namespace group_grow;
using namespace group_grow::farm;
namespace fs = std::filesystem;
template<class Function> void rejects(Function action, char const* message)
{ bool caught = false; try { action(); } catch (std::exception const&) { caught = true; } require(caught, message); }
Demand service(std::string resource, uint64_t work = 100)
{ Demand d; d.resource = std::move(resource); d.required_units = 1; d.work_us = work; d.period_us = 10000000; d.deadline_us = 1000000; d.bounded = true; return d; }
Demand memory(uint64_t amount)
{ Demand d; d.resource = "ram"; d.transient_units = amount; d.bounded = true; return d; }
int main() try
{
    {
        std::vector<pos2gpu::GpuDeviceInfo> devices(3);
        for (size_t i = 0; i < devices.size(); ++i)
        { devices[i].id = i; devices[i].physical_identity = "pci-fixture-" + std::to_string(i); devices[i].auto_dispatchable = true; }
        pos2gpu::GroupOptions selected; selected.replot_gpu_devices = {{0, "tiny", {}}, {2, "compact", {}}};
        bind_replot_gpu(selected, devices, [&](auto const& physical) { return physical == devices[2].physical_identity; });
        require(selected.device == 2 && selected.tier == "compact", "migration lost its reviewed GPU or selected tier");
        rejects([&] { bind_replot_gpu(selected, devices, [&](auto const& physical) { return physical == devices[1].physical_identity; }); },
            "migration ran on an unselected physical GPU");
        devices[2].auto_dispatchable = false; devices[2].requires_explicit_index = true;
        pos2gpu::GroupOptions automatic;
        auto const reviewed = [&](auto const& physical) { return physical == devices[2].physical_identity; };
        rejects([&] { bind_replot_gpu(automatic, devices, reviewed); }, "automatic migration selected a GPU requiring an explicit index");
        bind_replot_gpu(selected, devices, reviewed);
        require(selected.device == 2, "an explicitly selected and reviewed GPU lost its binding");
        bool waiting = false;
        try { bind_replot_gpu(selected, devices, [](auto const&) { return false; }); }
        catch (ReplotResourcesUnavailable const&) { waiting = true; }
        require(waiting, "a missing reviewed GPU became spare compute on another card");
    }
    auto const host = profile_detail::host_name(); auto const cpus = profile_detail::logical_cpus();
    // A CPU quota limits throughput. The declared phase envelopes cover every
    // lane on which the controller, solver and retained GPU threads can run.
    auto const affinity = profile_detail::affinity_cpus();
    require(!host.empty() && cpus, "fixture cannot identify actual execution host/affinity");
    auto const directory = fs::temp_directory_path() / ("xchplot2-replot-resources-" + std::to_string(Clock::now().time_since_epoch().count()));
    fs::create_directory(directory);
    struct Remove { fs::path path; ~Remove() { std::error_code error; fs::remove_all(path, error); } } remove{directory};
    auto const device = storage_device(directory); auto const disk = replot_storage_id(device);
    Profile profile; profile.source = "declared-test-envelopes"; profile.producer = "fixture";
    Resource cpu; cpu.id = "cpu"; cpu.host = host; cpu.kind = ResourceKind::cpu; cpu.capacity = affinity; cpu.capacity_known = true; cpu.conditional_shared = true;
    Resource ram; ram.id = "ram"; ram.host = host; ram.kind = ResourceKind::host_memory;
    ram.capacity = profile_detail::available_memory(); ram.capacity_known = true;
    Resource storage; storage.id = disk; storage.host = host; storage.kind = ResourceKind::storage; storage.capacity = 1;
    storage.capacity_known = storage.conditional_shared = true;
    if (device.drives.empty()) storage.aliases = {"storage:unknown:" + host};
    else for (auto const& drive : device.drives) storage.aliases.push_back("drive:" + drive);
    Resource controller; controller.id = "controller"; controller.host = host; controller.kind = ResourceKind::controller;
    controller.capacity = 1; controller.capacity_known = controller.conditional_shared = true;
    profile.resources = {cpu, ram, storage, controller};
    constexpr uint64_t mib = 1024 * 1024;
    require(ram.capacity > 64 * mib, "fixture cannot admit its bounded local-memory envelope");
    Workload old; old.id = "legacy"; old.format = "chiapos-v1"; old.decoder = "declared-decoder"; old.decoder_version = "fixture";
    old.backend = "cpu"; old.pool_difficulty = "declared"; old.source = "declared-test-only-not-hardware-measurement";
    old.cost = CostKind::serialized; old.bounded = old.scope_complete = true; old.plot_count = 1;
    old.quality_burst = old.future_quality_burst = 1; old.proof_burst = old.future_proof_burst = 2;
    old.deadline_us = 1000000; old.period_us = 10000000;
    for (auto const& id : {std::string("cpu"), disk, std::string("controller")})
    { Use u; u.resource = id; u.required_units = 1; u.quality_us = 100; u.proof_us = 100; u.blocking_us = 100; old.uses.push_back(u); }
    Use held; held.resource = "ram"; held.resident_units = mib; held.transient_units = mib; old.uses.push_back(held); profile.workloads = {old};
    auto& native = profile.native; native.bounded = native.scope_complete = native.covers_future_filter = native.phase_totals_include_controller = true;
    native.host = host; native.k = 18; native.strength = 2; native.reader = "stateless"; native.backend = "cpu"; native.engine = "reference";
    native.max_ram_bytes = 16 * mib; native.max_cpu_threads = cpus; native.max_batch_members = 1; native.max_group_members = 1;
    native.max_construction_us = native.max_verification_us = 100000; native.output_resources = {disk};
#if defined(__linux__) || defined(_WIN32)
    native.verification_cpu_threads = 1;
#endif
    native.construction = {service("cpu"), memory(18 * mib), service(disk), service("controller")};
    native.verification = native.construction; native.supervision = {service("cpu"), memory(10 * mib), service(disk), service("controller")};
    native.construction[0].required_units = native.supervision[0].required_units = std::min<uint64_t>(affinity, 2);
    native.verification[0].required_units = std::min<uint64_t>(affinity, (native.verification_cpu_threads ? native.verification_cpu_threads : affinity) + 1);
    NativeCohort cohort; cohort.max_members = 2;
    cohort.new_farming = {service("cpu"), memory(mib), service(disk), service("controller")};
    cohort.proof_reserve = cohort.new_farming; native.cohorts = {cohort};
    FarmingState state; state.fixed_extent = true; state.config.k = 18; state.config.strength = 2;
    FarmingDirectory destination; destination.directory = file_io::path_text(directory); destination.filesystem = device.filesystem;
    destination.directory_identity = farming_directory_identity(directory); destination.layout.files = 2; destination.layout.total_members = 2;
    destination.layout.group_members = 1; destination.layout.fixed_members = true; destination.storage.capacity_bytes = 1024 * mib;
    state.directories = {destination};
    pos2gpu::GroupOptions args; args.backend = "cpu"; args.construction = "reference"; args.workers = 1; args.max_ram = 16 * mib; args.batch = 65535; args.compute_mode = "off";
    ReplotSupervision supervision{mib, 8 * mib, 1, 100000}; supervision.source_roots = {directory}; native.source_resources = {disk};
    auto request = replot_native_request(args, profile, state, {}, 0, 16 * mib, supervision);
    {
        auto many = state; auto selected = args; auto budget = supervision; auto declared = profile;
        declared.native.scratch_resources = {disk};
        many.directories.clear(); budget.source_roots.clear();
        for (unsigned i = 0; i < 129; ++i)
        {
            auto const path = directory / std::to_string(i); fs::create_directory(path);
            auto lane = destination; lane.directory = file_io::path_text(path); lane.directory_identity = farming_directory_identity(path);
            if (i) { lane.layout = {}; lane.layout.schedule = i; }
            many.directories.push_back(std::move(lane)); budget.source_roots.push_back(path); selected.temporary.push_back(path);
        }
        auto check = [&]
        {
            auto const mapped = replot_native_request(selected, declared, many, {}, 0, 16 * mib, budget);
            require(mapped.output_resources == native.output_resources && mapped.source_resources == native.source_resources &&
                mapped.scratch_resources == declared.native.scratch_resources, "many plot directories multiplied or lost shared physical storage");
        };
        check();
        auto const ordinary = replot_native_farming_assessment(state, 64 * mib);
        auto const expanded = replot_native_farming_assessment(many, 64 * mib);
        require(expanded.feasible == ordinary.feasible && expanded.response_bound_seconds == ordinary.response_bound_seconds,
            "empty directories sharing the same storage changed the fixed farming forecast");
        fs::remove(budget.source_roots.back()); budget.allow_missing_roots = true; check();
#ifndef _WIN32
        auto const observed = scan_farm_inventory(std::span(budget.source_roots).first(1)).roots.front();
        rlimit original{}; require(!getrlimit(RLIMIT_NOFILE, &original), "cannot inspect fixture open-file limit");
        auto reduced = original; reduced.rlim_cur = std::min<rlim_t>(32, original.rlim_cur);
        require(!setrlimit(RLIMIT_NOFILE, &reduced), "cannot limit fixture descriptors");
        std::vector<inventory_detail::Handle> held;
        while (true)
        {
            int fd = ::dup(STDERR_FILENO);
            if (fd < 0) break;
            held.emplace_back(fd);
        }
        bool limit = false;
        try { (void)replot_root_available(observed); }
        catch (inventory_detail::OpenFileLimit const& error) {
            auto const message = std::string_view(error.what());
            limit = message.find("ulimit -Sn") != message.npos && message.find(observed.path) != message.npos;
        }
        held.clear(); require(!setrlimit(RLIMIT_NOFILE, &original), "cannot restore fixture descriptor limit");
        require(limit && replot_root_available(observed), "descriptor shortage was reported as an unavailable migration drive");
#endif
    }
    auto filtered = args; filtered.destination_temp = device.rotating ? "ssd" : "hdd";
    require(replot_native_request(filtered, profile, state, {}, 0, 16 * mib, supervision).scratch_resources.empty(),
        "migration reserved scratch on a destination excluded by its media policy");
    {
        auto automatic = profile; automatic.native.compute_owner_identity = "enrolled-owner";
        auto resolved = args; resolved.pool_codec_auto = true; resolved.pool_codec_ram = 96 * mib;
        configure_adaptive_resources(automatic, resolved, state.config);
        uint64_t held = 0;
        for (auto const& demand : automatic.native.compute_services) if (demand.resource == "ram")
            held += demand.resident_units + demand.transient_units;
        require(held == pos2gpu::ComputeSession::memory_bytes + resolved.pool_codec_ram,
            "automatic setup re-estimated an already resolved codec partition from the remaining owner budget");
        resolved.pool_broker = "127.0.0.1:18444"; resolved.automatic_compute = true; resolved.pool_codec_ram = 192 * mib;
        resource_detail::Graph graph(automatic);
        require(!replot_codec_ram(automatic, graph, resolved), "automatic migration charged a codec without a reviewed encoder");
        ComputeWorkerEnvelope worker; worker.allowed_kinds = compute_encode; automatic.native.compute_workers.push_back(worker);
        auto resumed = request; resumed.compute_codec_ram_bytes = replot_codec_ram(automatic, graph, resolved);
        require(resumed.compute_codec_ram_bytes == 96 * mib && replot_execution_options(resolved, resumed).pool_codec_ram == 96 * mib,
            "resumed migration exceeded the reviewed codec partition when live RAM grew");
        resolved.pool_codec_ram = 32 * mib;
        require(replot_codec_ram(automatic, graph, resolved) == 32 * mib, "reviewed codec partition raised a smaller live allocation");
        resolved.pool_codec_auto = false; resolved.pool_codec_ram = 192 * mib;
        require(replot_codec_ram(automatic, graph, resolved) == resolved.pool_codec_ram, "reviewed admission lost an explicit codec request");
    }
    for (bool compute : {false, true}) for (uint64_t lanes : {1, 2, 3, 4, 5, 6, 8})
    {
        auto automatic = profile; automatic.adaptive = true; automatic.workloads.clear();
        automatic.resources[0].capacity = lanes; automatic.resources[0].conditional_shared = false;
        automatic.resources[1].capacity = 2 * 1024 * mib;
        auto& native = automatic.native; native.max_cpu_threads = std::max(uint64_t(1), lanes / 2);
        Demand farming; farming.resource = "cpu"; farming.reserved_units = std::max(uint64_t(1), lanes / 4); farming.bounded = true;
        native.cohorts.front().new_farming = {farming, memory(256 * mib)};
        native.cohorts.front().proof_reserve.clear();
        auto maximum = request; maximum.cpu_affinity_lanes = lanes; maximum.cpu_threads = native.max_cpu_threads;
        maximum.adaptive_resources = true; maximum.verification_cpu_threads = 1;
        if (compute)
        {
            native.compute_owner_identity = native.compute_broker_identity = std::string(64, 'a');
            native.compute_broker_host = host;
            auto broker = farming; broker.reserved_units = 1;
            native.compute_services = {broker, memory(pos2gpu::ComputeSession::memory_bytes)};
            ComputeWorkerEnvelope worker; worker.tls_identity = std::string(64, 'b'); worker.host = host;
            worker.cpu_threads = lanes; worker.slots = 1; worker.host_bytes = 1024 * mib;
            worker.standing_host_bytes = 128 * mib; worker.allowed_kinds = compute_generate_cpu;
            auto executor = broker; executor.reserved_units = lanes;
            auto resident = memory(worker.host_bytes - worker.standing_host_bytes); resident.resident_units = worker.standing_host_bytes;
            worker.reservation = {executor, resident}; native.compute_workers = {worker};
            maximum.compute_enabled = maximum.compute_offer_owned = true;
            maximum.compute_offer_identity = worker.tls_identity; maximum.compute_offer_backend = "cpu";
            maximum.compute_offer_ram_bytes = 256 * mib; maximum.compute_offer_cpu_threads = 1;
            maximum.compute_session_ram_bytes = pos2gpu::ComputeSession::memory_bytes;
        }
        auto const room = replot_local_resources(automatic, maximum, 2 * 1024 * mib, lanes);
        require(room.ram_bytes == maximum.ram_bytes && room.cpu_threads && room.cpu_threads <= native.max_cpu_threads,
            "small-host automatic allocation lost its native owner beside the local compute services");
        if (compute && lanes <= 5) require(room.cpu_threads == 1, "small-host compute sharing enabled producer fanout");
        if (!compute && lanes == 5) require(room.cpu_threads == 2, "compute sharing reduced an ordinary native CPU partition");
        auto selected = maximum; selected.ram_bytes = room.ram_bytes; selected.cpu_threads = room.cpu_threads;
        for (auto phase : {std::pair{true, false}, {false, true}, {false, false}})
        {
            auto const stage = replot_stage(automatic, selected, {}, 0, phase.first, phase.second, false);
            auto const assessed = assess_stage(automatic, stage);
            require(assessed.feasible, "small-host allocation and phase assessment disagree about compute service sharing");
            auto const held = std::find_if(assessed.margins.begin(), assessed.margins.end(),
                [](auto const& margin) { return margin.resource == "ram"; });
            require(held != assessed.margins.end() && held->occupied_units >= farming_health_memory_bytes + 256 * mib,
                "CPU sharing released health or farming memory");
            auto shortage = automatic; shortage.resources[1].capacity = held->occupied_units - 1;
            require(!assess_stage(shortage, stage).feasible, "CPU sharing admitted a physical RAM shortage");
        }
    }
    {
        ReplotVerification sampled{ReplotVerificationMode::sampled, 1, 3};
        require(replot_requires_proof(sampled, 0) && !replot_requires_proof(sampled, 1) && replot_requires_proof(sampled, 2) &&
            !replot_requires_proof(sampled, 3) && replot_requires_proof(sampled, 5), "saved proof schedule changed its global group ordinals");
        require(replot_requires_proof(replot_verification_policy({}), 0) &&
            !replot_requires_proof(ReplotVerification{}, 0), "legacy absence and explicit structural policy were conflated");
        rejects([&] { validate_replot_verification({ReplotVerificationMode::sampled}); }, "empty proof sample schedule accepted");
        rejects([&] { validate_replot_verification({ReplotVerificationMode::strict, 1}); }, "strict mode ignored a sample schedule");
        require(replot_verification_retry_delay(profile.gate, 0) == profile.gate.recovery_hold_ms &&
            replot_verification_retry_delay(profile.gate, profile.gate.max_age_ms) == profile.gate.max_age_ms,
            "verification retries lost their reviewed cooldown or maximum");
        auto exhausted = profile.gate; exhausted.recovery_hold_ms = 0; exhausted.max_age_ms = 1;
        require(replot_verification_retry_delay(exhausted, 0) == 1 && replot_verification_retry_delay(exhausted, UINT64_MAX) == 1,
            "verification retry cooldown overflowed or spun with a zero recovery hold");
    }
    {
        ReplotReview review; review.farm = state; review.inventory_json = review.resources_json = "resource-fixture";
        review.farm.fingerprint = review.farm.seed = std::string(64, '0'); review.farm.farmer = std::string(96, '0'); review.farm.pool = std::string(64, '0');
        review.farm.job_id = std::string(64, 'a'); review.farm.directories[0].layout.families = 1;
        review.farm.estimate.feasible = true; review.farm.directories[0].layout.files = review.farm.directories[0].layout.total_members = 1;
        review.memory_limit_bytes = 64 * mib; review.sources = {0}; review.space.resize(1);
        ReplotBatch batch; batch.sources = 1; batch.final_bound_bytes = 1; review.batches = {batch};
        {
            auto const strict = replot_review_text(review);
            require(strict.starts_with("ordinary-group-replot-review-v1\n") && replot_review_text(parse_replot_review(strict, 64 * mib)) == strict,
                "legacy review bytes changed without prospective root ownership");
            inventory_detail::RootHandle pin(directory); auto const native = inventory_detail::stat(pin.handle);
            InventoryRoot owner{file_io::path_text(pin.path), farming_directory_identity(pin.path), storage_device(pin.path), uint64_t(native.st_dev), uint64_t(native.st_ino)};
            if (!file_io::capture_durable_identity(pin.handle.fd, &owner.durable))
            {
                auto prospective = review; prospective.owned_roots.push_back(owner); prospective.scratch_directories.push_back(owner.path);
                auto const text = replot_review_text(prospective);
                require(text.starts_with("ordinary-group-replot-review-v2\n") && replot_review_text(parse_replot_review(text, 64 * mib)) == text,
                    "migration root owner lost exact explicit scope or native evidence");
                auto invalid = prospective; invalid.owned_roots.push_back(owner);
                rejects([&] { (void)replot_review_text(invalid); }, "extra duplicate native root gained authority");
                invalid = prospective; invalid.owned_roots[0].storage.filesystem += "-changed";
                rejects([&] { (void)replot_review_text(invalid); }, "native root changed its stored destination storage association");
                invalid = prospective; invalid.scratch_directories.push_back(owner.path);
                rejects([&] { (void)replot_review_text(invalid); }, "duplicate reviewed scratch root gained authority");
                invalid = prospective; invalid.owned_roots[0].durable = {};
                rejects([&] { (void)replot_review_text(invalid); }, "new root schema emitted without prospective native evidence");
            }
        }
        ReplotJournal journal; journal.review_digest = std::string(64, 'a'); journal.farm = review.farm;
        journal.phase = ReplotPhase::replacing; journal.retirements = {{ReplotRetirement::active, false}};
        FarmInventory inventory; InventoryPlot source; source.workload_id = "legacy"; source.header_validated = true;
        source.identity.allocated_bytes = 64; source.identity.links = 1; inventory.plots = {source};
        {
            auto structural = review; structural.verification = ReplotVerification{};
            auto const text = replot_review_text(structural);
            require(text.starts_with("ordinary-group-replot-review-v3\n") && replot_review_text(parse_replot_review(text, 64 * mib)) == text,
                "explicit structural policy lost its canonical review representation");
            structural.gplot_publications = true;
            for (bool batch_names : {false, true}) for (bool directory : {false, true})
            {
                structural.batch_publications = batch_names; structural.directory_confirmation = directory;
                auto const current = replot_review_text(structural); auto parsed = parse_replot_review(current, 64 * mib);
                require(current.starts_with(batch_names ? "ordinary-group-replot-review-v6\n" : "ordinary-group-replot-review-v5\n") &&
                    parsed.gplot_publications && parsed.batch_publications == batch_names &&
                    parsed.directory_confirmation == directory && replot_review_text(parsed) == current, "current review lost its publication naming or confirmation policy");
            }
            auto const legacy_text = replot_review_text(review);
            ReplotRevalidation successor{legacy_text, review.inventory_json, review.resources_json, {}, std::string(64, 'a')};
            successor.verification = ReplotVerification{ReplotVerificationMode::sampled, 1, 3};
            auto const successor_text = replot_revalidation_text(successor);
            auto const parsed_successor = parse_replot_revalidation(successor_text, 64 * mib);
            require(successor_text.starts_with("ordinary-group-replot-revalidation-v3\n") &&
                parsed_successor.origin_review == legacy_text && parsed_successor.verification == successor.verification &&
                replot_revalidation_text(parsed_successor) == successor_text && replot_review_text(review) == legacy_text,
                "explicit successor changed its embedded origin or saved proof schedule");
            auto without_proof = profile; without_proof.native.verification.clear(); without_proof.native.max_verification_us = 0;
            without_proof.native.verification_cpu_threads = 0;
            auto const bounded = replot_native_request(args, without_proof, state, {}, 0, 16 * mib, supervision, false);
            require(bounded.verification_cpu_threads == 1 &&
                assess_replot_remaining(without_proof, bounded, inventory, structural, journal, {{"legacy", 1}}, 0).feasible,
                "routine structural policy required a migration proof service or inherited all CPU lanes");
            rejects([&] { (void)replot_stage(without_proof, bounded, {{"legacy", 1}}, 0, false, true, false); },
                "selected proof work silently downgraded without its reviewed envelope");
            structural.verification = ReplotVerification{ReplotVerificationMode::sampled, 0, 2};
            require(assess_replot_remaining(without_proof, bounded, inventory, structural, journal, {{"legacy", 1}}, 0).feasible,
                "unsampled group was charged for another group's proof");
            structural.verification = ReplotVerification{ReplotVerificationMode::sampled, 1, 0};
            rejects([&] { (void)assess_replot_remaining(without_proof, bounded, inventory, structural, journal, {{"legacy", 1}}, 0); },
                "selected initial sample omitted its required proof work");
            structural.verification = ReplotVerification{};
            auto sealed = journal; stream_state::Stamp stamp; stamp.bytes = 1; sealed.verified_stage = stamp;
            rejects([&] { validate_replot_progress(structural, sealed); }, "new policy stage accepted absent legacy-like proof evidence");
            sealed.full_proof_validated = false;
            auto const body = replot_journal_text(sealed);
            require(body.starts_with("ordinary-group-replot-journal-v4\n") && replot_journal_text(parse_replot_journal(body, 64 * mib)) == body,
                "structural completion lost its explicit false evidence");
            auto changed = sealed; ++changed.revision; changed.parent_digest = stream_state::digest(body); changed.full_proof_validated = true;
            require(!valid_replot_revision(sealed, changed), "completed structural work was relabeled as a validated full proof");
            changed.full_proof_validated.reset();
            require(!valid_replot_revision(sealed, changed), "completed structural work dropped evidence into legacy proof semantics");
            ReplotReceipt receipt; receipt.review_digest = sealed.review_digest; receipt.candidates = 1; receipt.replacement = stamp;
            rejects([&] { validate_replot_receipt(structural, sealed.review_digest, 0, {}, receipt); },
                "new policy receipt accepted missing explicit verification evidence");
            receipt.full_proof_validated = false;
            auto const receipt_body = replot_receipt_text(receipt);
            require(receipt_body.starts_with("ordinary-group-replot-receipt-v3\n") &&
                parse_replot_receipt(receipt_body).full_proof_validated == false && replot_receipt_text(parse_replot_receipt(receipt_body)) == receipt_body,
                "structural receipt claimed a positive full proof or lost canonical bytes");
            require(assess_replot_remaining(without_proof, bounded, inventory, structural, sealed, {{"legacy", 1}}, 0,
                ReplotVerification{ReplotVerificationMode::sampled, 1, 0}).feasible,
                "already completed sample was charged again in a stopped suffix");
            structural.canonical_publications = structural.batch_publications = true;
            auto large = structural;
            large.batches.front().final_bound_bytes = 8ULL * 1024 * mib;
            large.farm.directories.front().storage.read_bytes_per_second = 64 * mib;
            auto windows = bounded; windows.adapter_timeout_us = 30000000; windows.verification_us = 0;
            require(replot_verification_window(large, windows, 0, false, false) >= 8192ULL * 1000000,
                "large structural content scan inherited the RPC timeout");
            windows.verification_us = 60000000;
            rejects([&] { replot_verification_window(large, windows, 0, false, false); },
                "declared verifier deadline admitted an 8 GiB scan requiring at least 128 seconds");
            windows.verification_us = 180000000;
            require(replot_verification_window(large, windows, 0, false, false) == windows.verification_us,
                "sequential hashing exceeded the explicit verifier watchdog");
            auto bound = journal;
            bound.canonical_publications = bound.queued_publications = bound.bound_retirements = true;
            bound.unlink_protocol = ReplotUnlink::last_link;
            bound.completed_lanes.resize(bound.farm.directories.size());
            std::string const contents(65543, 'x');
            auto const path = directory / "digest-stage";
            std::ofstream(path, std::ios::binary) << contents;
            inventory_detail::RootHandle root(directory);
            inventory_detail::SourceHandle stage(root, "digest-stage");
            auto const digest = replot_content_digest(stage.handle.fd, contents.size());
            require(digest == stream_state::digest(contents), "sealed content digest omitted a block or final bytes");
            rejects([&] { replot_content_digest(stage.handle.fd, contents.size(), [] { return true; }); },
                "cancelled migration content scan completed");
            rejects([&] { replot_content_digest(stage.handle.fd, contents.size() - 1); }, "migration content scan accepted an incorrect size");
            rejects([&] { validate_replot_progress(structural, sealed); }, "content-identified review accepted an unbound legacy journal");
            auto verified = next_replot_revision(bound, stream_state::digest(replot_journal_text(bound)), [&](auto& state)
            { state.verified_stage = stamp; state.full_proof_validated = false; state.content_digest = digest; });
            validate_replot_progress(structural, verified);
            auto verified_body = replot_journal_text(verified);
            require(verified_body.starts_with("ordinary-group-replot-journal-v10\n") &&
                replot_journal_text(parse_replot_journal(verified_body, 64 * mib)) == verified_body, "verified stage lost its content digest after restart");
            verified_body.erase(verified_body.rfind(digest), digest.size());
            rejects([&] { parse_replot_journal(verified_body, 64 * mib); }, "verified stage accepted an empty content digest");
            rejects([&] { next_replot_revision(verified, stream_state::digest(replot_journal_text(verified)), [&](auto& state)
                { state.published = stamp; state.content_digest = std::string(64, 'a'); }); }, "publication substituted a different content digest");
            rejects([&] { validate_replot_receipt(structural, sealed.review_digest, 0, {}, receipt); }, "content-identified review accepted a legacy receipt");
            for (bool lane : {false, true})
            {
                receipt.content_digest = digest; receipt.lane_chain = lane;
                auto const content = replot_receipt_text(receipt);
                auto const parsed = parse_replot_receipt(content);
                require(parsed.lane_chain == lane && parsed.content_digest == digest && replot_receipt_text(parsed) == content,
                    "migration receipt lost its checked content or chain");
            }
            auto const destination = directory / "restored-bindings"; fs::create_directory(destination);
            auto const origin = stream_state::digest(replot_review_text(structural));
            auto const& job = bound.farm.job_id;
            FarmingReplotDirectory records(destination, job, true);
            auto restored = [&](char const* name) {
                { std::ofstream file(destination / name, std::ios::binary); file << contents; }
                inventory_detail::RootHandle parent(destination); inventory_detail::SourceHandle file(parent, name);
                ReplotRestoredBinding value{origin, job, digest, 0, stream_state::stamp(inventory_detail::stat(file.handle))};
                (void)file_io::capture_durable_identity(file.handle.fd, &value.replacement_identity);
                require(replot_content_digest(file.handle.fd, value.replacement.bytes) == digest, "restored test file differs from its seal");
                return value;
            };
            auto first = restored("first copy"), second = restored("second copy");
            auto load = [&] { return load_replot_restored_binding(records, origin, job, 0, digest); };
            auto const public_body = replot_restored_binding_text(first);
            stream_state::atomic_save(destination / "restored-0", public_body + stream_state::digest(public_body) + '\n', false);
            require(!load(), "a public lookalike granted restored-file authority");
            save_replot_restored_binding(records, first, {}); auto previous = load();
            require(previous == first, "could not read exact first restore binding");
            auto const record_path = records.path / "restored-0"; auto const initial_stamp = stream_state::stamp(record_path);
            save_replot_restored_binding(records, first, {});
            require(stream_state::stamp(record_path) == initial_stamp, "retry rewrote its already confirmed binding");
            save_replot_restored_binding(records, second, previous); save_replot_restored_binding(records, second, previous);
            require(load() == second && first.replacement.inode != second.replacement.inode, "second restore did not replace the first file's identity");
            rejects([&] { save_replot_restored_binding(records, first, previous); }, "stale observation replaced a later restore");
            auto const other = stream_state::digest("unrelated assignment");
            rejects([&] { load_replot_restored_binding(records, other, job, 0, digest); }, "restored file belonged to another review");
            rejects([&] { load_replot_restored_binding(records, origin, other, 0, digest); }, "restored file belonged to another job");
            rejects([&] { load_replot_restored_binding(records, origin, job, 0, other); }, "restored file changed its original content");
            rejects([&] { load_replot_restored_binding(records, origin, job, 0, {}); }, "legacy receipt acquired restored-file authority");
            auto const record_body = replot_restored_binding_text(second); auto const checked = record_body + stream_state::digest(record_body) + '\n';
            stream_state::atomic_save(records.path / "restored-1", checked, false);
            rejects([&] { load_replot_restored_binding(records, origin, job, 1, digest); }, "copied binding changed its assigned batch");
            auto const alias = destination / "hard-linked-record"; std::error_code link_error;
            fs::create_hard_link(record_path, alias, link_error);
            if (!link_error) { rejects(load, "linked record granted restored-file authority"); fs::remove(alias); }
#ifndef _WIN32
            fs::permissions(record_path, fs::perms::group_read, fs::perm_options::add);
            rejects(load, "non-private record granted restored-file authority");
            fs::permissions(record_path, fs::perms::group_read, fs::perm_options::remove);
#endif
            stream_state::atomic_save(record_path, record_body + other + '\n');
            rejects(load, "corrupt restore checksum granted file authority");
            rejects([&] { save_replot_restored_binding(records, first, second); }, "corrupt restore was overwritten");
            auto const malformed = record_body + "extra\n";
            stream_state::atomic_save(record_path, malformed + stream_state::digest(malformed) + '\n');
            rejects(load, "valid checksum admitted trailing restore data");
        }
        {
            auto queued_review = review; queued_review.verification = ReplotVerification{};
            queued_review.farm.directories[0].layout.files = queued_review.farm.directories[0].layout.total_members = 2;
            queued_review.sources = {0, 1}; auto next_batch = batch; next_batch.ordinal = 1; next_batch.first_source = 1;
            queued_review.batches.push_back(next_batch);
            auto head = journal; head.farm = queued_review.farm;
            auto advance = [&](ReplotJournal const& before, auto change)
            { return next_replot_revision(before, stream_state::digest(replot_journal_text(before)), change); };
            auto pending = advance(head, [&](auto& state)
            { state.queued_publications = true; ReplotQueuedOutput output; output.batch = 1; output.retirements.resize(1); state.queued.push_back(output); });
            require(replot_journal_text(pending).starts_with("ordinary-group-replot-journal-v5\n") &&
                replot_journal_text(parse_replot_journal(replot_journal_text(pending), 64 * mib)) == replot_journal_text(pending),
                "durable queued publication lost its reservation across restart");
            validate_replot_progress(queued_review, pending);
            auto invalid = pending; invalid.queued.push_back(invalid.queued.front());
            rejects([&] { validate_replot_journal(invalid); }, "duplicate queued output acquired construction authority");
            invalid = pending; invalid.queued.resize(replot_pending_output_limit);
            rejects([&] { validate_replot_journal(invalid); }, "queued output count escaped its durable bound");
            {
                auto old = advance(pending, [&](auto& state) { state.completed_lanes.resize(state.farm.directories.size()); });
                old = advance(old, [](auto& state) { state.queued[0].retirements[0] = {ReplotRetirement::claim_intent, true}; });
                auto const old_text = replot_journal_text(old); old = parse_replot_journal(old_text, 64 * mib);
                require(old_text.starts_with("ordinary-group-replot-journal-v6\n") && replot_journal_text(old) == old_text,
                    "legacy pending claim changed its canonical parent digest");
                auto const first = std::string(64, 'a'), second = std::string(64, 'b');
                auto old_claim = advance(old, [](auto& state) { state.queued[0].retirements[0].state = ReplotRetirement::claimed; });
                old_claim = advance(old_claim, [](auto& state) { state.bound_retirements = true; });
                rejects([&] { (void)advance(old_claim, [](auto& state) { state.queued[0].retirements[0].state = ReplotRetirement::retired; }); },
                    "legacy claimed record credited missing names without directory evidence");
                rejects([&] { (void)advance(old_claim, [&](auto& state) { state.queued[0].retirements[0].directory_binding = first; }); },
                    "legacy claimed revision attached a new binding after the rename");
                (void)advance(old_claim, [&](auto& state) { state.queued[0].retirements[0] = {ReplotRetirement::claim_intent, true, first}; });
                auto bound = advance(old, [](auto& state) { state.bound_retirements = true; });
                rejects([&] { (void)advance(bound, [](auto& state) { state.queued[0].retirements[0].state = ReplotRetirement::claimed; }); },
                    "legacy queued claim advanced without its original directories");
                bound = advance(bound, [&](auto& state) { state.queued[0].retirements[0].directory_binding = first; });
                rejects([&] { (void)advance(bound, [&](auto& state) { state.queued[0].retirements[0] = {ReplotRetirement::claimed, true, second}; }); },
                    "queued retirement replaced its directory binding at rename");
                bound = advance(bound, [](auto& state) { state.queued[0].retirements[0].state = ReplotRetirement::claimed; });
                rejects([&] { (void)advance(bound, [&](auto& state) { state.retirements[0] = {ReplotRetirement::claim_intent, true}; }); },
                    "new early-deletion intent omitted its directory binding");
                bound = advance(bound, [&](auto& state) { state.retirements[0] = {ReplotRetirement::claim_intent, true, second}; });
                auto const body = replot_journal_text(bound); bound = parse_replot_journal(body, 64 * mib);
                require(body.starts_with("ordinary-group-replot-journal-v7\n") && replot_journal_text(bound) == body &&
                    bound.retirements[0].directory_binding == second && bound.queued[0].retirements[0].directory_binding == first,
                    "pending active and queued directory bindings did not survive restart");
                rejects([&] { (void)advance(bound, [&](auto& state) { state.retirements[0].directory_binding = first; }); },
                    "active intent rebound the directories before rename");
                auto recorded = advance(bound, [](auto& state) { state.unlink_protocol = ReplotUnlink::replacement; });
                rejects([&] { (void)advance(recorded, [](auto& state) { state.queued[0].retirements[0] = {ReplotRetirement::retired, true}; }); },
                    "queued claim credited an unlink absent from its journal");
                rejects([&] { (void)advance(recorded, [](auto& state) { state.retirements[0].unlink = ReplotUnlink::replacement; }); },
                    "unmoved source acquired unlink evidence");
                recorded = advance(recorded, [](auto& state) { state.queued[0].retirements[0].unlink = ReplotUnlink::replacement; });
                auto const witnessed = replot_journal_text(recorded);
                recorded = parse_replot_journal(witnessed, 64 * mib);
                require(witnessed.starts_with("ordinary-group-replot-journal-v8\n") && replot_journal_text(recorded) == witnessed &&
                    recorded.queued[0].retirements[0].unlink == ReplotUnlink::replacement, "legacy queued replacement observation did not survive restart");
                (void)advance(recorded, [](auto& state) { state.queued[0].retirements[0] = {ReplotRetirement::retired, true}; });
                // A v8 coordinator may have issued weak observations in both lanes.
                recorded = advance(recorded, [](auto& state) { state.retirements[0].state = ReplotRetirement::claimed; });
                recorded = advance(recorded, [](auto& state) { state.retirements[0].unlink = ReplotUnlink::replacement; });
                rejects([&] { (void)advance(recorded, [](auto& state) {
                    state.unlink_protocol = ReplotUnlink::last_link;
                    state.queued[0].retirements[0].unlink = ReplotUnlink::last_link;
                }); }, "upgrading the journal silently converted a pending replacement into last-link evidence");
                recorded = advance(recorded, [](auto& state) { state.unlink_protocol = ReplotUnlink::last_link; });
                recorded = advance(recorded, [](auto& state) { state.retirements[0].unlink = ReplotUnlink::last_link; });
                auto const attested = replot_journal_text(recorded);
                recorded = parse_replot_journal(attested, 64 * mib);
                require(attested.starts_with("ordinary-group-replot-journal-v9\n") && attested == replot_journal_text(recorded) &&
                    recorded.retirements[0].unlink == ReplotUnlink::last_link && recorded.queued[0].retirements[0].unlink == ReplotUnlink::replacement,
                    "last-link attestation changed another candidate's historical evidence");
                rejects([&] { (void)advance(recorded, [](auto& state) { state.queued[0].retirements[0] = {ReplotRetirement::retired, true}; }); },
                    "a historical replacement retired another pending source after protocol upgrade");
                (void)advance(recorded, [](auto& state) { state.retirements[0] = {ReplotRetirement::retired, true}; });
                bound = advance(bound, [](auto& state) { state.queued[0].retirements[0] = {ReplotRetirement::retired, true}; });
                bound = advance(bound, [](auto& state) { state.retirements[0].state = ReplotRetirement::claimed; });
                bound = advance(bound, [](auto& state) { state.retirements[0] = {ReplotRetirement::retired, true}; });
                rejects([&] { (void)advance(bound, [](auto& state) { state.bound_retirements = false; }); },
                    "completed sources reverted their journal to unbound retirement");
            }
            pending = advance(pending, [&](auto& state) { state.queued[0].retirements[0] = {ReplotRetirement::claim_intent, true}; });
            pending = advance(pending, [&](auto& state) { state.queued[0].retirements[0].state = ReplotRetirement::claimed; });
            pending = advance(pending, [&](auto& state) { state.queued[0].retirements[0].state = ReplotRetirement::retired; });
            require(parse_replot_journal(replot_journal_text(pending), 64 * mib).queued[0].retirements[0].predelete,
                "queued early retirement lost its outstanding debt on restart");
            stream_state::Stamp stamp; stamp.inode = stamp.bytes = 1;
            pending = advance(pending, [&](auto& state) { auto& output = state.queued[0]; output.verified_stage = stamp; output.full_proof_validated = false; });
            pending = advance(pending, [&](auto& state) { state.queued[0].published = stamp; });
            require(parse_replot_journal(replot_journal_text(pending), 64 * mib).queued[0].published == stamp,
                "queued renamed publication lost its exact durable stamp");
            invalid = pending; ++invalid.revision; invalid.parent_digest = stream_state::digest(replot_journal_text(pending));
            invalid.queued[0].published->inode = 2;
            require(!valid_replot_revision(pending, invalid), "queued publication accepted a different native object after restart");
            invalid = pending; ++invalid.revision; invalid.parent_digest = stream_state::digest(replot_journal_text(pending)); invalid.queued.clear();
            require(!valid_replot_revision(pending, invalid), "queued authority disappeared before exact cursor adoption");
            pending = advance(pending, [&](auto& state) { state.verified_stage = stamp; state.full_proof_validated = false; });
            pending = advance(pending, [&](auto& state) { state.published = stamp; });
            ReplotReceipt receipt{pending.review_digest, {}, 0, 0, 1, stamp, {}, false};
            rejects([&] { auto state = pending; complete_replot_batch(queued_review, receipt, stream_state::digest(replot_receipt_text(receipt)), state); },
                "queued publication allowed receipt advancement before first-directory readiness");
            pending = advance(pending, [&](auto& state) { state.ready = stamp; });
            pending = advance(pending, [&](auto& state) { state.retirements[0] = {ReplotRetirement::claim_intent, false}; });
            pending = advance(pending, [&](auto& state) { state.retirements[0].state = ReplotRetirement::claimed; });
            pending = advance(pending, [&](auto& state) { state.retirements[0].state = ReplotRetirement::retired; });
            pending = advance(pending, [&](auto& state) { complete_replot_batch(queued_review, receipt, stream_state::digest(replot_receipt_text(receipt)), state); });
            auto adopted = advance(pending, [&](auto& state)
            { auto const output = state.queued.front(); state.verified_stage = output.verified_stage; state.published = output.published;
              state.full_proof_validated = output.full_proof_validated; state.retirements = output.retirements; state.queued.clear(); });
            require(adopted.batch == 1 && adopted.queued.empty() && adopted.published == stamp && !adopted.ready &&
                adopted.retirements[0].state == ReplotRetirement::retired && adopted.retirements[0].predelete,
                "receipt cursor adoption lost verification, publication or bounded early-retirement debt");
            validate_replot_progress(queued_review, adopted);
            auto authority = advance(adopted, [&](auto& state) { state.authority_directory = file_io::path_text(directory);
                state.authority_identity = farming_directory_identity(directory); state.authority_host = host; state.authority_user = replot_authority_user(); state.authority_revision = state.revision; });
            require(parse_replot_journal(replot_journal_text(authority), 64 * mib).authority_identity == authority.authority_identity,
                "migration authority lost its native binding across restart");
            invalid = authority; ++invalid.revision; invalid.parent_digest = stream_state::digest(replot_journal_text(authority)); invalid.authority_directory.clear();
            require(!valid_replot_revision(authority, invalid), "migration reverted to drive-only authority after activation");
        }
        {
            auto independent_review = review; independent_review.verification = ReplotVerification{};
            independent_review.farm.directories.push_back(independent_review.farm.directories.front());
            auto& right = independent_review.farm.directories.back();
            right.directory += "-independent"; right.directory_identity += "-independent";
            right.layout.files = right.layout.total_members = right.layout.families = 5;
            independent_review.batches.clear(); independent_review.sources.clear(); independent_review.space.resize(2);
            for (uint64_t batch = 0; batch < 6; ++batch)
            {
                ReplotBatch assignment; assignment.lane = batch ? 1 : 0; assignment.ordinal = batch ? batch - 1 : 0;
                assignment.first_source = batch; assignment.sources = assignment.final_bound_bytes = 1;
                independent_review.batches.push_back(assignment); independent_review.sources.push_back(batch);
            }
            auto independent = journal; independent.farm = independent_review.farm;
            independent.queued_publications = true; independent.completed_lanes.resize(2);
            auto advance = [&](auto change)
            { independent = next_replot_revision(independent, stream_state::digest(replot_journal_text(independent)), change); };
            stream_state::Stamp stamp; stamp.inode = stamp.bytes = 1;
            for (uint64_t batch = 1; batch < 6; ++batch)
            {
                advance([&](auto& state) { ReplotQueuedOutput output; output.batch = batch; output.retirements.resize(1); state.queued.push_back(output); });
                advance([&](auto& state) { state.queued[0].verified_stage = stamp; state.queued[0].full_proof_validated = false; });
                advance([&](auto& state) { state.queued[0].published = stamp; });
                advance([&](auto& state) { state.queued[0].ready = stamp; });
                advance([&](auto& state) { state.queued[0].retirements[0] = {ReplotRetirement::claim_intent, false}; });
                advance([&](auto& state) { state.queued[0].retirements[0].state = ReplotRetirement::claimed; });
                advance([&](auto& state) { state.queued[0].retirements[0].state = ReplotRetirement::retired; });
                ReplotReceipt completed{independent.review_digest, independent.completed_lanes[1].digest, batch, batch, 1, stamp, {}, false, true};
                auto const body = replot_receipt_text(completed);
                require(body.starts_with("ordinary-group-replot-receipt-v4\n") && replot_receipt_text(parse_replot_receipt(body)) == body,
                    "independent completion lost its explicit destination chain");
                validate_replot_completion(independent_review, independent, batch, independent.completed_lanes[1].digest, completed);
                advance([&](auto& state) { ++state.completed_lanes[1].files; state.completed_lanes[1].digest = stream_state::digest(body); state.queued.clear(); });
                require(independent.batch == 0 && independent.retired_prefix == 0 && independent.queued.empty() && !independent.ready,
                    "independent destination completion changed the unavailable head or retained an unconfirmed slot");
            }
            require(independent.completed_lanes[1].files > replot_pending_output_limit && replot_completed_members(independent) == 5 &&
                replot_lane_completed(independent, 5) && !replot_lane_completed(independent, 0),
                "a missing head stopped confirmed destination work at the pending limit");
            validate_replot_progress(independent_review, independent);
            auto const text = replot_journal_text(independent);
            require(text.starts_with("ordinary-group-replot-journal-v6\n") && replot_journal_text(parse_replot_journal(text, 64 * mib)) == text,
                "independent destination prefixes lost their fixed-size canonical journal");
            auto no_replay = profile; no_replay.native.cohorts[0].max_members = 6;
            no_replay.native.construction[0].work_us = no_replay.native.verification[0].work_us = UINT64_MAX / 4;
            auto sealed = independent; sealed.verified_stage = stamp; sealed.full_proof_validated = false;
            auto six_sources = inventory; six_sources.plots.resize(6, source);
            require(assess_replot_remaining(no_replay, request, six_sources, independent_review, sealed, {{"legacy", 1}}, 5).feasible,
                "remaining assessment replayed completed destination construction/proof or retired its sources twice");
            auto invalid = independent; ++invalid.revision; invalid.parent_digest = stream_state::digest(text);
            --invalid.completed_lanes[1].files;
            require(!valid_replot_revision(independent, invalid), "destination completion prefix rolled back after releasing queue slots");
        }
#if defined(__linux__)
        {
            auto const* previous_state = std::getenv("XDG_STATE_HOME");
            std::optional<std::string> previous = previous_state ? std::optional<std::string>{previous_state} : std::nullopt;
            struct RestoreState
            {
                std::optional<std::string> value;
                ~RestoreState() { if (value) ::setenv("XDG_STATE_HOME", value->c_str(), 1); else ::unsetenv("XDG_STATE_HOME"); }
            } restore{previous};
            auto const state_home = directory / "controller-state";
            require(!::setenv("XDG_STATE_HOME", state_home.c_str(), 1), "cannot isolate controller journal fixture");
            std::vector<fs::path> drives{directory / "journal-drive-a", directory / "journal-drive-b"};
            for (auto const& drive : drives) fs::create_directory(drive);
            auto initial = journal; initial.phase = ReplotPhase::preparing;
            initial.farm.directories.resize(drives.size(), initial.farm.directories.front());
            for (size_t lane = 0; lane < drives.size(); ++lane)
            {
                initial.farm.directories[lane].directory = file_io::path_text(drives[lane]);
                initial.farm.directories[lane].directory_identity = farming_directory_identity(drives[lane]);
            }
            ReplotReview scope; scope.farm = initial.farm;
            auto replicas = load_replot_journals(scope, initial.review_digest, 64 * mib);
            publish_replot_journals(replicas, initial, 64 * mib, [] {});
            auto save = [&](auto change)
            {
                auto next = next_replot_revision(replicas.state, replicas.digest, change);
                publish_replot_journals(replicas, next, 64 * mib, [] {});
            };
            save([](auto& state) { state.phase = ReplotPhase::replacing; });
            auto const authority_root = replot_authority_directory(initial.review_digest);
            fs::create_directories(authority_root);
            ReplotJournalReplica authority; authority.metadata = std::make_shared<FarmingMetadataDirectory>(authority_root, false);
            authority.metadata->create();
            replicas.authority = std::move(authority);
            save([&](auto& state) { state.queued_publications = true; state.authority_directory = file_io::path_text(authority_root);
                state.authority_identity = farming_directory_identity(authority_root); state.authority_host = host;
                state.authority_user = replot_authority_user(); state.authority_revision = state.revision; });
            auto const hidden = directory / "disconnected-drive";
            fs::rename(drives.back(), hidden); replicas.replicas.back().available = false;
            save([](auto& state) { state.retirements[0] = {ReplotRetirement::claim_intent, true}; });
            save([](auto& state) { state.retirements[0].state = ReplotRetirement::claimed; });
            auto missing = load_replot_journals(scope, initial.review_digest, 64 * mib);
            require(missing.authority && missing.digest == replicas.digest && !missing.replicas.back().available,
                "unavailable drive concealed newer durable controller progress");
            fs::create_directory(drives.back());
            { std::ofstream foreign(drives.back() / "grow-replot.plan"); foreign << "another job"; }
            auto replaced = load_replot_journals(scope, initial.review_digest, 64 * mib);
            require(replaced.authority && replaced.digest == missing.digest && !replaced.replicas.back().available,
                "foreign metadata at a saved mountpoint concealed the migration controller");
            fs::rename(drives.back(), directory / "foreign-drive");
            // Return the drive after staging the next controller revision,
            // while the complete replica set still retains its older digest.
            auto next = next_replot_revision(replicas.state, replicas.digest,
                [](auto& state) { state.retirements[0].state = ReplotRetirement::retired; });
            bool staged = false, published = false;
            publish_replot_journals(replicas, next, 64 * mib, [&]
            {
                if (!replicas.authority->pending && replicas.authority->digest == replicas.digest) return;
                if (!staged) fs::rename(hidden, drives.back());
                auto current = load_replot_journals(scope, initial.review_digest, 64 * mib);
                require(replot_authority_matches(replicas, current),
                    "returning drive rejected the controller's own in-progress publication");
                if (replicas.authority->pending) staged = true; else published = true;
                replicas.replicas.back() = std::move(current.replicas.back());
            });
            require(staged && published && !replot_authority_matches(replicas, missing),
                "controller publication skipped a returning-drive fence or accepted its old revision");
            auto returning = load_replot_journals(scope, initial.review_digest, 64 * mib);
            publish_replot_journals(returning, returning.state, 64 * mib, [] {});
            require(returning.replicas.back().digest == returning.digest && replot_journals_unchanged(returning),
                "returning stale drive did not reconcile from its native controller authority");
            auto fork = next_replot_revision(returning.state, returning.digest, [](auto& state)
            { stream_state::Stamp stamp; stamp.bytes = 1; state.verified_stage = stamp; });
            auto const fork_body = replot_journal_text(fork);
            auto const body = replot_journal_text(returning.state);
            stream_state::atomic_save(returning.authority->path(), fork_body + stream_state::digest(fork_body) + '\n');
            require(!replot_authority_matches(returning, load_replot_journals(scope, initial.review_digest, 64 * mib)),
                "returning drive accepted a controller revision outside its owned publication");
            auto wrong_controller = returning.state;
            auto controller_error = [&]
            {
                auto const text = replot_journal_text(wrong_controller);
                stream_state::atomic_save(returning.authority->path(), text + stream_state::digest(text) + '\n');
                try { (void)load_replot_journals(scope, initial.review_digest, 64 * mib); }
                catch (std::runtime_error const& error) { return std::string(error.what()); }
                return std::string{};
            };
            wrong_controller.authority_host = "old-container\n\x1b";
            auto const mismatch = controller_error();
            std::ostringstream quoted_path; profile_detail::quote(quoted_path, returning.state.authority_directory);
            require(mismatch.find(quoted_path.str()) != mismatch.npos && mismatch.find("host \"old-container\\u000a\\u001b\"") != mismatch.npos &&
                mismatch.find("account ID \"" + replot_authority_user() + '"') != mismatch.npos && mismatch.find("saved hostname") != mismatch.npos &&
                mismatch.find_first_of("\n\x1b") == mismatch.npos, "controller mismatch omitted its safe original host, account, state path or recovery");
            wrong_controller.review_digest = stream_state::digest("a different reviewed migration");
            require(controller_error() == "migration controller journal belongs to another reviewed migration",
                "a different review received controller recovery instructions for the wrong job");
            wrong_controller = initial;
            require(controller_error().find("no saved controller binding") != std::string::npos,
                "an unbound destination journal was treated as a controller with known recovery details");
            stream_state::atomic_save(returning.authority->path(), body + stream_state::digest(body) + '\n');
            stream_state::atomic_save(returning.replicas.back().path(), fork_body + stream_state::digest(fork_body) + '\n');
            rejects([&] { (void)load_replot_journals(scope, initial.review_digest, 64 * mib); },
                "destination newer than controller authority was silently overwritten");
            stream_state::atomic_save(returning.replicas.back().path(), body + stream_state::digest(body) + '\n');
            fs::rename(authority_root, directory / "lost-controller");
            rejects([&] { (void)load_replot_journals(scope, initial.review_digest, 64 * mib); },
                "missing controller authority fell back to destination-only progress");
            require(load_replot_journals(scope, initial.review_digest, 64 * mib, true).authority_missing,
                "read-only status lost the missing controller authority diagnosis");
        }
#endif
        auto completed = profile; completed.native.construction[0].work_us = UINT64_MAX / 4;
        stream_state::Stamp sealed; sealed.bytes = 1; journal.verified_stage = sealed;
        {
            auto const legacy = replot_journal_text(journal);
            require(legacy.starts_with("ordinary-group-replot-journal-v1\n") &&
                replot_journal_text(parse_replot_journal(legacy, 64 * mib)) == legacy &&
                !parse_replot_journal(legacy, 64 * mib).full_proof_validated.has_value(), "legacy migration journal bytes changed without native evidence");
            auto old_policy = next_replot_revision(journal, stream_state::digest(legacy), [](auto& state) { state.policy_digest = std::string(64, 'f'); });
            auto const policy_body = replot_journal_text(old_policy);
            require(policy_body.starts_with("ordinary-group-replot-journal-v2\n") &&
                replot_journal_text(parse_replot_journal(policy_body, 64 * mib)) == policy_body, "legacy active policy journal changed its canonical bytes");
            auto native = journal; native.verified_stage->inode = 1;
            native.verified_stage_identity = {file_io::DurableIdentity::Scheme::windows_file_id,
                "ntfs:12345678-1234-1234-1234-123456789abc:1", std::string(32, '1')};
            require(!replot_output_matches(*native.verified_stage, native.verified_stage_identity, *native.verified_stage, {}),
                "recorded native generation accepted missing fresh evidence with unchanged metadata");
            require(replot_output_matches(*native.verified_stage, {}, *native.verified_stage, native.verified_stage_identity),
                "fresh generation evidence changed strict legacy comparison for an unchanged object");
            auto const body = replot_journal_text(native);
            require(body.starts_with("ordinary-group-replot-journal-v3\n") && replot_journal_text(parse_replot_journal(body, 64 * mib)) == body,
                "migration native journal schema lost exact owner evidence");
            auto altered = native; ++altered.revision; altered.parent_digest = stream_state::digest(body);
            altered.verified_stage_identity.object.back() = '2';
            require(!valid_replot_revision(native, altered), "existing stage acquired different native authority in a journal transition");
            altered = native; ++altered.revision; altered.parent_digest = stream_state::digest(body); altered.verified_stage_identity = {};
            require(!valid_replot_revision(native, altered), "existing stage dropped native authority in a journal transition");
            altered = native; ++altered.revision; altered.parent_digest = stream_state::digest(body); altered.published = altered.verified_stage;
            require(!valid_replot_revision(native, altered), "new publication omitted previously captured stage authority");
            altered.published_identity = altered.verified_stage_identity;
            require(valid_replot_revision(native, altered), "publication failed to propagate exact prospective authority");
            auto remounted = altered; remounted.published->device ^= UINT64_C(0x80000000);
            ++remounted.published->ctime;
            auto const original_stage = native.verified_stage;
            require(valid_replot_revision(native, remounted) && remounted.verified_stage == original_stage &&
                replot_journal_text(parse_replot_journal(replot_journal_text(remounted), 64 * mib)) == replot_journal_text(remounted),
                "native device-only publication recovery changed its canonical stage or rename metadata policy");
            auto legacy_before = native; legacy_before.verified_stage_identity = {};
            auto legacy_after = remounted; legacy_after.verified_stage_identity = legacy_after.published_identity = {};
            legacy_after.parent_digest = stream_state::digest(replot_journal_text(legacy_before));
            require(!valid_replot_revision(legacy_before, legacy_after), "legacy publication retroactively normalized a changed device");
            auto wrong = remounted; wrong.published_identity.object.back() = '2';
            require(!valid_replot_revision(native, wrong), "different native publication authority normalized a changed device");
            wrong = remounted; wrong.published_identity = {};
            require(!valid_replot_revision(native, wrong), "missing publication authority normalized a changed device");
            wrong = remounted; ++wrong.published->inode;
            require(!valid_replot_revision(native, wrong), "native publication authority normalized a changed inode");
            wrong = remounted; ++wrong.published->mtime_ns;
            require(!valid_replot_revision(native, wrong), "native publication authority normalized changed contents metadata");
            auto remounted_ready = remounted; ++remounted_ready.revision;
            remounted_ready.parent_digest = stream_state::digest(replot_journal_text(remounted)); remounted_ready.ready = remounted_ready.published;
            remounted_ready.ready_identity = remounted_ready.published_identity; remounted_ready.ready->device ^= UINT64_C(0x80000000);
            require(valid_replot_revision(remounted, remounted_ready), "native readiness could not bind the exact publication after a device change");
            auto changed_ready = remounted_ready; ++changed_ready.ready->ctime;
            require(!valid_replot_revision(remounted, changed_ready), "native readiness weakened immutable publication metadata");
            auto readiness = altered; ++readiness.revision; readiness.parent_digest = stream_state::digest(replot_journal_text(altered)); readiness.ready = readiness.published;
            require(!valid_replot_revision(altered, readiness), "new readiness omitted previously captured publication authority");
            readiness.ready_identity = readiness.published_identity;
            require(valid_replot_revision(altered, readiness), "readiness failed to propagate exact prospective authority");
            native.published = native.ready = native.verified_stage;
            native.published_identity = native.ready_identity = native.verified_stage_identity;
            native.retirements[0].state = ReplotRetirement::retired;
            ReplotReceipt receipt; receipt.review_digest = native.review_digest; receipt.candidates = 1;
            receipt.replacement = *native.ready; receipt.replacement_identity = native.ready_identity;
            auto const receipt_body = replot_receipt_text(receipt);
            require(receipt_body.starts_with("ordinary-group-replot-receipt-v2\n") &&
                replot_receipt_text(parse_replot_receipt(receipt_body)) == receipt_body, "migration receipt lost prospective native authority");
            auto mismatched = receipt; mismatched.replacement_identity.object.back() = '2'; auto untouched = native;
            rejects([&] { complete_replot_batch(review, mismatched, stream_state::digest(replot_receipt_text(mismatched)), untouched); },
                "completed receipt changed its exact ready object evidence");
            complete_replot_batch(review, receipt, stream_state::digest(receipt_body), native);
            require(!replot_journal_native_evidence(native) && !native.verified_stage && !native.published && !native.ready,
                "completed batch retained active native ownership");
            receipt.replacement_identity = {};
            auto const strict = replot_receipt_text(receipt);
            require(strict.starts_with("ordinary-group-replot-receipt-v1\n") && replot_receipt_text(parse_replot_receipt(strict)) == strict,
                "legacy receipt bytes changed without native evidence");
            require(!parse_replot_receipt(strict).full_proof_validated.has_value() &&
                parse_replot_receipt(strict).full_proof_validated.value_or(true), "legacy receipt absence lost its required-proof interpretation");
        }
        require(assess_replot_remaining(completed, request, inventory, review, journal, {{"legacy", 1}}, 0).feasible,
            "successor replayed construction already covered by an exact verified stage");
        journal.verified_stage.reset();
        require(!assess_replot_remaining(completed, request, inventory, review, journal, {{"legacy", 1}}, 0).feasible,
            "unsealed remaining construction escaped its declared service envelope");
        auto conditional = profile; auto& workload = conditional.workloads[0]; workload.cost = CostKind::serialized; workload.response_tail_us = 0;
        workload.quality_burst = workload.proof_burst = workload.future_quality_burst = workload.future_proof_burst = 1;
        workload.period_us = workload.deadline_us = 1000;
        std::erase_if(workload.uses, [&](auto const& use) { return use.resource != "cpu" && use.resource != "ram"; });
        workload.uses[0].quality_us = workload.uses[0].proof_us = 350; workload.uses[0].blocking_us = 0;
        conditional.native.construction[0].work_us = conditional.native.verification[0].work_us = 200;
        conditional.native.supervision[0].work_us = 1;
        require(!assess_replot_remaining(conditional, request, inventory, review, journal, {{"legacy", 1}}, 0).feasible,
            "remaining forecast invented early-retirement capacity without a debt allowance");
        review.reclaim_before_bytes = source.identity.allocated_bytes;
        require(assess_replot_remaining(conditional, request, inventory, review, journal, {{"legacy", 1}}, 0).feasible,
            "fully observable future cohort lost the existing conditional confirmed-unload forecast");
        journal.retirements[0] = {ReplotRetirement::retired, true};
        require(!assess_replot_remaining(conditional, request, inventory, review, journal, {{"legacy", 1}}, 0).feasible,
            "current unconfirmed final registry demand was erased by a future projection");
        require(assess_replot_remaining(conditional, request, inventory, review, journal, {{"legacy", 0}}, 0).feasible,
            "freshly confirmed complete unload did not release per-file arrival demand");
        inventory.plots[0].header_validated = false; journal.retirements[0] = {ReplotRetirement::active, false};
        require(!assess_replot_remaining(conditional, request, inventory, review, journal, {{"legacy", 1}}, 0).feasible,
            "opaque unidentifiable cohort received hypothetical complete-unload credit");
        inventory.plots[0].header_validated = true;
        auto completed_review = review; completed_review.farm.directories[0].layout.files = completed_review.farm.directories[0].layout.total_members = 2;
        ReplotBatch successor_batch; successor_batch.ordinal = 1; successor_batch.first_source = 1; successor_batch.final_bound_bytes = 1;
        completed_review.batches.push_back(successor_batch);
        auto completed_journal = journal; completed_journal.farm = completed_review.farm; completed_journal.batch = 1;
        completed_journal.retired_prefix = 1; completed_journal.receipt_digest = std::string(64, 'b'); completed_journal.retirements.clear();
        completed_journal.verified_stage = sealed;
        require(assess_replot_remaining(completed, request, inventory, completed_review, completed_journal, {{"legacy", 0}}, 1).feasible,
            "completed historical source reductions or construction phases were replayed during suffix assessment");
        completed_journal.published = completed_journal.ready = sealed;
        require(assess_replot_remaining(completed, request, inventory, completed_review, completed_journal, {{"legacy", 0}}, 2).feasible,
            "already published and ready current output replayed construction or proof work");
        auto debt_review = review; debt_review.sources = {0, 1}; debt_review.batches[0].sources = 2;
        auto debt_inventory = inventory; debt_inventory.plots.push_back(source);
        auto debt_profile = conditional; debt_profile.workloads[0].plot_count = 2;
        auto debt_journal = journal; debt_journal.retirements = {{ReplotRetirement::retired, true}, {ReplotRetirement::active, false}};
        require(!assess_replot_remaining(debt_profile, request, debt_inventory, debt_review, debt_journal, {{"legacy", 1}}, 0).feasible,
            "retired predelete debt was forgotten before selecting another active source");
        debt_review.reclaim_before_bytes = 128;
        require(assess_replot_remaining(debt_profile, request, debt_inventory, debt_review, debt_journal, {{"legacy", 1}}, 0).feasible,
            "remaining active source could not use its separately covered outstanding predelete allowance");
        auto growing = conditional; growing.native.cohorts[0].max_members = 1;
        auto larger = growing.native.cohorts[0]; larger.max_members = 2;
        larger.new_farming[0].work_us = larger.proof_reserve[0].work_us = 200; growing.native.cohorts.push_back(larger);
        require(assess_stage(growing, replot_stage(growing, request, {{"legacy", 0}}, 2, false, false, true)).feasible,
            "cohort growth fixture does not fit after independently confirmed source unload");
        auto growing_journal = journal; growing_journal.farm = completed_review.farm;
        require(!assess_replot_remaining(growing, request, inventory, completed_review, growing_journal, {{"legacy", 1}}, 0).feasible,
            "future cohort growth omitted restart supervision with unconfirmed old registries");
    }
    std::map<std::string, std::string> service_hosts{{"harvester", host}, {"farmer", host}, {"full_node", host}, {"solver", host}};
    struct Other { std::string node_id, peer_host; uint64_t files, members; };
    std::vector<Other> outside;
    require_target_service_scope(profile, service_hosts, outside);
    require_target_pool_difficulty(profile, 0);
    auto pooled = profile; pooled.native.min_pool_difficulty = 128; pooled.native.pool_protocol_version = 2;
    require_target_pool_difficulty(pooled, 128, 2);
    require_target_pool_difficulty(pooled, 256, 2);
    rejects([&] { require_target_pool_difficulty(pooled, 64, 2); }, "changed pool difficulty silently reused a full-solver envelope");
    rejects([&] { require_target_pool_difficulty(pooled, 128, 1); }, "changed pool protocol silently reused a full-solver envelope");
    rejects([&] { require_target_pool_difficulty(profile, 128, 2); }, "solo declaration admitted external full-solver arrivals");
    std::ostringstream pooled_json; write_profile_json(pooled_json, pooled);
    auto pooled_roundtrip = parse_profile(profile_detail::JsonReader(pooled_json.str()).read());
    require(pooled_roundtrip.native.min_pool_difficulty == 128 && pooled_roundtrip.native.pool_protocol_version == 2,
        "quantitative pool scope did not survive profile serialization");
    std::ostringstream solo_json; write_profile_json(solo_json, profile);
    require(solo_json.str().find("\"pool_protocol_version\"") == std::string::npos,
        "optional pool scope changed existing solo profile bytes");
    outside.push_back({std::string(64, 'a'), "untrusted-peer-address", 2, 200});
    rejects([&] { require_target_service_scope(profile, service_hosts, outside); }, "untracked receiver work escaped reviewed resources");
    auto external = profile;
    Resource remote_cpu = cpu; remote_cpu.id = "remote-cpu"; remote_cpu.host = "remote-receiver";
    Resource remote_ram = ram; remote_ram.id = "remote-ram"; remote_ram.host = "remote-receiver";
    Resource network = controller; network.id = "network"; network.host = "reviewed-network-path"; network.kind = ResourceKind::network;
    external.resources.insert(external.resources.end(), {remote_cpu, remote_ram, network});
    Workload unscanned = old; unscanned.id = "outside-receiver"; unscanned.plot_count = 2;
    unscanned.external_service_node_id = outside.front().node_id; unscanned.external_service_host = "remote-receiver";
    unscanned.external_service_members = 200;
    auto remote_use = old.uses.front(); remote_use.resource = remote_cpu.id; unscanned.uses.push_back(remote_use);
    auto remote_memory = held; remote_memory.resource = remote_ram.id; unscanned.uses.push_back(remote_memory);
    auto network_use = remote_use; network_use.resource = network.id; unscanned.uses.push_back(network_use);
    external.workloads.push_back(unscanned);
    require_target_service_scope(external, service_hosts, outside);
    validate_inventory_coverage(external, {{"legacy", 1}});
    rejects([&] { validate_inventory_coverage(external, {{"legacy", 1}, {"outside-receiver", 2}}); }, "unscanned receiver became retirement inventory");
    auto reduced = replot_stage(external, request, {{"outside-receiver", 0}}, 0, false, false, false);
    rejects([&] { (void)assess_stage(external, reduced); }, "retirement released unscanned shared service demand");
    auto population = outside; population.front().members = 201;
    rejects([&] { require_target_service_scope(external, service_hosts, population); }, "external member population exceeded reviewed bound");
    population = outside; population.front().files = 3;
    rejects([&] { require_target_service_scope(external, service_hosts, population); }, "external file population exceeded reviewed bound");
    auto omitted = external; omitted.workloads.back().uses.pop_back();
    rejects([&] { require_target_service_scope(omitted, service_hosts, outside); }, "remote receiver omitted shared-service network load");
    auto moved_service = service_hosts; moved_service["solver"] = "remote-receiver";
    rejects([&] { require_target_service_scope(external, moved_service, outside); }, "solver peer moved beyond its reviewed physical resource host");
    external.native.service_hosts["solver"] = "remote-receiver";
    external.native.cohorts.front().proof_reserve = {service(remote_cpu.id), memory(mib), service(network.id)};
    external.native.cohorts.front().proof_reserve[1].resource = remote_ram.id;
    require_target_service_scope(external, moved_service, outside);
    std::ostringstream external_json; write_profile_json(external_json, external);
    auto external_roundtrip = parse_profile(profile_detail::JsonReader(external_json.str()).read());
    require_target_service_scope(external_roundtrip, moved_service, outside);
    omitted = external; omitted.native.cohorts.front().proof_reserve[1].resource = "ram";
    rejects([&] { replot_stage(omitted, request, {}, 0, false, false, false); }, "remote solver CPU reused another host's memory envelope");
    {
        auto adaptive = profile; adaptive.resources[1].capacity = 64 * mib;
        adaptive.native.max_ram_bytes = 32 * mib;
        adaptive.native.construction[1].resident_units = 2 * mib;
        adaptive.native.construction[1].transient_units = 34 * mib;
        auto maximum = request; maximum.ram_bytes = 32 * mib; maximum.adaptive_resources = true;
        auto const high = replot_local_resources(adaptive, maximum, 64 * mib, cpus);
        auto const low = replot_local_resources(adaptive, maximum, 24 * mib, cpus);
        require(high.ram_bytes == maximum.ram_bytes && low.ram_bytes < high.ram_bytes && low.ram_bytes >= 16 * mib,
            "fresh lower and higher headroom did not adapt the native allocation");
        auto selected = maximum; selected.ram_bytes = low.ram_bytes;
        auto const stage = replot_stage(adaptive, selected, {}, 0, true, false, false);
        require(stage.construction[1].resident_units == adaptive.native.construction[1].resident_units &&
            stage.construction[1].transient_units == adaptive.native.construction[1].transient_units - (maximum.ram_bytes - selected.ram_bytes),
            "adaptive app buffers either charged the saved maximum or released resident overhead");
        auto capped = maximum; capped.ram_bytes = 16 * mib;
        require(replot_local_resources(adaptive, capped, 64 * mib, cpus).ram_bytes == capped.ram_bytes,
            "fresh RAM ignored an explicit smaller allocation cap");
        auto future = adaptive.native.cohorts.front(); future.max_members = 4;
        future.new_farming[1].transient_units = 64 * mib; adaptive.native.cohorts.push_back(future);
        require(replot_local_resources(adaptive, maximum, 64 * mib, cpus).ram_bytes == high.ram_bytes &&
            !replot_local_resources(adaptive, maximum, 64 * mib, cpus, nullptr, 3).ram_bytes,
            "current allocation mixed an impossible full old farm with a future replacement cohort");
        auto opaque = profile; opaque.native.construction[0].required_units = opaque.native.construction[0].work_us = 0;
        opaque.native.construction[0].reserved_units = std::min<uint64_t>(affinity, opaque.native.max_cpu_threads + 1);
        auto smaller = request; smaller.adaptive_resources = true;
        auto const native_stage = replot_stage(opaque, smaller, {}, 0, true, false, false);
        require(native_stage.construction[0].reserved_units == std::min<uint64_t>(affinity, smaller.cpu_threads + 1),
            "opaque native executor did not release its unused capped CPU partition");
        require(stage.construction[0].required_units == adaptive.native.construction[0].required_units &&
            stage.construction[0].work_us == adaptive.native.construction[0].work_us,
            "CPU selection weakened a conditional modeled service bound");
        auto bounded = adaptive; bounded.native.construction[1].transient_units = 19 * mib;
        auto limited_ram = maximum; limited_ram.ram_bytes = 16 * mib; limited_ram.controller_ram_bytes = 3 * mib;
        auto const retained_controller = replot_stage(bounded, limited_ram, {}, 0, true, false, false);
        require(retained_controller.construction[1].resident_units + retained_controller.construction[1].transient_units ==
            limited_ram.ram_bytes + limited_ram.controller_ram_bytes,
            "an allocation ceiling larger than the phase shape released actual controller memory");
        bounded = opaque; bounded.native.construction[0].reserved_units = std::min<uint64_t>(affinity, 2);
        auto const retained_cpu = replot_stage(bounded, smaller, {}, 0, true, false, false);
        require(retained_cpu.construction[0].reserved_units == bounded.native.construction[0].reserved_units,
            "a CPU ceiling larger than its phase shape released controller concurrency");
    }
    require(request.cpu_threads == 1 && request.batch_members == 1 && request.controller_ram_bytes == mib, "bridge did not bind actual execution caps");
    require(!request.gpu_bytes && !request.standing_gpu_bytes, "CPU migration acquired GPU residency demand");
    require(request.group_members == 1, "bridge did not derive maximum actual reviewed file membership");
    auto larger_group = state; larger_group.directories[0].layout.files = 1; larger_group.directories[0].layout.total_members = 2;
    larger_group.directories[0].layout.group_members = 2;
    rejects([&] { replot_native_request(args, profile, larger_group, {}, 0, 16 * mib, supervision); }, "batch cap one admitted whole group two above reviewed phase bound one");
    auto execute = replot_execution_options(args, request, Clock::now() - std::chrono::milliseconds(1));
    require(execute.batch == 1 && execute.workers == 1 && execute.cancelled() && execute.protected_resources &&
        execute.io_overlap == args.io_overlap && !execute.generation_overlap && !execute.generation_overlap_auto, "effective protected options/deadline not applied");
    require(replot_ready_members(state, 0) == 0 && replot_ready_members(state, 1) == 1 && replot_ready_members(state, 2) == 2, "ready prefix counted unpublished members");
    rejects([&] { replot_ready_members(state, 3); }, "excess ready prefix accepted");
    std::vector<Stage> stages{replot_stage(profile, request, {}, 0, false, false, false, "before"),
        replot_stage(profile, request, {}, 1, true, false, false, "overlap-build"),
        replot_stage(profile, request, {}, 1, false, true, false, "overlap-proof"),
        replot_stage(profile, request, {{"legacy", 0}}, 2, false, false, true, "final-future")};
    require(!stages[0].new_farming.empty() && !stages[0].proof_reserve.empty() && replot_ready_members(state, 0) == 0,
            "empty target skipped live service reserves or fabricated ready membership");
    auto initial_residency = profile;
    initial_residency.native.cohorts[0].new_farming[1].resident_units = mib;
    initial_residency.native.cohorts[0].proof_reserve[1].resident_units = mib;
    auto initial_stage = replot_stage(initial_residency, request, {}, 0, false, false, false, "initial-services");
    require(assess_stage(initial_residency, initial_stage).feasible && initial_stage.new_farming[1].resident_units == mib &&
            initial_stage.proof_reserve[1].resident_units == mib, "bridge omitted standing target services before first replacement");
    initial_residency.resources[1].capacity = 15 * mib;
    require(!assess_stage(initial_residency, initial_stage).feasible, "bridge admitted initial service residency beyond memory capacity");
    auto assessment = assess_transition(profile, stages);
    require(assessment.feasible && assessment.conditional_shared_service, "actual CPU/one-lane disk/controller profile rejected");
    auto exhausted = profile; exhausted.resources[2].conditional_shared = false;
    require(!assess_stage(exhausted, stages[1]).feasible, "partitioned one-lane disk silently shared");
    exhausted = profile; exhausted.workloads[0].cost = CostKind::reservation; exhausted.workloads[0].response_tail_us = 100;
    for (auto& use : exhausted.workloads[0].uses) if (use.required_units)
    { use.reserved_units = 1; use.required_units = use.quality_us = use.proof_us = use.blocking_us = 0; }
    require(!assess_stage(exhausted, stages[1]).feasible, "opaque reservation exhaustion erased");
    exhausted = profile; exhausted.native.construction[2].required_units = 2;
    require(!assess_stage(exhausted, replot_stage(exhausted, request, {}, 1, true, false, false)).feasible, "oversized storage request erased");
    exhausted = profile; exhausted.native.covers_future_filter = false;
    rejects([&] { replot_stage(exhausted, request, {}, 1, true, false, true); }, "native future declaration inferred");
    exhausted = profile; exhausted.native.supervision[1].transient_units = mib;
    rejects([&] { replot_stage(exhausted, request, {}, 0, false, false, false); }, "RPC footprint omitted");
    exhausted = profile; exhausted.native.source_resources.clear();
    rejects([&] { replot_native_request(args, exhausted, state, {}, 0, 16 * mib, supervision); }, "source filesystem mapping omitted");
    exhausted = profile; exhausted.native.supervision.erase(exhausted.native.supervision.begin() + 2);
    rejects([&] { replot_stage(exhausted, request, {}, 0, false, false, false); }, "source I/O omitted from supervision phase");
    auto offered = args; offered.pool_offer_ram = mib;
    rejects([&] { replot_native_request(offered, profile, state, {}, 0, 16 * mib, supervision); }, "uncovered broker offer admitted");
    auto moved = state; moved.directories[0].directory_identity += "changed";
    rejects([&] { replot_native_request(args, profile, moved, {}, 0, 16 * mib, supervision); }, "changed destination identity accepted");
    auto independent = supervision; independent.allow_missing_roots = true; independent.source_roots.clear();
    auto const partial = replot_native_request(args, profile, moved, {}, 0, 16 * mib, independent);
    require(partial.output_resources == request.output_resources && partial.source_resources == request.source_resources,
        "an unavailable native directory changed the reviewed resource reservations");
    auto gpu_profile = profile; gpu_profile.native.backend = "gpu"; gpu_profile.native.max_gpu_bytes = 100;
    gpu_profile.native.standing_gpu_bytes = 25;
    Resource gpu; gpu.id = "gpu"; gpu.host = host; gpu.kind = ResourceKind::gpu_compute; gpu.capacity = 1; gpu.capacity_known = true;
    std::string const gpu_id = "host:" + host + "/pci:0000:01:00.0"; gpu.aliases = {gpu_id + "/compute"};
    Resource vram; vram.id = "vram"; vram.host = host; vram.kind = ResourceKind::gpu_memory; vram.capacity = 125; vram.capacity_known = true;
    vram.aliases = {gpu_id + "/memory"}; gpu_profile.resources.push_back(gpu); gpu_profile.resources.push_back(vram);
    gpu_profile.native.gpu_compute_resource = "gpu"; gpu_profile.native.gpu_memory_resource = "vram";
    for (auto* phase : {&gpu_profile.native.construction, &gpu_profile.native.verification, &gpu_profile.native.supervision})
    {
        phase->front().required_units = affinity;
        Demand held; held.resource = "vram"; held.resident_units = 25; held.bounded = true; phase->push_back(held);
    }
    gpu_profile.native.construction.back().transient_units = 100; gpu_profile.native.construction.push_back(service("gpu"));
    auto gpu_args = args; gpu_args.backend = "gpu";
    auto gpu_request = replot_native_request(gpu_args, gpu_profile, state, gpu_id, 100, 16 * mib, supervision);
    require(gpu_request.gpu_bytes == 100 && gpu_request.standing_gpu_bytes == 25, "bridge conflated allocation grant with standing GPU residency");
    std::ostringstream gpu_report; write_replot_request_json(gpu_report, gpu_request);
    require(gpu_report.str().find("\"gpu_bytes\":100,\"standing_gpu_bytes\":25") != std::string::npos, "request report omitted distinct standing GPU residency");
    auto final_gpu = replot_stage(gpu_profile, gpu_request, {{"legacy", 0}}, 2, false, false, true, "gpu-final-future");
    require(assess_stage(gpu_profile, final_gpu).feasible && final_gpu.supervision.back().resident_units == 25,
            "bridge released standing GPU residency at final future stage");
    auto no_gpu_standing = gpu_profile; no_gpu_standing.native.standing_gpu_bytes = 0;
    rejects([&] { replot_native_request(gpu_args, no_gpu_standing, state, gpu_id, 100, 16 * mib, supervision); }, "bridge admitted unknown standing GPU residency");
    {
        auto waiting = profile; waiting.gate.recovery_hold_ms = 50; waiting.gate.recovery_samples = 1;
        waiting.gate.max_cpu_busy_permille = 1000;
        auto const stage = replot_stage(waiting, request, {}, 0, false, false, false, "pressure-recovery");
        ReplotGate gate(waiting, host); auto const began = Clock::now(); bool paused = false;
        auto const admitted = gate.wait(stage, 1, [&] { return Clock::now() - began > std::chrono::seconds(5); },
            [&](auto const&) { paused = true; });
        require(admitted.allowed && paused && Clock::now() - began > std::chrono::milliseconds(1),
            "resource wait expired instead of recovering after its old aggregate deadline");
        unsigned observations = 0;
        gate.farming_health([&]() -> std::string {
            ++observations;
            if (observations <= 3) return "unavailable-farming-health";
            if (observations <= 6) return "degraded-farming-response";
            return {};
        });
        auto const lost = Clock::now();
        auto unavailable = gate.poll(stage);
        require(!unavailable.allowed && unavailable.paused && std::find(unavailable.assessment.reasons.begin(),
            unavailable.assessment.reasons.end(), "unavailable-farming-health") != unavailable.assessment.reasons.end(),
            "unavailable farming health admitted another native phase");
        std::vector<std::string> reported;
        auto const recovered = Clock::now();
        require(gate.wait(stage, 1, [&] { return Clock::now() - recovered > std::chrono::seconds(5); },
            [&](Admission const& current) {
                if (!current.assessment.reasons.empty()) reported.push_back(current.assessment.reasons.front());
            }).allowed &&
            Clock::now() - lost >= std::chrono::milliseconds(waiting.gate.recovery_hold_ms),
            "farming health recovery bypassed the resource gate's cooldown");
        require(std::count(reported.begin(), reported.end(), "unavailable-farming-health") == 1 &&
            std::count(reported.begin(), reported.end(), "degraded-farming-response") == 1,
            "resource wait must report each change in farming health once");
        auto blocked = stage; blocked.supervision[1].transient_units = profile_detail::physical_memory();
        waiting.resources[1].capacity = UINT64_MAX;
        ReplotGate cancellation(waiting, host); auto const stopped = Clock::now(); bool cancelled = false;
        try { (void)cancellation.wait(blocked, 1, [&] { return Clock::now() - stopped >= std::chrono::milliseconds(50); }); }
        catch (std::runtime_error const& error) { cancelled = std::string_view(error.what()) == "migration resource wait cancelled"; }
        require(cancelled, "prolonged pressure wait did not remain cancellable");
        waiting.resources[1].capacity = mib;
        ReplotGate invalid(waiting, host);
        rejects([&] { (void)invalid.wait(stage, 1); }, "invalid static resource policy entered an unattended pressure wait");
    }
    std::cout << "migration physical mapping, phase budgets, one-lane coexistence and deadline checks passed\n";
    return 0;
}
catch (std::exception const& error) { std::cerr << error.what() << '\n'; return 1; }
