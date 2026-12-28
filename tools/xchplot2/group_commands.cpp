#include "runtime_options.hpp"
#include "group_commands.hpp"
#include "host/Cancel.hpp"
#include "host/ShellArgument.hpp"
#include "host/ComputeWorker.hpp"
#include "host/PlotParameters.hpp"
#include <filesystem>
#include <iostream>

namespace {
constexpr std::string_view fill_pace_help =
    "  --pace VALUE              space out new groups across this run (default unlimited)\n"
    "                           transition follows Chia's PoS1 phase-out when the node is synced\n"
    "                           120/day (members), 2T/day (TiB), 500G/6h, 2.5s/member or 1w2d\n"
    "                           use s, m, h, d, w or full words. Dates are UTC (YYYY-MM-DD or YYYY-MM-DDTHH:MMZ)\n";
constexpr std::string_view replot_delete_ahead_help =
    "  --replot-objective balanced|continuity|fastest|efficient\n"
    "                           prioritize ready drives (default), require replacement first,\n"
    "                           favor faster drives, or favor local replacement on roomy drives\n"
    "  --replot-delete-ahead auto|off|SIZE\n"
    "                           auto deletes old plots before replacements are ready only as needed (default)\n"
    "                           off keeps each old plot until its replacement is ready\n"
    "                           SIZE caps the allocated bytes awaiting ready replacements across all drives (e.g. 200G)\n"
    "                           Deleting an old plot is irreversible.\n";
constexpr std::string_view dashboard_start_help =
    "  --tui / --no-tui          open the dashboard immediately or keep ordinary output\n"
    "  --progress-json           send framed dashboard records to stderr\n"
    "                            By default, press Enter on an empty line during a foreground fill or grow to open it\n"
    "                            During a fill, b finds pools and q hides the dashboard\n";
constexpr std::string_view chia_path_help =
    "  --chia-root DIR           Chia data root (default CHIA_ROOT, then ~/.chia/mainnet)\n"
    "  --chia-executable FILE    override the reader path (a new Chia replot searches PATH, then install locations)\n";
constexpr std::string_view farm_paths_help =
    "  --paths-from FILE         exact destinations, one path per line. Use - to read stdin\n"
    "  --paths0-from FILE        NUL-separated paths, for example from find -print0\n"
    "                            Explicit destinations replace configured lists. A saved job keeps its drives.\n";
constexpr std::string_view farm_size_help =
    "  --group-members auto|N    maximum members per file (default auto, based on drive and harvester)\n"
    "  --max-groups N            limit files per destination, including completed files\n"
    "  --max-total-members N     limit members per destination, including completed members\n"
    "  --no-resume               stop if a destination already belongs to a saved job\n"
    "  --no-replot               keep existing plots and refuse to resume a replot\n";
constexpr std::string_view fill_key_help =
    "  -f, --farmer-pk HEX       farmer public key from chia keys show on the wallet machine\n"
    "  -c, --pool-contract-address ADDRESS  v2 Plot NFT pool contract address\n"
    "                            Run chia plotnft show, then confirm current.version is 2 with chia plotnft inspect -i ID\n"
    "  --pool-ph HEX             v2 Plot NFT p2_singleton_puzzle_hash (optional 0x prefix)\n"
    "  -p, --pool-pk HEX         OG pool public key for legacy tests only, unavailable for replotting\n";
void require(bool condition, std::string const& message)
{ if (!condition) throw std::invalid_argument(message); }
constexpr char farm_collection_help[] =
    "  -g, --collection N        start at N (0..255) on each drive and count up once per plot file\n"
    "                           new k28 jobs share a group ID across distinct indices, starting at 0\n";
pos2gpu::GroupOptions command_arguments(std::string_view command, std::vector<std::string> tokens,
    pos2gpu::GroupCommandDefaults const& defaults = {})
{
    tokens.insert(tokens.begin(), "xchplot2 " + std::string(command));
    std::vector<char*> argv; argv.reserve(tokens.size());
    for (auto& token : tokens) argv.push_back(token.data());
    auto args = pos2gpu::parse_group_options(int(argv.size()), argv.data(), command, defaults);
    args.cancelled = pos2gpu::cancel_requested;
#ifdef XCHPLOT2_GROUP_COMMANDS
    if (args.compute_mode != "off") args.change_plotting_pool = pos2gpu::change_dashboard_plotting_pool;
#endif
    return args;
}

void command_usage(std::string_view command, std::string_view program)
{
    if (command == "status")
    {
        std::cout << "Usage: " << program << " status [DIR | PLAN | --manifest FILE] [--tui | --web | --web-dir DIR] [--watch] [--inspect] [--live]\n";
        return;
    }
    if (command == "pause" || command == "drain" || command == "resume" || command == "retire")
    {
        std::cout << "Usage: " << program << " " << command << " [DIR | --manifest FILE"
            << (command == "retire" ? "" : " | --from-plan REVIEW") << "] [--destination DIR]...\n";
        if (command == "resume" || command == "retire") std::cout << pos2gpu::plot_format_warning;
        if (command == "resume") std::cout << pos2gpu::replot_warning;
        return;
    }
    if (command == "fill")
        std::cout << "Usage: " << program << " fill [OPTIONS] DIR...\n"
            << "       " << program << " fill [OPTIONS] (--discover-drives ROOT | --discover-farm)\n"
            << "       " << program << " fill [OPTIONS] PLAN\n"
            << "       " << program << " fill [OPTIONS] -F PLAN\n"
            << "       " << program << " fill [OPTIONS] -r [DIR...]\n"
            << "       " << program << " fill [OPTIONS] [-r] --manifest FILE\n"
            << "       " << program << " fill [OPTIONS] --extend DIR...\n"
            << "       " << program << " fill [OPTIONS] --relocate OLD NEW\n"
            << "       " << program << " fill [OPTIONS] (--paths-from FILE | --paths0-from FILE)\n"
            << "       " << program << " fill --replot [OPTIONS] [DIR...]\n"
            << "       " << program << " fill --plan-only [OPTIONS] [DIR... | PLAN]\n";
    else std::cout << "Usage: " << program << " " << command
        << (command == "grow" ? " FILE [OPTIONS]\n" : " [OPTIONS] [DIR... | PLAN]\n");
    if (command == "plan") std::cout << "       " << program << " plan --assess-jobs [OPTIONS] PLAN...\n";
    if (command == "plan") std::cout << "       " << program << " plan --inventory ROOT... [--save-plan inventory.plan]\n"
        << "       " << program << " plan --replot [DIR...] [--save-plan migration.plan]\n"
        << "       " << program << " plan --revalidate --from-plan migration.plan --harvester UPDATED_PROFILE --save-plan NEW\n";
    if (command == "plan" || command == "fill") std::cout << "       " << program << " " << command << " --status [DIR | PLAN | --manifest FILE]\n";
    std::cout << pos2gpu::plot_format_warning;
    if (command != "grow") std::cout << pos2gpu::replot_warning;
}

void command_help_all(std::string_view command, std::string_view program)
{
    command_usage(command, program);
    if (command == "grow")
        std::cout << "Add members to an existing ordinary v2 group, recovering interrupted construction first.\n";
    else if (command == "plan")
        std::cout << "Preview a farming layout without plotting keys. With no arguments, plan lists candidate volumes.\n"
            "Writes only requested --save-plan or --save-profile files; no plotting services are started.\n";
    else
        std::cout << "For a new fill use -f and the v2 Plot NFT address (-c) or hash (--pool-ph). Use --plan-only for an optional preview.\n"
            "A saved job restores its keys. Use fill DIR, fill --manifest FILE, or fill -r from a destination directory.\n";
    if (command == "fill") std::cout << fill_pace_help;
    if (command == "plan") std::cout <<
        "  --alternative NAMES      review assessed resource changes, or capacity alone\n"
        "  --upgrade-job            review additional space for a stopped job's recovery records\n";
    if (command == "fill" || command == "plan") std::cout <<
        "  --harvester-log DIR FILE  bind a forwarded harvester log to a destination (repeatable)\n";
    if (command != "grow") std::cout << farm_paths_help <<
        "  DIR                      select mounted drives beneath DIR, or DIR itself if it has no child mounts\n"
        "  --directory-only         use each positional directory itself\n"
        "  --discover-drives DIR    select writable data volumes mounted at or below DIR; repeatable\n"
        "  --mounts-under DIR       alias for --discover-drives\n"
        "  --discover-farm          include configured plot directories (default for a fresh replot scan)\n"
        "  --no-discover-farm       skip automatic inclusion of configured farm directories\n"
        "  --farm-config PATH...    additional reader roots or config.yaml files\n"
        "  --exclude-destination DIR...  exclude these paths from output, scratch and retirement\n"
        "  --manifest FILE          locate an existing farming job directly\n"
        "  --save-plan FILE         save a plan without private plot keys under a new filename\n"
        "  -F, --from-plan FILE     explicit alternative to supplying PLAN directly\n"
        "  --save-profile FILE      plan: export reusable harvester or migration setup\n"
        "  --resource-setting SETTING  advanced reviewed resource bound by stable ID; repeatable\n"
        "  --metadata-only          plan: inspect saved metadata without checking destinations or recovery\n"
        "  --assess-jobs             plan: check saved plans together against one harvester budget\n"
        "  --compare                 plan: compare fill times, hardware and harvester limits\n"
        "  --inventory              plan: inspect explicit existing farm roots without changing files\n"
        "  --replot                 replace eligible old plots; plan previews, fill authorizes execution\n"
        "                           new jobs use conservative limits and live farming health checks\n"
        "  --replot-inventory FILE  reuse a saved inventory instead of scanning selected roots\n"
        "  --replot-confirmation directory|file  farming acknowledgement scope; default directory\n"
        "  --replot-verification MODE  strict for automatic replot pools, otherwise structural by default\n"
        "                           structural: headers and chunk index\n"
        "                           sampled: also sample full proofs for selected groups\n"
        "                           strict: also sample full proofs for every group\n"
        "  --replot-proof-first-groups N  sampled: proof-check the first N groups; default 1\n"
        "  --replot-proof-every-groups N  sampled: proof-check every Nth group across destinations; 0 disables (default)\n"
        "  --replot-source-root ROOT  select an exact inventory root; repeat for more roots\n"
        "  --replot-exclude-root ROOT  protect an exact inventory root; repeat for more roots\n"
        "  --replot-max-source-files N  maximum old files selected for this review\n"
        "  --replot-max-source-bytes SIZE  maximum allocated old-file bytes selected\n"
        << replot_delete_ahead_help <<
        "  --status                 read ordinary job or migration progress without writer locks\n"
        "  --watch                  refresh status until interrupted\n"
        "  --inspect                status: check outputs, checkpoints and controller recovery\n"
        "  --live                   status: query shared compute and migration service readiness\n"
        "  --timeout-ms N           status --live: total query time in milliseconds, 100..3600000; default 5000\n"
        "  --revalidate             plan: save a successor for updated resources or verification policy\n"
        "  --farm-adapter chia|gigahorse|drchia  select the installed reader (default chia)\n"
        "  --farm-adapter-timeout-ms N  farm snapshot deadline, default 180000 ms (30000 per RPC)\n"
        "  --extend                 add destinations or refresh capacity, including during fill\n"
        "  --update                 revise capacity and parameters for future groups\n"
        "  --cancel-update          fill: cancel a queued ordinary-job update\n"
        "  --allow-missing          with --resume, continue available destinations; incomplete exit 4\n"
        "  --repair-only            rebuild missing groups from a saved fill, then stop before new work\n"
        "  --repair-damaged FILE    preserve one identified group in .xchplot2 and include it in --repair-only\n"
        "  --relocate OLD NEW       move a saved destination; NEW locates the job, OLD must be offline\n";
    std::cout <<
        "  -k, --k N                 even " << pos2gpu::plot_format::smallest_k << ".." << pos2gpu::plot_format::largest_k
        << " (default " << pos2gpu::plot_format::farming_k << " for farming)\n"
        "  -s, --strength N          default 2\n";
    std::cout << (command == "grow" ? "  -g, --collection N        collection number (0..255)\n" : farm_collection_help);
    if (command == "grow") std::cout <<
        "  --max-members N           total members in the existing file\n"
        "  -r, --resume              recover interrupted work before growing (always enabled)\n";
    else std::cout << farm_size_help <<
        "  --plan-only               preview a fill without writing\n"
        "  --if-scope HEX            require fill_scope from fill --plan-only --json or, for\n"
        "                            --cancel-update, control_scope from status --json\n"
        "  -r, --resume              load keys and all destinations from any directory in the job\n"
        << fill_key_help <<
        "  -S, --seed HEX            optional 32-byte seed; otherwise generated and saved privately\n";
    std::cout <<
        "  --backend cpu|gpu|auto    CPU/GPU plot generation, default auto\n"
        "  -d, --devices SPEC        select cpu, gpu, all, gpuN or pci:DOMAIN:BUS:DEVICE.FUNCTION\n"
        "                           combine with commas; GPU selectors accept :tier\n"
        "  --device ID --tier NAME   local GPU index or PCI address and production tier\n"
        "  -M, --max-host-ram SIZE   combined plotting RAM budget (e.g. 14G)\n"
        "  -j, --workers N           shared plotting CPU budget\n"
        "  --batch-members N         maximum members generated per construction batch\n"
        << (command == "grow" ? "  --capacity-bytes N        output capacity for the group file\n" :
            "  --capacity-bytes N        aggregate output capacity per filesystem\n") <<
        "  --leave-free SIZE         filesystem space to leave free; --headroom-bytes is an alias\n"
        "  -t, --temp-dir DIR        temporary plotting storage; repeat for more devices\n"
        "  --temp-dirs DIR...        supply several temporary directories with one flag\n"
        << pos2gpu::scratch_limit_help << pos2gpu::construction_help;
    if (command != "grow") std::cout <<
        "  --harvester local|FILE|off  select a reader or profile, or turn off automatic local lookup monitoring\n"
        << chia_path_help <<
        "  --farming-objective auto|idle|latency|energy  choose layout (default auto for k28)\n"
        "  --farming-standby-seconds N  model HDD idle time before standby (default 900, 0 disables)\n"
        "  --farming-wake-ms N       remaining wake time at lookup (default 0)\n"
        "  --farming-reader stateless|cached|sparse  model the harvester (default stateless)\n"
        "  --farming-cores N --farming-lookup-workers N  final harvester CPU/concurrency\n"
        "  --farming-memory-bytes N --farming-index-cache-bytes N\n"
        "  --farming-deadline-ms N   modeled lookup deadline (default 8000)\n"
        "  --farming-max-eligible-groups N  cap groups per drive per signage point (k28 prefers one)\n"
        "  --farming-filter-bits N --farming-future-filter-bits N\n"
        "  --farming-chain-us-per-member N --farming-index-ns-per-entry N\n"
        "  --farming-cpu-work-weight N --farming-io-work-weight N\n";
#ifdef XCHPLOT2_GROUP_COMMANDS
    if (command == "plan") std::cout <<
        "  --calibrate              measure the explicitly supplied plot files; use --json or --save-profile\n"
        "  --calibration-samples N   quality lookups per plot, default 16; maximum 1024\n"
        "  --calibration-timeout-ms N  reader worker deadline, default 30000\n"
        "  --calibration-memory-bytes SIZE  reader worker memory limit, default 512M\n";
#endif
    std::cout << pos2gpu::shared_compute_help <<
        "  --json                    machine-readable plan/metrics on stdout\n"
        "  -q, --quiet               suppress informational summaries\n"
        "  -v, --verbose             show assumptions, construction details and metrics\n"
        << dashboard_start_help << group_grow::dashboard_plot_views_help << group_grow::dashboard_appearance_help <<
        "  --progress / --no-progress  force aggregate progress on or off\n";
    std::cout << pos2gpu::plot_runtime_help;
    std::cout << "Construction recovery requires compatible checkpoint format, algorithm and\n"
        "native representation. Legacy checkpoints need their original build.\n";
    if (command == "grow") std::cout <<
        "Keep the group file and any owned temporary files together until completion.\n";
    else std::cout <<
        "Keep every private .xchplot2/grow-farm.plan copy with its plots; it contains\n"
        "private plot seeds. Keep .next copies and owned temporary files for recovery too.\n"
        "Older jobs keep recovery files beside their plots; leave those files in place.\n";
}

void configuration_help(std::string_view command)
{
    std::cout << "\nConfiguration\n"
        "  --config FILE             load command settings\n"
        "  Use these switches to turn off configured options for this run.\n"
        "  --no-json  --no-quiet  --no-verbose\n";
    if (command == "status")
        std::cout << "  --no-watch  --no-inspect  --no-live  --no-web  --no-tui\n";
    else if (command == "plan" || command == "fill")
    {
        std::cout << "  --no-directory-only  --no-allow-missing\n"
            "  --no-status  --no-watch  --no-inspect  --no-live\n"
            "  --no-extend  --no-update\n";
        if (command == "plan")
            std::cout << "  --no-metadata-only  --no-assess-jobs  --no-inventory  --no-revalidate  --no-calibrate  --no-upgrade-job  --no-compare\n";
        else std::cout << "  --no-plan-only  --no-cancel-update\n";
    }
    else if (command != "grow") std::cout << "  --no-policy-only\n";
}

void command_help(std::string_view command, bool all, std::string_view program)
{
    if (command == "status")
    {
        command_usage(command, program);
        std::cout << "Read saved farm progress through any destination in the job, a plan, or its manifest.\n"
            "Supply a saved member or its recorded parent. Without a selector, use the current directory.\n\n"
            "  --watch                  refresh until interrupted\n"
            "  --tui                    watch in an interactive dashboard (q closes)\n"
            "  --progress-json          send framed dashboard records to stderr\n"
            "  --web                    watch using a private local HTML page (Ctrl-C removes it, no server)\n"
            "  --web-dir DIR            create the page inside an existing private folder, such as a mounted share\n"
            "                           readers can see farm paths, job progress and worker names\n"
            << group_grow::dashboard_plot_views_help << group_grow::dashboard_appearance_help <<
            "  --inspect                check outputs, checkpoints and controller recovery\n"
            "  --live                   query shared compute and migration service readiness\n"
            "  --timeout-ms N           total live query time in milliseconds, 100..3600000; default 5000\n"
            "  --compute off|auto       select whether live status inspects shared compute\n"
            "  --compute-directory DIR  saved pool to inspect\n"
            "  --compute-broker HOST:PORT  query this broker during live status\n"
            "  --harvester FILE          local migration profile with selected readers and service settings\n"
            "  --farm-adapter NAME      chia, gigahorse or drchia for live migration checks\n"
            "  --chia-root DIR          reader configuration for live migration checks\n"
            "  --chia-executable FILE   installed reader CLI for live migration checks\n"
            "  -F, --from-plan FILE     inspect a saved plan\n"
            "  --manifest FILE          locate a saved farming job directly\n"
            "  -M, --max-host-ram SIZE   inspection memory budget\n"
            "  --json                    machine-readable output; --watch emits one object per refresh\n"
            "  -q, --quiet               suppress informational summaries\n"
            "  -v, --verbose             list every drive, writer, checkpoint and replacement record\n";
        return;
    }
    if (command == "pause" || command == "drain" || command == "resume" || command == "retire")
    {
        command_usage(command, program);
        if (command == "pause") std::cout << "Pause plotting at the next safe checkpoint. Keep completed plots.\n";
        else if (command == "drain") std::cout << "Finish started files without starting new ones. Keep completed plots.\n";
        else if (command == "resume") std::cout << "Allow paused or drained work to continue. Start the job if it is idle.\n";
        else std::cout << "Detach destinations from this job, keeping their plots and recovery files.\n"
            "Available started files finish before detachment. Resume cannot rejoin detached destinations.\n"
            "Missing destinations keep their resources reserved until they return and acknowledge retirement.\n";
        if (command == "retire")
            std::cout << "A reviewed replot keeps its original drives. Use pause to stop work on a drive.\n";
        std::cout << "Supply a saved job directory or its recorded parent. Without a selector, use the current directory.\n"
            "Without --destination, apply the action to the whole job.\n\n"
            "The running fill applies controls at its next safe checkpoint.\n"
            "Available destinations honor controls while other destinations are missing.\n\n";
        if (command != "retire")
            std::cout << "  -F, --from-plan REVIEW   select a started replot by its saved review (also accepts positional REVIEW)\n";
        std::cout << "  --destination DIR        select a saved destination; repeat for more destinations\n"
            "  --policy-only            save the control setting without starting an idle job\n"
            "  --if-scope HEX           require the current control_scope from status --json\n"
            "  --manifest FILE          locate the saved farming job directly\n"
            "  -M, --max-host-ram SIZE   host memory budget\n"
            "  --json                    machine-readable result\n"
            "  -q, --quiet               suppress informational summaries\n"
            "  -v, --verbose             show details\n";
        if (command == "resume" || command == "retire")
            std::cout << "  --exclude-destination DIR...  protect paths from output, scratch and retirement\n";
        return;
    }
    if (command == "grow" || all) { command_help_all(command, program); return; }
    command_usage(command, program);
    if (command == "plan")
        std::cout << "Preview a layout without plotting keys. With no arguments, plan lists candidate volumes.\n\n"
            << "  " << program << " plan /disk-a/plots\n"
            << "  " << program << " plan --replot\n\n"
            "A fresh replot preview uses the plot directories in your harvester configuration.\n"
            "Add --save-plan farm.plan to keep the preview for a later fill.\n\n"
            "  --save-plan FILE          save a plan for fill under a new filename\n"
            "  --alternative NAMES       review assessed memory, eligible-groups, deadline, cpu-cores or lookup-workers changes; capacity alone\n"
            "  --upgrade-job             review additional space for a stopped job's recovery records\n"
            "  -F, --from-plan FILE      inspect a saved plan (also accepts positional PLAN)\n"
            "  --save-profile FILE       export reusable harvester or migration setup\n"
            "  --resource-setting SETTING  declare a remaining inventory/replot resource bound; repeatable\n"
            "  --metadata-only           read saved PLAN or --manifest FILE without live checks\n"
            "  --assess-jobs PLAN...      check saved plans together against one harvester budget\n"
            "  --compare                 compare fill times, hardware and harvester limits\n"
            << pos2gpu::scratch_limit_help <<
            "  --inventory ROOT...      inspect existing farms; optionally --save-plan inventory.plan\n"
            "  --replot                 preview replacement of eligible old plots; inventory is automatic\n"
            "  --replot-inventory FILE  optionally reuse a saved inventory\n"
            "  --replot-verification MODE  strict for automatic replot pools, otherwise structural by default\n"
            "                           structural: headers and chunk index\n"
            "                           sampled: also sample full proofs for selected groups\n"
            "                           strict: also sample full proofs for every group\n"
            "  --replot-proof-first-groups N  sampled: proof-check the first N groups; default 1\n"
            "  --replot-proof-every-groups N  sampled: proof-check every Nth group across destinations; 0 disables (default)\n"
            "  --replot-source-root ROOT  select old files from this exact inventory root\n"
            "  --replot-exclude-root ROOT  protect old files in this exact inventory root\n"
            "  --replot-max-source-files N  bound old-file selection for a trial run\n"
            "  --replot-max-source-bytes SIZE  bound selected allocated old-file bytes\n"
            "  --status DIR|PLAN        inspect completed work, allowance and blocked reasons\n"
            "  --revalidate              review updated resources or verification; use --from-plan and --save-plan\n";
    else
        std::cout << "For a new fill use your farmer public key (-f) and the v2 Plot NFT address (-c) or hash (--pool-ph).\n\n"
            << "  " << program << " fill /disk-a/plots -f FARMER_KEY -c POOL_ADDRESS\n"
            << "  " << program << " fill farm.plan -f FARMER_KEY -c POOL_ADDRESS\n"
            << "  " << program << " fill --replot -f FARMER_KEY -c POOL_ADDRESS\n\n"
            "Repeat fill DIR to continue a saved job with its original keys. Explicit options revise future work.\n"
            "Run fill -r from a destination directory to keep its saved policy without supplying a path.\n"
            "An ordinary fill uses free space. A fresh replot uses configured harvester directories and\n"
            "may delete old plots to make room. For an optional preview, run " << program << " plan --replot.\n"
            "For an ordinary fill, only the wallet machine needs Chia.\n"
            "To join the advertised pool, run " << program << " compute join on the worker.\n"
            "Use --compute off for local-only plotting.\n\n"
            "  -F, --from-plan FILE      execute a saved plan (also accepts positional PLAN)\n"
            "  --status DIR|PLAN        inspect ordinary job or migration progress without plotting\n"
            "  -r, --resume              recover the saved job without changing its future policy\n"
            << fill_pace_help <<
            "  --extend                  add destinations or refresh capacity during fill\n"
            "  --update                  revise capacity or future group parameters during fill\n"
            "  --cancel-update           cancel a waiting update\n"
            "  --plan-only               preview without plotting\n"
            << pos2gpu::scratch_limit_help <<
            "  --replot                  replace eligible old plots; no separate plan command required\n"
            "  --replot-inventory FILE   optionally reuse a saved inventory\n"
            "  --replot-confirmation directory|file  confirm each directory, then reconcile (default), or every file\n"
            << fill_key_help <<
            "  -d, --devices SPEC        select cpu, gpu, all, gpuN or pci:DOMAIN:BUS:DEVICE.FUNCTION\n"
            "  -M, --max-host-ram SIZE   cap plotting RAM; uses available RAM when omitted\n"
            "  -t, --temp-dir DIR        temporary plotting storage\n"
            "  --temp-dirs DIR...        several temporary directories with one flag\n";
#ifdef XCHPLOT2_GROUP_COMMANDS
    if (command == "plan") std::cout <<
        "  --calibrate FILE...       measure supplied plots; use --json or --save-profile FILE\n"
        "  --calibration-samples N   bounded quality lookups per plot, default 16\n";
#endif
    std::cout << replot_delete_ahead_help <<
        "  --harvester local|FILE|off  select a reader or profile, or turn off automatic local lookup monitoring\n"
        << chia_path_help <<
        "  DIR                      select mounted drives beneath DIR for a new job, or DIR if it has no child mounts\n"
        "  --directory-only         use the supplied directories themselves, including a parent with mounted drives\n"
        "  --discover-drives DIR    select writable data volumes mounted at or below DIR, at any depth\n"
        << farm_paths_help <<
        "  --discover-farm          include configured farm directories; automatic with a fresh --replot scan\n"
        "  --no-discover-farm       skip automatic inclusion of configured farm directories\n"
        "  --farm-config PATH...    additional Chia-family reader roots or config.yaml files\n"
        "  --exclude-destination DIR...  protect paths from output, scratch and retirement\n"
        "                           End path lists with another option or -- before positional destinations.\n"
        "  -k, --k N                 plot size, default " << pos2gpu::plot_format::farming_k << "\n"
        "  -s, --strength N          plot strength, default 2\n"
        << farm_collection_help << farm_size_help <<
        "  --capacity-bytes SIZE     budget per filesystem, e.g. 500G\n"
        "  --leave-free SIZE         leave this space free, default 64M; also --headroom-bytes\n"
        "                           byte sizes accept K, M, G, T suffixes (binary units)\n"
        "  --json                    machine-readable output\n"
        "  -q, --quiet               suppress informational summaries\n"
        "  -v, --verbose             show assumptions and construction details\n"
        << dashboard_start_help << group_grow::dashboard_plot_views_help << group_grow::dashboard_appearance_help <<
        "  --progress / --no-progress  force aggregate progress on or off\n"
        "\nUse k" << pos2gpu::plot_format::farming_k << " for farming. Other sizes are for testing.\n"
        "Estimates cover this job and use assumed service costs.\n"
        "Use --help-all for all resource, recovery and shared-compute options.\n";
}
} // namespace

pos2gpu::GroupOptions pos2gpu::group_batch_options(pos2gpu::BatchOptions const& options, std::vector<std::string> extra,
    size_t devices_position)
{
    require(!options.shard_plot && !options.pipeline_plot && options.pipeline_tiers.empty() &&
                options.strategy == pos2gpu::BatchStrategy::Auto,
            "group construction does not use single-member sharding or pipeline strategies");
    require(!options.continue_on_error, "group construction stops on errors so destinations can be rechecked safely; omit --continue-on-error");
    require(options.cpu_workers == pos2gpu::kCpuWorkersAuto,
            "group construction uses --workers for its shared CPU budget; omit --cpu-workers");
    require(!options.has_max_host_ram || options.max_host_ram,
            "group construction requires a positive --max-host-ram size; spill-to-min is only available for single-member plotting");
    std::vector<std::string> tokens{"xchplot2-group.gplot"};
    if (!options.streaming_tier.empty()) tokens.insert(tokens.end(), {"--tier", options.streaming_tier});
    if (options.devices_specified || options.use_all_devices || options.cpu_selected() || !options.device_ids.empty())
    {
        std::string selection;
        auto append = [&](std::string const& value) { if (!selection.empty()) selection += ','; selection += value; };
        if (options.use_all_devices) append("gpu" + (options.all_gpus_tier.empty() ? "" : ':' + options.all_gpus_tier));
        for (int device : options.device_ids)
        {
            auto const tier = options.per_device_tier.find(device);
            append("gpu" + std::to_string(device) + (tier == options.per_device_tier.end() ? "" : ':' + tier->second));
        }
        for (auto const& [pci, tier] : options.pci_device_tiers) append(pci + (tier.empty() ? "" : ':' + tier));
        if (options.cpu_selected())
        {
            if (options.use_all_cpu_nodes || options.cpu_node_ids.empty()) append("cpu");
            else for (int node : options.cpu_node_ids) append("cpu" + std::to_string(node));
        }
        require(!selection.empty(), "no local devices selected");
        extra.insert(extra.begin() + devices_position, {"--devices", selection});
    }
    if (options.has_max_host_ram) tokens.insert(tokens.end(), {"--max-host-ram", std::to_string(options.max_host_ram)});
    if (options.skip_existing) tokens.emplace_back("--resume");
    if (options.quiet) tokens.emplace_back("--quiet");
    if (options.verbose) tokens.emplace_back("--verbose");
    tokens.emplace_back(options.progress_json ? "--progress-json" : options.tui == group_grow::DashboardStart::open ? "--tui" :
        options.progress ? "--progress" : "--no-progress");
    if (options.tui == group_grow::DashboardStart::off) tokens.emplace_back("--no-tui");
    tokens.insert(tokens.end(), extra.begin(), extra.end());
    auto args = command_arguments("plot", std::move(tokens));
    args.appearance = options.appearance;
    args.report_metrics = false;
    return args;
}

int pos2gpu::run_group_command(std::string_view program, std::string_view command, std::vector<std::string> const& tokens, std::chrono::steady_clock::time_point started,
    GroupCommandDefaults const& defaults)
{
    for (size_t i = 0; i < tokens.size(); ++i)
    {
        auto const& token = tokens[i];
        if (token == "--") break;
        if (token == "--help" || token == "--help-all" || token == "-h")
        {
            command_help(command, token == "--help-all", pos2gpu::shell_program(program));
            if (token == "--help-all") configuration_help(command);
            return 0;
        }
        i += pos2gpu::group_option_values(token);
    }
    try
    {
        auto args = command_arguments(command, tokens, defaults);
        // A saved replot can be selected by a destination or plan alone.
        // Warn before starting the dashboard or opening the job for writing.
        if ((command == "plan" || command == "fill" || command == "grow" || args.control_starts_work()) &&
            !args.cancel_update && !args.replot_status && !args.inventory && !args.metadata_only && !args.assess_jobs && !args.calibrate &&
            !(args.plan_only && args.quiet))
        {
            std::cerr << '[' << command << "] " << plot_format_warning;
            if (args.pool_pk) std::cerr << og_plot_notice;
            else if (command != "plan" || args.pool_ph || args.pool_address) std::cerr << plot_nft_notice;
            if (command == "plan" || command == "fill" || command == "resume") std::cerr << replot_warning;
        }
        args.program = program;
        args.command_started = started;
        return run_group(args);
    }
    catch (std::filesystem::filesystem_error const& error)
    {
        auto const code = error.code().default_error_condition();
        bool const denied = code == std::errc::permission_denied || code == std::errc::operation_not_permitted;
        std::cerr << '[' << command << "] FAILED: ";
        if (denied && !error.path1().empty() && error.path2().empty())
            std::cerr << error.code().message() << " at " << group_grow::file_io::path_text(error.path1());
        else std::cerr << error.what();
        if (denied)
            std::cerr << "\nCheck that this account can enter each parent directory and read the named path."
                         " Plotting also needs write access to the destination and job directory.";
        else if (code == std::errc::no_such_file_or_directory)
            std::cerr << ". Check the path and make sure the original drive is mounted before retrying";
        else if (code == std::errc::too_many_symbolic_link_levels)
            std::cerr << ". Use the original directory or file directly. Job records and plot sources cannot be symbolic links";
        else if (code == std::errc::not_a_directory)
            std::cerr << ". Check the path. A file is in the place of an expected directory";
        else if (code == std::errc::read_only_file_system)
            std::cerr << ". Restore write access to the original filesystem before resuming this job";
        else if (code == std::errc::no_space_on_device)
            std::cerr << ". Free space on the named filesystem, preserve any checkpoints and rerun the command";
        std::cerr << '\n';
        return 2;
    }
    catch (group_grow::WorkerTaskTimeout const& error)
    {
        std::cerr << '[' << command << "] FAILED: " << error.what() << '\n';
        if (command == "fill")
            std::cerr << "Check the workers with " << pos2gpu::shell_program(program) << " compute status, then rerun the same fill command to resume.\n";
        return 2;
    }
    catch (std::exception const& error)
    { std::cerr << '[' << command << "] FAILED: " << error.what() << '\n'; return 2; }
}
