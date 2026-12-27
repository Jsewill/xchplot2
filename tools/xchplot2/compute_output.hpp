#pragma once
#include <stdexcept>
#include <string_view>

namespace pos2gpu
{
struct ComputeOutputOptions
{
    bool verbose = false, quiet = false;
    bool parse(std::string_view option)
    {
        if (option == "--verbose" || option == "-v") verbose = true;
        else if (option == "--no-verbose") verbose = false;
        else if (option == "--quiet" || option == "-q") quiet = true;
        else if (option == "--no-quiet") quiet = false;
        else return false;
        return true;
    }
    bool details() const { return verbose && !quiet; }
    void validate() const
    {
        if (verbose && quiet)
            throw std::invalid_argument("-q/--quiet and -v/--verbose are mutually exclusive");
    }
};
// Commands that target a running service or its saved settings must not
// pick up another route, pool or output mode from the user's configuration.
#ifdef _WIN32
inline constexpr char compute_no_config[] = " --config NUL";
#else
inline constexpr char compute_no_config[] = " --config /dev/null";
#endif
inline constexpr char compute_registration_conflict_help[] =
    "A broker still has another worker instance registered with this node certificate. "
    "Use xchplot2 compute leave on the previous worker if it is running. After an abrupt stop, "
    "this worker retries until the previous registration expires.";
inline constexpr char compute_output_help[] =
    "  -v, --verbose       show detailed status and settings\n"
    "  -q, --quiet         suppress informational output\n";
}
