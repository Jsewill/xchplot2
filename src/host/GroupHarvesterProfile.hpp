// Public, portable harvester inputs. Construction identities stay in private job state.
#pragma once
#include "host/PlotParameters.hpp"
#include "host/GroupFarming.hpp"
#include "host/GroupFile.hpp"
#include "host/HostMemory.hpp"
#include "host/Json.hpp"
#include "host/NumaTopology.hpp"
#include <algorithm>
#include <bit>
#include <cctype>
#include <charconv>
#include <chrono>
#include <climits>
#include <cstring>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <istream>
#include <map>
#include <optional>
#include <sstream>
#include <string_view>
#include <thread>
#include <type_traits>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <tlhelp32.h>
#else
#include <cerrno>
#include <csignal>
#include <fcntl.h>
#include <poll.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
extern char** environ;
#endif

namespace group_grow
{
inline constexpr char reader_calibration_method[] = "pos2-group-reference-reader-gsz-1";
struct FarmingStorageSample
{
    std::string device_key;
    uint64_t read_bytes_per_second = 0, access_ns = 0;
    unsigned concurrency = 0;
    bool operator==(FarmingStorageSample const&) const = default;
    bool valid_rates() const
    { return read_bytes_per_second && access_ns && (concurrency == 1 || concurrency == 2 || concurrency == 4); }
};
struct ReaderCalibrationScope
{
    uint8_t k = pos2gpu::plot_format::farming_k, strength = 2;
    FarmingReader reader = FarmingReader::stateless;
    std::string method = reader_calibration_method;
    long double margin = 2;
    std::string host_name, captured_at;
    uint16_t sampled_min_members = 0, sampled_max_members = 0;
    std::vector<FarmingStorageSample> storage;
    std::string_view coverage(uint16_t low, uint16_t high) const
    {
        if (!sampled_min_members) return "unknown-sampled-range";
        if (!low || !high) return "no-planned-members";
        return low < sampled_min_members || high > sampled_max_members ? "extrapolated" : "within-sampled-range";
    }
    bool operator==(ReaderCalibrationScope const&) const = default;
};
inline void validate_reader_calibration_scope(ReaderCalibrationScope const& scope)
{
    if (!pos2gpu::supported_plot_parameters(scope.k, scope.strength) ||
        scope.reader > FarmingReader::sparse ||
        scope.method != reader_calibration_method || !std::isfinite(scope.margin) || scope.margin < 1 ||
        bool(scope.sampled_min_members) != bool(scope.sampled_max_members) || scope.sampled_min_members > scope.sampled_max_members)
        throw std::runtime_error("unsupported or invalid reader calibration scope");
    if (scope.storage.size() > 64 || (!scope.storage.empty() && !scope.sampled_min_members))
        throw std::runtime_error("invalid number of calibrated storage devices");
    for (size_t i = 0; i < scope.storage.size(); ++i)
    {
        auto const& sample = scope.storage[i];
        if (!sample.valid_rates() || sample.device_key.size() != 64 ||
            sample.device_key.find_first_not_of("0123456789abcdef") != std::string::npos ||
            std::any_of(scope.storage.begin(), scope.storage.begin() + i,
                [&](auto const& other) { return sample.device_key == other.device_key; }))
            throw std::runtime_error("invalid or duplicate calibrated storage device");
    }
}
struct FarmingProfileMetadata
{
    std::string source = "assumed", captured_at, chia_version, host_name;
    std::string config_status = "not inspected", inventory_status = "unavailable";
    unsigned detected_logical_cpus = 0;
    uint64_t detected_available_memory_bytes = 0;
    bool inventory_available = false;
    uint64_t inventory_v1_files = 0, inventory_v2_files = 0, inventory_v2_members = 0;
    uint64_t inventory_failed_files = 0, inventory_no_key_files = 0;
    std::optional<ReaderCalibrationScope> reader_calibration;
    std::vector<std::string> assumptions{
        "CPU and memory budgets are model inputs, not Chia defaults or measured spare capacity.",
        "Reader CPU costs and storage service costs are assumed envelopes, not calibration measurements.",
        "Assessment covers this plotting job; other plots and services are not included."};
    bool operator==(FarmingProfileMetadata const&) const = default;
};
struct FarmingProfile : FarmingProfileMetadata
{
    FarmingConfig config;
    // Only a fresh local observation lacks a chosen layout policy. Saved
    // jobs and exported profiles always carry their resolved settings.
    bool observation_only = false;
};
inline void validate_reader_calibration_scope(FarmingProfileMetadata const& profile, FarmingConfig const& config)
{
    if (!profile.reader_calibration) return;
    auto const& scope = *profile.reader_calibration; validate_reader_calibration_scope(scope);
    if (scope.k != config.k || scope.strength != config.strength || scope.reader != config.reader)
        throw std::runtime_error("reader calibration scope differs from the requested k, strength or reader");
}
struct ChiaDetectionOptions
{
    std::filesystem::path root, executable;
    std::optional<unsigned> lookup_workers;
    std::chrono::milliseconds timeout{10000};
    uint64_t max_output_bytes = 16 * 1024 * 1024;
    uint64_t max_memory_bytes = 256 * 1024 * 1024;
    bool discover_chia = true;
};
// A read-only view for diagnostics. Never serialize the harvester's paths
// or plot identities into a saved hardware profile.
struct LoadedPlot
{
    std::string path, id;
    uint64_t size = 0, members = 0;
    std::optional<uint64_t> collection, bytes, group_k;
};
inline uint64_t farming_profile_metadata_memory(FarmingProfileMetadata const& profile)
{
    uint64_t bytes = sizeof(profile);
    auto add = [&](uint64_t amount) { bytes = amount > UINT64_MAX - bytes ? UINT64_MAX : bytes + amount; };
    auto string = [&](std::string const& value) { add(value.capacity()); add(1); };
    string(profile.source); string(profile.captured_at); string(profile.chia_version); string(profile.host_name);
    string(profile.config_status); string(profile.inventory_status);
    if (profile.assumptions.capacity() > (UINT64_MAX - bytes) / sizeof(std::string)) return UINT64_MAX;
    add(profile.assumptions.capacity() * sizeof(std::string));
    for (auto const& assumption : profile.assumptions) string(assumption);
    if (profile.reader_calibration)
    {
        auto const& scope = *profile.reader_calibration;
        string(scope.method); string(scope.host_name); string(scope.captured_at);
        add(scope.storage.capacity() * sizeof(FarmingStorageSample));
        for (auto const& sample : scope.storage) string(sample.device_key);
    }
    return bytes;
}
inline uint64_t farming_profile_memory(FarmingProfile const& profile)
{
    auto const bytes = farming_profile_metadata_memory(profile);
    auto const config_bytes = sizeof(FarmingProfile) - sizeof(FarmingProfileMetadata);
    return bytes > UINT64_MAX - config_bytes ? UINT64_MAX : bytes + config_bytes;
}
namespace profile_detail
{
inline void profile_require(bool condition, char const* message)
{ if (!condition) throw std::runtime_error(message); }
inline constexpr size_t profile_bytes = 16 * 1024 * 1024;
inline constexpr uint64_t parsing_memory_bytes = 256 * 1024 * 1024;
struct Json
{
    enum Kind { null, boolean, number, string, array, object } kind = null;
    std::string scalar;
    std::vector<Json> items;
    std::map<std::string, Json> fields;
};
// This boundary consumes both our public profile and Chia's documented JSON RPC
// output. Bound bytes, nesting and nodes before accepting any model inputs.
class JsonReader
{
    struct Records
    {
        std::string_view key;
        std::function<void(Json const&)> const& visit;
    };
    std::string_view text_;
    size_t position_ = 0, nodes_ = 0;
    uint64_t memory_limit_, memory_used_, node_limit_;
    bool native_bytes_ = false;
    Records const* records_ = nullptr;
    JsonReader(std::string const& input, uint64_t memory_limit, Records const& records)
        : text_(input), memory_limit_(memory_limit), memory_used_(input.capacity()), node_limit_(memory_limit / 512),
          native_bytes_(true), records_(&records)
    {
        // The capture stays live. Charge decoded strings with their records
        // instead of assuming every row's strings coexist in memory.
        profile_require(memory_used_ <= memory_limit_, "farm inventory input exceeds its parsing memory budget");
    }
    void charge(uint64_t bytes)
    {
        profile_require(bytes <= memory_limit_ - memory_used_, "farming profile JSON exceeds its parsing memory budget");
        memory_used_ += bytes;
    }
    void whitespace()
    { while (position_ < text_.size() && (text_[position_] == ' ' || text_[position_] == '\n' || text_[position_] == '\r' || text_[position_] == '\t')) ++position_; }
    char take()
    { profile_require(position_ < text_.size(), "truncated farming profile JSON"); return text_[position_++]; }
    bool consume(char value)
    { whitespace(); if (position_ == text_.size() || text_[position_] != value) return false; ++position_; return true; }
    unsigned hex(unsigned digits = 4)
    {
        unsigned value = 0;
        for (unsigned i = 0; i < digits; ++i)
        {
            char const c = take(); unsigned digit;
            if (c >= '0' && c <= '9') digit = unsigned(c - '0');
            else if (c >= 'a' && c <= 'f') digit = unsigned(c - 'a') + 10;
            else if (c >= 'A' && c <= 'F') digit = unsigned(c - 'A') + 10;
            else throw std::runtime_error("invalid farming profile JSON escape");
            value = (value << 4) | digit;
        }
        return value;
    }
    static void utf8(std::string& out, unsigned value)
    {
        if (value < 0x80) out += char(value);
        else if (value < 0x800) { out += char(0xc0 | (value >> 6)); out += char(0x80 | (value & 63)); }
        else if (value < 0x10000) { out += char(0xe0 | (value >> 12)); out += char(0x80 | ((value >> 6) & 63)); out += char(0x80 | (value & 63)); }
        else { out += char(0xf0 | (value >> 18)); out += char(0x80 | ((value >> 12) & 63)); out += char(0x80 | ((value >> 6) & 63)); out += char(0x80 | (value & 63)); }
    }
    std::string string(bool yaml = false)
    {
        profile_require(take() == '"', "expected farming profile JSON string"); std::string result;
        // Leave room for both buffers during growth, including a final UTF-8
        // sequence. Fixed node overhead covers inline strings.
        auto const limit = records_ ? (memory_limit_ - memory_used_) / 4 : UINT64_MAX;
        for (;;)
        {
            profile_require(result.size() <= limit, "farm inventory string exceeds its parsing memory budget");
            unsigned char const c = static_cast<unsigned char>(take());
            if (c == '"') { if (records_) charge(result.capacity()); return result; }
            profile_require(c >= 32, "control character in farming profile JSON string");
            if (c != '\\')
            {
                if (c < 0x80) { result += char(c); continue; }
                unsigned continuation = 0, value = 0, minimum = 0;
                if (c >= 0xc2 && c <= 0xdf) { continuation = 1; value = c & 31; minimum = 0x80; }
                else if (c >= 0xe0 && c <= 0xef) { continuation = 2; value = c & 15; minimum = 0x800; }
                else if (c >= 0xf0 && c <= 0xf4) { continuation = 3; value = c & 7; minimum = 0x10000; }
                else throw std::runtime_error("invalid farming profile JSON UTF-8");
                for (unsigned i = 0; i < continuation; ++i)
                { unsigned char const next = static_cast<unsigned char>(take()); profile_require((next & 0xc0) == 0x80, "invalid farming profile JSON UTF-8"); value = (value << 6) | (next & 63); }
                profile_require(value >= minimum && value <= 0x10ffff && (value < 0xd800 || value > 0xdfff), "invalid farming profile JSON UTF-8");
                utf8(result, value); continue;
            }
            char const escape = take();
            switch (escape)
            {
            case '"': result += '"'; break;
            case '\\': result += '\\'; break;
            case '/': result += '/'; break;
            case 'b': result += '\b'; break;
            case 'f': result += '\f'; break;
            case 'n': result += '\n'; break;
            case 'r': result += '\r'; break;
            case 't': result += '\t'; break;
            case 'u':
            {
                unsigned value = hex();
                if (value >= 0xd800 && value <= 0xdbff)
                {
                    profile_require(!yaml, "invalid YAML code point");
                    profile_require(take() == '\\' && take() == 'u', "missing farming profile JSON surrogate");
                    unsigned const low = hex();
                    profile_require(low >= 0xdc00 && low <= 0xdfff, "invalid farming profile JSON surrogate");
                    value = 0x10000 + ((value - 0xd800) << 10) + low - 0xdc00;
                }
                else profile_require(value < 0xdc00 || value > 0xdfff, "invalid farming profile JSON surrogate");
                utf8(result, value); break;
            }
            default:
            {
                profile_require(yaml, "invalid farming profile JSON escape");
                unsigned value;
                switch (escape)
                {
                case 'x': value = hex(2); break;
                case 'U': value = hex(8); break;
                case '0': value = 0; break;
                case 'a': value = 7; break;
                case 'v': value = 11; break;
                case 'e': value = 27; break;
                case ' ': value = 32; break;
                case 'N': value = 0x85; break;
                case '_': value = 0xa0; break;
                case 'L': value = 0x2028; break;
                case 'P': value = 0x2029; break;
                default: throw std::runtime_error("unsupported YAML escape");
                }
                profile_require(value <= 0x10ffff && (value < 0xd800 || value > 0xdfff), "invalid YAML code point");
                utf8(result, value); break;
            }
            }
        }
    }
    static void decode_native_text(Json& object)
    {
        if (object.fields.size() != 1 || object.fields.begin()->first != "bytes_hex") return;
        auto& encoded = object.fields.begin()->second;
        profile_require(encoded.kind == Json::string && encoded.scalar.size() % 2 == 0, "invalid bytes_hex text");
        auto bytes = std::move(encoded.scalar);
        for (size_t i = 0; i < bytes.size(); i += 2)
        {
            unsigned byte = 0;
            auto const end = bytes.data() + i + 2;
            auto const parsed = std::from_chars(bytes.data() + i, end, byte, 16);
            profile_require(parsed.ec == std::errc{} && parsed.ptr == end, "invalid bytes_hex text");
            bytes[i / 2] = static_cast<char>(byte);
        }
        bytes.resize(bytes.size() / 2);
        profile_require(!pos2gpu::valid_utf8(bytes), "use a JSON string for UTF-8 text");
        object = Json{Json::string, std::move(bytes), {}, {}};
    }
    Json value(unsigned depth, bool visit = false)
    {
        profile_require(depth <= 32 && ++nodes_ <= node_limit_, "farming profile JSON exceeds its structure limit");
        // Covers node temporaries, map allocation/key storage and vector growth
        // including the old vector while a larger allocation is constructed.
        static_assert(sizeof(Json) <= 128);
        charge(512);
        whitespace(); profile_require(position_ < text_.size(), "truncated farming profile JSON"); Json result;
        if (text_[position_] == '{')
        {
            ++position_; result.kind = Json::object;
            if (consume('}')) return result;
            do
            {
                whitespace(); auto key = string(); profile_require(consume(':'), "missing farming profile JSON colon");
                auto child = value(depth + 1, depth == 0 && records_ && key == records_->key);
                profile_require(result.fields.emplace(std::move(key), std::move(child)).second, "duplicate farming profile JSON key");
                if (consume('}')) {
                    if (native_bytes_) decode_native_text(result);
                    return result;
                }
            } while (consume(','));
            throw std::runtime_error("invalid farming profile JSON object");
        }
        if (text_[position_] == '[')
        {
            ++position_; result.kind = Json::array;
            if (consume(']')) return result;
            do
            {
                if (visit)
                {
                    // One live record at a time. Its decoded tree is gone before
                    // returning its budget. The caller charges retained data.
                    auto const memory = memory_used_;
                    auto const nodes = nodes_;
                    records_->visit(value(depth + 1));
                    memory_used_ = memory; nodes_ = nodes;
                }
                else result.items.push_back(value(depth + 1));
                if (consume(']')) return result;
            } while (consume(','));
            throw std::runtime_error("invalid farming profile JSON array");
        }
        if (text_[position_] == '"') { result.kind = Json::string; result.scalar = string(); return result; }
        for (auto const literal : {std::string_view("true"), std::string_view("false"), std::string_view("null")})
            if (text_.substr(position_, literal.size()) == literal)
            {
                position_ += literal.size(); result.kind = literal == "null" ? Json::null : Json::boolean;
                result.scalar = literal; return result;
            }
        size_t const start = position_;
        if (text_[position_] == '-') ++position_;
        profile_require(position_ < text_.size() && text_[position_] >= '0' && text_[position_] <= '9', "invalid farming profile JSON value");
        if (text_[position_] == '0') ++position_;
        else while (position_ < text_.size() && text_[position_] >= '0' && text_[position_] <= '9') ++position_;
        auto digits = [&]
        {
            size_t const before = position_;
            while (position_ < text_.size() && text_[position_] >= '0' && text_[position_] <= '9') ++position_;
            profile_require(position_ != before, "invalid farming profile JSON number");
        };
        if (position_ < text_.size() && text_[position_] == '.') { ++position_; digits(); }
        if (position_ < text_.size() && (text_[position_] == 'e' || text_[position_] == 'E'))
        { ++position_; if (position_ < text_.size() && (text_[position_] == '+' || text_[position_] == '-')) ++position_; digits(); }
        if (records_) charge(2 * (position_ - start));
        result.kind = Json::number; result.scalar = text_.substr(start, position_ - start); return result;
    }
public:
    explicit JsonReader(std::string_view text, uint64_t memory_limit = parsing_memory_bytes, uint64_t node_limit = 262144)
        : text_(text), memory_limit_(memory_limit), memory_used_(0), node_limit_(std::min(node_limit, memory_limit / 512))
    {
        // Input capture capacity plus decoded strings can each grow beyond
        // their used length. Charge both before allocating parsed structure.
        profile_require(text.size() <= memory_limit / 4, "farming profile JSON exceeds its parsing memory budget");
        memory_used_ = text.size() * 4;
    }
    Json read()
    { auto result = value(0); whitespace(); profile_require(position_ == text_.size(), "trailing farming profile JSON data"); return result; }
    // xchplot2 documents can encode native byte strings. External RPC uses its own JSON schema.
    Json read_native()
    { native_bytes_ = true; return read(); }
    // Consume a single top-level array, retaining its field for schema checks.
    // Discard all visited data if any part of the document fails validation.
    static Json read_native_records(std::string const& input, uint64_t memory_limit, std::string_view key,
        std::function<void(Json const&)> const& visit)
    { return JsonReader(input, memory_limit, Records{key, visit}).read(); }
    // Chia's YAML emitter also uses Latin-1, full Unicode and named escapes.
    std::string yaml_string()
    {
        auto result = string(true);
        profile_require(position_ == text_.size(), "unexpected text after quoted YAML scalar");
        return result;
    }
};
inline std::string read_text(std::istream& in, uint64_t limit)
{
    std::string text; char buffer[4096];
    while (in.read(buffer, sizeof(buffer)) || in.gcount())
    {
        profile_require(uint64_t(in.gcount()) <= limit - text.size(), "farming profile input exceeds its byte limit");
        text.append(buffer, size_t(in.gcount()));
    }
    profile_require(in.eof() && !in.bad(), "cannot read farming profile input"); return text;
}
inline Json const* field(Json const& object, char const* name)
{ profile_require(object.kind == Json::object, "expected farming profile JSON object"); auto at = object.fields.find(name); return at == object.fields.end() ? nullptr : &at->second; }
inline uint64_t integer(Json const& value)
{
    profile_require(value.kind == Json::number, "expected farming profile integer"); uint64_t result = 0;
    auto const parsed = std::from_chars(value.scalar.data(), value.scalar.data() + value.scalar.size(), result);
    profile_require(parsed.ec == std::errc{} && parsed.ptr == value.scalar.data() + value.scalar.size(), "invalid farming profile integer"); return result;
}
inline long double real(Json const& value)
{
    profile_require(value.kind == Json::number, "expected farming profile number");
    std::istringstream in(value.scalar); in.imbue(std::locale::classic()); long double result = 0; in >> result;
    profile_require(in && in.peek() == std::char_traits<char>::eof() && std::isfinite(result), "invalid farming profile number"); return result;
}
inline std::string text(Json const& value)
{ profile_require(value.kind == Json::string && value.scalar.size() <= 4096, "invalid farming profile text"); return value.scalar; }
inline bool boolean(Json const& value)
{ profile_require(value.kind == Json::boolean, "expected farming profile boolean"); return value.scalar == "true"; }
inline void quote(std::ostream& out, std::string_view value)
{
    pos2gpu::write_json_text(out, value);
}
inline void validate(FarmingConfig const& config)
{ farming_detail::validate(config, {}); }
} // namespace profile_detail

namespace profile_detail
{
inline FarmingProfile parse_farming_profile(Json const& document)
{
    auto const* nested = field(document, "farming_profile"); auto const& object = nested ? *nested : document;
    FarmingProfile result; auto& c = result.config;
    auto const* schema = field(object, "schema_version");
    profile_require(schema && integer(*schema) >= 1 && integer(*schema) <= 4, "unsupported or missing farming profile schema_version");
    auto const* model = field(object, "model");
    profile_require(model && (text(*model) == farming_model_identity || text(*model) == farming_standby_model_identity ||
        text(*model) == farming_sparse_model_identity),
        "farming profile model differs from this build");
    auto set_integer = [&](char const* name, auto& target)
    {
        if (auto p = field(object, name))
        {
            auto const value = integer(*p);
            profile_require(value <= uint64_t(std::numeric_limits<std::remove_reference_t<decltype(target)>>::max()), "farming profile integer overflows");
            target = std::remove_reference_t<decltype(target)>(value);
        }
    };
    auto set_real = [&](char const* name, long double& target) { if (auto p = field(object, name)) target = real(*p); };
    auto set_text = [&](char const* name, std::string& target) { if (auto p = field(object, name)) target = text(*p); };
    if (auto p = field(object, "reader"))
    {
        auto const value = farming_reader(text(*p));
        profile_require(value.has_value(), "invalid farming profile reader");
        c.reader = *value;
    }
    profile_require((c.reader == FarmingReader::sparse) == (text(*model) == farming_sparse_model_identity),
        "farming profile model differs from the selected reader");
    if (auto p = field(object, "objective"))
    {
        auto const objective = farming_objective(text(*p));
        profile_require(objective.has_value(), "invalid farming profile objective");
        c.objective = *objective;
    }
    set_integer("standby_seconds", c.standby_seconds); set_integer("wake_ms", c.wake_ms);
    set_integer("harvester_cores", c.harvester_cores); set_integer("lookup_workers", c.lookup_workers);
    set_integer("memory_bytes", c.memory_bytes); set_integer("index_cache_bytes", c.index_cache_bytes);
    set_integer("filter_bits", c.filter_bits); set_integer("future_filter_bits", c.future_filter_bits);
    set_integer("max_eligible_groups", c.max_eligible_families_per_resource);
    set_integer("lookup_memory_per_member", c.lookup_memory_per_member);
    set_real("deadline_seconds", c.deadline_seconds); set_real("challenge_seconds", c.challenge_seconds);
    set_real("chain_seconds_per_member", c.chain_seconds_per_member); set_real("index_seconds_per_entry", c.index_seconds_per_entry);
    set_real("compressed_index_bytes_per_entry", c.compressed_index_bytes_per_entry);
    set_real("cpu_work_weight", c.cpu_work_weight); set_real("io_work_weight", c.io_work_weight);
    set_text("source", result.source); set_text("captured_at", result.captured_at); set_text("chia_version", result.chia_version);
    set_text("host_name", result.host_name);
    set_text("config_status", result.config_status); set_text("inventory_status", result.inventory_status);
    set_integer("detected_logical_cpus", result.detected_logical_cpus);
    set_integer("detected_available_memory_bytes", result.detected_available_memory_bytes);
    if (auto p = field(object, "inventory_available")) result.inventory_available = boolean(*p);
    set_integer("inventory_v1_files", result.inventory_v1_files); set_integer("inventory_v2_files", result.inventory_v2_files);
    set_integer("inventory_v2_members", result.inventory_v2_members); set_integer("inventory_failed_files", result.inventory_failed_files);
    set_integer("inventory_no_key_files", result.inventory_no_key_files);
    if (result.inventory_available)
        for (auto name : {"inventory_v1_files", "inventory_v2_files", "inventory_v2_members", "inventory_failed_files", "inventory_no_key_files"})
            profile_require(field(object, name), "incomplete farming profile inventory snapshot");
    if (auto p = field(object, "assumptions"))
    {
        profile_require(p->kind == Json::array && p->items.size() <= 64, "invalid farming profile assumptions");
        result.assumptions.clear(); for (auto const& item : p->items) result.assumptions.push_back(text(item));
    }
    auto const* calibration = field(object, "reader_calibration");
    profile_require((integer(*schema) >= 2) == bool(calibration), "reader calibration scope requires a versioned farming profile");
    if (calibration)
    {
        profile_require(calibration->kind == Json::object, "invalid reader calibration scope");
        // Uncalibrated hardware settings are portable. Measured lookup
        // costs belong to a particular file layout. The original reports
        // predate the format field and always measured PoS2 1.0.
        auto const* format = field(*calibration, "plot_format");
        auto matches_format = [](Json const& container)
        {
            auto const* value = field(container, "plot_format");
            return !value || text(*value) == pos2gpu::plot_format::current;
        };
        profile_require((format ? text(*format) == pos2gpu::plot_format::current :
                pos2gpu::plot_format::current == pos2gpu::plot_format::pos2_1_0) &&
            matches_format(object) && (!nested || matches_format(document)),
            "The reader measurements are for a different plot format. Calibrate with plots made by this build or omit the profile.");
        for (auto name : {"k", "strength", "reader", "method", "margin", "host_name", "captured_at"})
            profile_require(field(*calibration, name), "incomplete reader calibration scope");
        ReaderCalibrationScope scope;
        auto const k = integer(*field(*calibration, "k")), strength = integer(*field(*calibration, "strength"));
        profile_require(k <= UINT8_MAX && strength <= UINT8_MAX, "reader calibration parameters overflow");
        scope.k = uint8_t(k); scope.strength = uint8_t(strength);
        auto const reader = farming_reader(text(*field(*calibration, "reader")));
        profile_require(reader.has_value(), "invalid calibrated reader");
        scope.reader = *reader;
        scope.method = text(*field(*calibration, "method")); scope.margin = real(*field(*calibration, "margin"));
        scope.host_name = text(*field(*calibration, "host_name")); scope.captured_at = text(*field(*calibration, "captured_at"));
        auto const* range = field(*calibration, "sampled_members");
        profile_require(bool(range) == (integer(*schema) >= 3), "sampled membership requires farming profile schema_version 3 or newer");
        auto const* devices = field(*calibration, "storage");
        profile_require(bool(devices) == (integer(*schema) == 4), "scoped storage measurements require farming profile schema_version 4");
        if (devices)
        {
            profile_require(devices->kind == Json::array && !devices->items.empty() && devices->items.size() <= 64,
                "invalid calibrated storage device list");
            for (auto const& device : devices->items)
            {
                for (auto key : {"device_key", "read_bytes_per_second", "access_ns", "concurrency"})
                    profile_require(field(device, key), "incomplete calibrated storage device");
                auto const slots = integer(*field(device, "concurrency"));
                profile_require(slots <= 4, "invalid calibrated storage concurrency");
                scope.storage.push_back({text(*field(device, "device_key")), integer(*field(device, "read_bytes_per_second")),
                    integer(*field(device, "access_ns")), unsigned(slots)});
            }
        }
        auto read_range = [&](Json const& object)
        {
            auto const* minimum = field(object, "min"); auto const* maximum = field(object, "max");
            profile_require(minimum && maximum, "incomplete calibration membership range");
            auto const low = integer(*minimum), high = integer(*maximum);
            profile_require(low && low <= high && high <= UINT16_MAX, "invalid calibration membership range");
            profile_require(!scope.sampled_min_members || (low == scope.sampled_min_members && high == scope.sampled_max_members),
                "report and profile calibration membership differ");
            scope.sampled_min_members = uint16_t(low); scope.sampled_max_members = uint16_t(high);
        };
        if (range) read_range(*range);
        // Original full calibration reports retained the range outside their
        // schema-2 profile. A standalone legacy profile has unknown coverage.
        auto const* measured = field(document, "reader_calibration");
        if (nested && measured && measured->kind == Json::boolean && boolean(*measured))
            if (auto const* outer = field(document, "sampled_members")) read_range(*outer);
        validate_reader_calibration_scope(scope); result.reader_calibration = std::move(scope);
        c.k = result.reader_calibration->k; c.strength = result.reader_calibration->strength;
    }
    validate_reader_calibration_scope(result, c); validate(c); return result;
}
} // namespace profile_detail
inline FarmingProfile read_farming_profile(std::istream& in, uint64_t max_memory_bytes = profile_detail::parsing_memory_bytes)
{
    using namespace profile_detail;
    return parse_farming_profile(JsonReader(read_text(in, std::min<uint64_t>(profile_bytes, max_memory_bytes / 4)), max_memory_bytes).read_native());
}
inline std::optional<FarmingProfile> read_replot_farming_profile(std::istream& in, uint64_t max_memory_bytes = profile_detail::parsing_memory_bytes)
{
    using namespace profile_detail;
    auto const document = JsonReader(read_text(in, max_memory_bytes / 4), max_memory_bytes, max_memory_bytes / 512).read_native();
    // Resource-only migration inputs do not claim an ordinary reader profile.
    // Their resource policy is validated separately by the migration planner.
    auto const* kind = field(document, "kind");
    bool const inventory = kind && kind->kind == Json::string && kind->scalar == "farm-inventory";
    bool const ordinary = field(document, "farming_profile") || field(document, "model") ||
        (field(document, "schema_version") && !inventory);
    auto const* schema = field(document, "schema"); auto const* resources = field(document, "resources");
    auto const* workloads = field(document, "workloads");
    bool const raw_resources = schema && schema->kind == Json::number && resources && resources->kind == Json::array &&
        workloads && workloads->kind == Json::array;
    if (!ordinary && (field(document, "farm_resources") || raw_resources)) return {};
    return parse_farming_profile(document);
}
inline void write_farming_profile_json(std::ostream& out, FarmingProfile const& value,
    std::string_view format = pos2gpu::plot_format::current)
{
    using profile_detail::quote;
    profile_detail::validate(value.config);
    validate_reader_calibration_scope(value, value.config);
    std::ostringstream text; text.imbue(std::locale::classic());
    text << std::setprecision(std::numeric_limits<long double>::max_digits10);
    auto const& c = value.config;
    auto const schema = !value.reader_calibration ? 1 : !value.reader_calibration->storage.empty() ? 4 :
        value.reader_calibration->sampled_min_members ? 3 : 2;
    text << "{\"schema_version\":" << schema
        << ",\"model\":"; quote(text, c.reader == FarmingReader::sparse ? farming_sparse_model_identity :
            farming_standby_policy(c) ? farming_standby_model_identity : farming_model_identity);
    text << ",\"reader\":"; quote(text, farming_reader_name(c.reader));
    text << ",\"objective\":"; quote(text, farming_objective_name(c.objective));
    if (farming_standby_policy(c)) text << ",\"standby_seconds\":" << c.standby_seconds << ",\"wake_ms\":" << c.wake_ms;
    text << ",\"harvester_cores\":" << c.harvester_cores << ",\"lookup_workers\":" << c.lookup_workers
        << ",\"memory_bytes\":" << c.memory_bytes << ",\"index_cache_bytes\":" << c.index_cache_bytes
        << ",\"filter_bits\":" << unsigned(c.filter_bits) << ",\"future_filter_bits\":" << unsigned(c.future_filter_bits)
        << ",\"max_eligible_groups\":" << c.max_eligible_families_per_resource
        << ",\"lookup_memory_per_member\":" << c.lookup_memory_per_member
        << ",\"deadline_seconds\":" << c.deadline_seconds << ",\"challenge_seconds\":" << c.challenge_seconds
        << ",\"chain_seconds_per_member\":" << c.chain_seconds_per_member << ",\"index_seconds_per_entry\":" << c.index_seconds_per_entry
        << ",\"compressed_index_bytes_per_entry\":" << c.compressed_index_bytes_per_entry
        << ",\"cpu_work_weight\":" << c.cpu_work_weight << ",\"io_work_weight\":" << c.io_work_weight;
    auto string = [&](char const* name, std::string const& contents) { text << ",\"" << name << "\":"; quote(text, contents); };
    string("source", value.source); string("captured_at", value.captured_at); string("chia_version", value.chia_version);
    string("host_name", value.host_name);
    string("config_status", value.config_status); string("inventory_status", value.inventory_status);
    if (value.reader_calibration)
    {
        auto const& scope = *value.reader_calibration;
        text << ",\"reader_calibration\":{\"k\":" << unsigned(scope.k) << ",\"strength\":" << unsigned(scope.strength)
            << ",\"reader\":"; quote(text, farming_reader_name(scope.reader));
        text << ",\"plot_format\":"; quote(text, format);
        text << ",\"method\":"; quote(text, scope.method); text << ",\"margin\":" << scope.margin << ",\"host_name\":";
        quote(text, scope.host_name); text << ",\"captured_at\":"; quote(text, scope.captured_at);
        if (scope.sampled_min_members) text << ",\"sampled_members\":{\"min\":" << scope.sampled_min_members
            << ",\"max\":" << scope.sampled_max_members << '}';
        if (!scope.storage.empty())
        {
            text << ",\"storage\":[";
            for (auto const& sample : scope.storage)
            {
                if (&sample != &scope.storage.front()) text << ',';
                text << "{\"device_key\":"; quote(text, sample.device_key);
                text << ",\"read_bytes_per_second\":" << sample.read_bytes_per_second << ",\"access_ns\":" << sample.access_ns
                    << ",\"concurrency\":" << sample.concurrency << '}';
            }
            text << ']';
        }
        text << '}';
    }
    text << ",\"detected_logical_cpus\":" << value.detected_logical_cpus
        << ",\"detected_available_memory_bytes\":" << value.detected_available_memory_bytes
        << ",\"inventory_available\":" << (value.inventory_available ? "true" : "false")
        << ",\"inventory_v1_files\":" << value.inventory_v1_files << ",\"inventory_v2_files\":" << value.inventory_v2_files
        << ",\"inventory_v2_members\":" << value.inventory_v2_members << ",\"inventory_failed_files\":" << value.inventory_failed_files
        << ",\"inventory_no_key_files\":" << value.inventory_no_key_files << ",\"assumptions\":[";
    bool comma = false; for (auto const& assumption : value.assumptions)
    { if (comma) text << ','; comma = true; quote(text, assumption); }
    text << "]}"; out << text.str();
}

namespace profile_detail
{
inline std::wstring windows_argument(std::wstring_view value)
{
    std::wstring result = L"\""; size_t slashes = 0;
    for (wchar_t c : value)
    {
        if (c == L'\\') { ++slashes; continue; }
        result.append(c == L'"' ? slashes * 2 + 1 : slashes, L'\\'); slashes = 0; result += c;
    }
    result.append(slashes * 2, L'\\'); return result + L'"';
}
struct ProcessResult
{ bool started = false, timed_out = false, limit_exceeded = false; int exit_code = -1; std::string output; };
inline ProcessResult run_query(std::filesystem::path const& executable, std::vector<std::filesystem::path> const& parameters,
    std::chrono::milliseconds timeout, uint64_t limit)
{
    ProcessResult result; auto const deadline = std::chrono::steady_clock::now() + timeout;
#ifdef _WIN32
    HANDLE read = nullptr, write = nullptr; SECURITY_ATTRIBUTES attributes{sizeof(attributes), nullptr, TRUE};
    if (!::CreatePipe(&read, &write, &attributes, 0)) return result;
    if (!::SetHandleInformation(read, HANDLE_FLAG_INHERIT, 0))
    { ::CloseHandle(read); ::CloseHandle(write); return result; }
    HANDLE input = ::CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
        &attributes, OPEN_EXISTING, 0, nullptr);
    if (input == INVALID_HANDLE_VALUE) { ::CloseHandle(read); ::CloseHandle(write); return result; }
    std::wstring command = windows_argument(executable.wstring());
    for (auto const& parameter : parameters) command += L" " + windows_argument(parameter.wstring());
    STARTUPINFOW startup{}; startup.cb = sizeof(startup); startup.dwFlags = STARTF_USESTDHANDLES;
    startup.hStdOutput = write; startup.hStdError = write; startup.hStdInput = input;
    PROCESS_INFORMATION process{};
    result.started = ::CreateProcessW(nullptr, command.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW, nullptr, nullptr, &startup, &process);
    ::CloseHandle(input); ::CloseHandle(write);
    if (!result.started) { ::CloseHandle(read); return result; }
    bool done = false;
    for (;;)
    {
        if (std::chrono::steady_clock::now() >= deadline) { result.timed_out = true; break; }
        DWORD available = 0;
        if (::PeekNamedPipe(read, nullptr, 0, nullptr, &available, nullptr) && available)
        {
            char buffer[4096]; DWORD count = 0;
            if (::ReadFile(read, buffer, std::min<DWORD>(available, sizeof(buffer)), &count, nullptr) && count)
            {
                if (count > limit - result.output.size()) { result.limit_exceeded = true; break; }
                result.output.append(buffer, count); continue;
            }
        }
        if (done) break;
        auto const state = ::WaitForSingleObject(process.hProcess, 0);
        // A final write can land between PeekNamedPipe and process exit.
        if (state == WAIT_OBJECT_0) { done = true; continue; }
        if (state != WAIT_TIMEOUT) break;
        ::WaitForSingleObject(process.hProcess, 20);
    }
    if (!done) { ::TerminateProcess(process.hProcess, 1); ::WaitForSingleObject(process.hProcess, INFINITE); }
    DWORD code = 0; if (::GetExitCodeProcess(process.hProcess, &code)) result.exit_code = int(code);
    ::CloseHandle(process.hThread); ::CloseHandle(process.hProcess); ::CloseHandle(read);
#else
    struct Pipe
    {
        int fd[2]{-1, -1};
        ~Pipe() { for (int value : fd) if (value >= 0) ::close(value); }
    } pipe;
#ifdef __linux__
    if (::pipe2(pipe.fd, O_CLOEXEC)) return result;
#else
    if (::pipe(pipe.fd)) return result;
    for (int value : pipe.fd) if (::fcntl(value, F_SETFD, FD_CLOEXEC) < 0) return result;
#endif
    for (int& fd : pipe.fd) if (fd <= STDERR_FILENO)
    {
        int const moved = ::fcntl(fd, F_DUPFD_CLOEXEC, STDERR_FILENO + 1);
        if (moved < 0) return result;
        ::close(fd); fd = moved;
    }
    if (::fcntl(pipe.fd[0], F_SETFL, O_NONBLOCK) < 0) return result;
    posix_spawn_file_actions_t actions;
    if (::posix_spawn_file_actions_init(&actions)) return result;
    int error = ::posix_spawn_file_actions_addopen(&actions, STDIN_FILENO, "/dev/null", O_RDONLY, 0);
    if (!error) error = ::posix_spawn_file_actions_adddup2(&actions, pipe.fd[1], STDOUT_FILENO);
    if (!error) error = ::posix_spawn_file_actions_adddup2(&actions, pipe.fd[1], STDERR_FILENO);
    if (!error) error = ::posix_spawn_file_actions_addclose(&actions, pipe.fd[0]);
    if (!error) error = ::posix_spawn_file_actions_addclose(&actions, pipe.fd[1]);
    std::vector<std::string> arguments{executable.string()};
    for (auto const& parameter : parameters) arguments.push_back(parameter.string());
    std::vector<char*> argv; for (auto& argument : arguments) argv.push_back(argument.data()); argv.push_back(nullptr);
    pid_t child = 0;
    if (!error) error = ::posix_spawnp(&child, argv.front(), &actions, nullptr, argv.data(), environ);
    ::posix_spawn_file_actions_destroy(&actions); ::close(pipe.fd[1]); pipe.fd[1] = -1;
    if (error) return result;
    result.started = true;
    int status = 0; bool done = false, eof = false;
    for (;;)
    {
        if (std::chrono::steady_clock::now() >= deadline) { result.timed_out = true; break; }
        char buffer[4096]; auto const count = ::read(pipe.fd[0], buffer, sizeof(buffer));
        if (count > 0)
        {
            if (uint64_t(count) > limit - result.output.size()) { result.limit_exceeded = true; break; }
            result.output.append(buffer, size_t(count)); continue;
        }
        if (!count) eof = true;
        else if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) break;
        if (!done)
        {
            auto const waited = ::waitpid(child, &status, WNOHANG);
            if (waited == child) done = true;
            else if (waited < 0 && errno != EINTR)
            {
                // An automatically reaped child no longer belongs to us.
                if (errno == ECHILD) return result;
                break;
            }
        }
        if (done && eof) break;
        pollfd descriptor{eof ? -1 : pipe.fd[0], POLLIN, 0}; ::poll(&descriptor, 1, 20);
    }
    if (!done)
    {
        ::kill(child, SIGKILL);
        pid_t waited;
        do { waited = ::waitpid(child, &status, 0); } while (waited < 0 && errno == EINTR);
        if (waited != child) return result;
    }
    if (WIFEXITED(status)) result.exit_code = WEXITSTATUS(status);
#endif
    return result;
}
inline ProcessResult run_chia(std::filesystem::path const& executable, std::filesystem::path const& root,
    char const* endpoint, std::chrono::milliseconds timeout, uint64_t limit)
{ return run_query(executable, {"--root-path", root, "rpc", "harvester", endpoint}, timeout, limit); }
inline std::string process_status(ProcessResult const& value)
{
    if (!value.started) return "unavailable: Chia CLI could not be started";
    if (value.timed_out) return "unavailable: Chia RPC timed out";
    if (value.limit_exceeded) return "unavailable: Chia RPC output exceeded its byte limit";
    if (value.exit_code) return "unavailable: Chia RPC failed";
    return {};
}
struct ChiaConfig
{
    std::optional<unsigned> workers;
    bool local_rpc = false;
    std::string rpc_hostname, status;
    // Diagnostic only. The running services can still be using older settings.
    std::string farmer_network, solver_network;
};
inline std::string_view trim(std::string_view value)
{
    while (!value.empty() && (value.front() == ' ' || value.front() == '\r')) value.remove_prefix(1);
    while (!value.empty() && (value.back() == ' ' || value.back() == '\r')) value.remove_suffix(1);
    return value;
}
inline std::string network_scalar(std::string_view value)
{
    auto const comment = value.find(" #");
    if (comment != value.npos) value = trim(value.substr(0, comment));
    if (value.size() >= 2 && ((value.front() == '"' && value.back() == '"') || (value.front() == '\'' && value.back() == '\'')))
        value = value.substr(1, value.size() - 2);
    if (value.size() > 64 || value.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-") != value.npos)
        return {};
    return std::string(value);
}
// Intentionally not a YAML implementation: only conventional block mappings
// with a plain integer num_threads are accepted. Aliases/merges/flow mappings
// that could change these values leave detection explicitly unsupported.
inline ChiaConfig read_chia_config(std::istream& input, uint64_t max_memory_bytes = parsing_memory_bytes)
{
    ChiaConfig result; result.status = "unsupported: expected conventional harvester.num_threads YAML scalar";
    auto unsupported = [&] { result.workers.reset(); result.local_rpc = false; result.rpc_hostname.clear(); return result; };
    auto contents = read_text(input, max_memory_bytes / 4); std::istringstream lines(std::move(contents));
    bool harvester = false, seen_harvester = false, seen_workers = false, seen_host = false;
    std::string network_anchor;
    std::string* service = nullptr;
    bool seen_farmer = false, seen_solver = false, seen_network = false;
    size_t direct_indent = 0;
    for (std::string line; std::getline(lines, line);)
    {
        auto value = trim(line); if (value.empty() || value.front() == '#') continue;
        if (value.front() == '\t' || line.find('\t') != line.npos || value == "---" || value == "..." || value.starts_with("%")) return unsupported();
        size_t const indent = line.find_first_not_of(' ');
        if (!indent)
        {
            harvester = false; service = nullptr; direct_indent = 0;
            auto const colon = value.find(':');
            if (colon == value.npos || value.substr(0, colon).find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_") != value.npos)
                return unsupported();
            if (value.starts_with("<<:")) return unsupported();
            if (value.starts_with("selected_network:"))
            {
                auto const tail = trim(value.substr(colon + 1));
                constexpr std::string_view anchor = "&selected_network ";
                if (tail.starts_with(anchor)) network_anchor = network_scalar(trim(tail.substr(anchor.size())));
            }
            else if (value.starts_with("farmer:") || value.starts_with("solver:"))
            {
                bool const farmer = value.starts_with("farmer:");
                auto& seen = farmer ? seen_farmer : seen_solver;
                auto& name = farmer ? result.farmer_network : result.solver_network;
                auto const tail = trim(value.substr(colon + 1));
                if (!seen && (tail.empty() || tail.front() == '#')) service = &name;
                name.clear(); seen = true; seen_network = false;
            }
            else if (value.starts_with("harvester:"))
            {
                if (seen_harvester) return unsupported();
                seen_harvester = true;
                auto const tail = trim(value.substr(10));
                if (!tail.empty() && tail.front() != '#') return unsupported();
                harvester = true; direct_indent = 0;
            }
            else if (value.starts_with("self_hostname:"))
            {
                if (seen_host) return unsupported();
                seen_host = true;
                auto host = trim(value.substr(14));
                if (host.starts_with("&self_hostname ")) host = trim(host.substr(15));
                auto const comment = host.find(" #"); if (comment != host.npos) host = trim(host.substr(0, comment));
                if (host.size() >= 2 && ((host.front() == '"' && host.back() == '"') || (host.front() == '\'' && host.back() == '\'')))
                    host = host.substr(1, host.size() - 2);
                if (host.empty() || host.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-:") != host.npos) return unsupported();
                result.rpc_hostname = host;
                result.local_rpc = host == "localhost" || host == "127.0.0.1" || host == "::1";
            }
            continue;
        }
        if (service)
        {
            // Only direct keys count. Do not infer a service override from
            // a top-level default, a peer, an unknown alias or a merge.
            if (!direct_indent) direct_indent = indent;
            if (indent < direct_indent || (indent == direct_indent && value.starts_with("<<:")))
            { service->clear(); service = nullptr; }
            else if (indent == direct_indent && value.starts_with("selected_network:"))
            {
                auto tail = trim(value.substr(17));
                auto const comment = tail.find(" #"); if (comment != tail.npos) tail = trim(tail.substr(0, comment));
                if (seen_network) service->clear();
                else *service = tail == "*selected_network" ? network_anchor : network_scalar(tail);
                seen_network = true;
            }
            continue;
        }
        if (!harvester) continue;
        if (!direct_indent) direct_indent = indent;
        if (indent < direct_indent) return unsupported();
        if (indent != direct_indent) continue;
        if (!value.starts_with("- "))
        {
            auto const colon = value.find(':');
            if (colon == value.npos || value.substr(0, colon).find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_") != value.npos)
                return unsupported();
        }
        if (value.starts_with("<<:")) return unsupported();
        if (!value.starts_with("num_threads:")) continue;
        if (seen_workers) return unsupported();
        seen_workers = true;
        if (value.size() <= 12 || value[12] != ' ') return unsupported();
        auto worker_text = trim(value.substr(12));
        auto const comment = worker_text.find(" #"); if (comment != worker_text.npos) worker_text = trim(worker_text.substr(0, comment));
        unsigned workers = 0; auto const parsed = std::from_chars(worker_text.data(), worker_text.data() + worker_text.size(), workers);
        if (parsed.ec != std::errc{} || parsed.ptr != worker_text.data() + worker_text.size() || !workers || workers > 1024) return unsupported();
        result.workers = workers;
    }
    if (!seen_harvester || !seen_workers) { result.workers.reset(); return result; }
    result.status = "observed harvester.num_threads; running service may require restart after config changes";
    return result;
}
#ifdef _WIN32
struct WindowsCpuScope
{
    // Per-group process affinity, and the subset available to new work.
    // CPU sets are soft assignments. Only a hard mask can bound the CPU
    // time of every thread in a process for an own-work discount.
    std::vector<KAFFINITY> hard, usable;
    unsigned processors() const
    {
        unsigned count = 0;
        for (auto mask : usable) count += std::popcount(mask);
        return count;
    }
    bool contains_process(WindowsCpuScope const& process) const
    {
        if (usable.size() != process.hard.size()) return false;
        for (size_t i = 0; i < usable.size(); ++i) if (process.hard[i] & ~usable[i]) return false;
        return true;
    }
};
struct WindowsCpuSet
{
    ULONG id;
    WORD group;
    KAFFINITY bit;
};
struct WindowsThreadCpus
{
    GROUP_AFFINITY affinity{};
    std::vector<ULONG> selected;
};
using WindowsCpuSetIds = BOOL (WINAPI*)(HANDLE, PULONG, ULONG, PULONG);
inline bool windows_selected_cpus(HANDLE target, WindowsCpuSetIds query, std::vector<ULONG>& ids)
{
    ULONG length = 0;
    if (!query(target, nullptr, 0, &length) && ::GetLastError() != ERROR_INSUFFICIENT_BUFFER) return false;
    if (length)
    {
        ids.resize(length);
        if (!query(target, ids.data(), length, &length) || length > ids.size()) return false;
        ids.resize(length);
        std::sort(ids.begin(), ids.end());
    }
    return true;
}
inline bool windows_thread_cpus(HANDLE process, WindowsCpuSetIds selected, std::vector<WindowsThreadCpus>& threads)
{
    struct Close { HANDLE handle; ~Close() { if (handle && handle != INVALID_HANDLE_VALUE) ::CloseHandle(handle); } };
    DWORD const pid = ::GetProcessId(process);
    Close snapshot{::CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0)};
    THREADENTRY32 entry{}; entry.dwSize = sizeof(entry);
    if (!pid || snapshot.handle == INVALID_HANDLE_VALUE || !::Thread32First(snapshot.handle, &entry)) return false;
    do
    {
        if (entry.th32OwnerProcessID != pid) continue;
        Close thread{::OpenThread(THREAD_QUERY_LIMITED_INFORMATION, FALSE, entry.th32ThreadID)};
        if (!thread.handle)
        {
            if (::GetLastError() == ERROR_INVALID_PARAMETER) continue; // Exited since the snapshot.
            return false;
        }
        auto const owner = ::GetProcessIdOfThread(thread.handle);
        if (!owner) return false;
        if (owner != pid) continue; // Thread id was reused.
        WindowsThreadCpus current;
        if (!::GetThreadGroupAffinity(thread.handle, &current.affinity) ||
            (selected && !windows_selected_cpus(thread.handle, selected, current.selected)))
        {
            DWORD status;
            if (::GetExitCodeThread(thread.handle, &status) && status != STILL_ACTIVE) continue;
            return false;
        }
        threads.push_back(std::move(current));
    } while (::Thread32Next(snapshot.handle, &entry));
    return ::GetLastError() == ERROR_NO_MORE_FILES && !threads.empty();
}
inline std::optional<WindowsCpuScope> windows_process_cpus(std::vector<WORD> const& groups,
    KAFFINITY affinity, KAFFINITY system, std::vector<KAFFINITY> const& active, std::vector<KAFFINITY> const& available,
    std::vector<WindowsCpuSet> const& cpu_sets, std::vector<ULONG> const& defaults, std::vector<WindowsThreadCpus> const& threads)
{
    if (groups.empty() || active.size() != available.size() ||
        (groups.size() == 1 && (!affinity || (affinity & ~system))) || (groups.size() > 1 && threads.empty())) return {};
    WindowsCpuScope scope; scope.hard.resize(active.size()); scope.usable.resize(active.size());
    for (WORD group : groups)
    {
        if (group >= active.size() || scope.hard[group] || !active[group] ||
            (groups.size() == 1 && (affinity & ~active[group]))) return {};
        // A thread's primary-group mask cannot bound its process CPU time
        // on Windows 11 or Server 2022. Keep all possible groups for credit.
        scope.hard[group] = groups.size() == 1 ? affinity : active[group];
    }
    auto select = [&](std::vector<ULONG> const& ids)
    {
        if (ids.empty()) return available;
        std::vector<KAFFINITY> masks(active.size());
        for (auto const& cpu : cpu_sets) if (std::binary_search(ids.begin(), ids.end(), cpu.id)) masks[cpu.group] |= cpu.bit;
        return masks;
    };
    auto const process_sets = select(defaults);
    if (groups.size() == 1)
    {
        auto const group = groups.front(); scope.usable[group] = scope.hard[group] & process_sets[group];
        return scope;
    }
    bool spanning = affinity && affinity == system;
    for (auto const& thread : threads)
    {
        auto const group = thread.affinity.Group; auto const mask = thread.affinity.Mask;
        if (group >= active.size() || !scope.hard[group] || !mask || (mask & ~active[group])) return {};
        // Default spanning threads share a primary group and its full mask.
        // Explicit multigroup affinity can instead return *zero* process masks.
        spanning &= group == threads.front().affinity.Group && mask == active[group];
    }
    for (auto const& thread : threads)
    {
        auto const selected = thread.selected.empty() ? std::vector<KAFFINITY>{} : select(thread.selected);
        auto const& allowed = thread.selected.empty() ? process_sets : selected;
        if (spanning)
            for (auto group : groups) scope.usable[group] |= scope.hard[group] & allowed[group];
        else
            scope.usable[thread.affinity.Group] |= thread.affinity.Mask & allowed[thread.affinity.Group];
    }
    return scope;
}
inline std::optional<WindowsCpuScope> windows_cpu_scope(HANDLE process = ::GetCurrentProcess())
{
    WORD const count = ::GetActiveProcessorGroupCount();
    if (!count) return {};
    USHORT n = count;
    std::vector<USHORT> groups(count);
    DWORD_PTR affinity = 0, system = 0;
    if (!::GetProcessGroupAffinity(process, &n, groups.data()) || !n || n > count ||
        !::GetProcessAffinityMask(process, &affinity, &system)) return {};
    groups.resize(n);
    using CpuSets = BOOL (WINAPI*)(PSYSTEM_CPU_SET_INFORMATION, ULONG, PULONG, HANDLE, ULONG);
    auto const kernel = ::GetModuleHandleW(L"kernel32.dll");
    static auto const defaults = reinterpret_cast<WindowsCpuSetIds>(::GetProcAddress(kernel, "GetProcessDefaultCpuSets"));
    static auto const selected = reinterpret_cast<WindowsCpuSetIds>(::GetProcAddress(kernel, "GetThreadSelectedCpuSets"));
    static auto const cpu_sets = reinterpret_cast<CpuSets>(::GetProcAddress(kernel, "GetSystemCpuSetInformation"));
    std::vector<KAFFINITY> active(count), available(count);
    std::vector<WindowsCpuSet> ids;
    std::vector<ULONG> process_sets;
    if (defaults && selected && cpu_sets)
    {
        if (!windows_selected_cpus(process, defaults, process_sets)) return {};
        ULONG length = 0;
        if (cpu_sets(nullptr, 0, &length, process, 0) || ::GetLastError() != ERROR_INSUFFICIENT_BUFFER || !length) return {};
        std::vector<BYTE> buffer(length);
        if (!cpu_sets(reinterpret_cast<PSYSTEM_CPU_SET_INFORMATION>(buffer.data()), length, &length, process, 0) ||
            length > buffer.size()) return {};
        for (size_t offset = 0; offset < length;)
        {
            SYSTEM_CPU_SET_INFORMATION record{};
            if (length - offset < sizeof(record.Size) + sizeof(record.Type)) return {};
            std::memcpy(&record, buffer.data() + offset, std::min(sizeof(record), length - offset));
            if (record.Size < sizeof(record.Size) + sizeof(record.Type) || record.Size > length - offset) return {};
            offset += record.Size;
            if (record.Type != CpuSetInformation) continue;
            auto const& cpu = record.CpuSet;
            if (record.Size < sizeof(record) || cpu.Group >= count || cpu.LogicalProcessorIndex >= sizeof(KAFFINITY) * CHAR_BIT) return {};
            auto const bit = KAFFINITY(1) << cpu.LogicalProcessorIndex;
            active[cpu.Group] |= bit;
            if (!cpu.Parked && (!cpu.Allocated || cpu.AllocatedToTargetProcess))
            {
                available[cpu.Group] |= bit;
                ids.push_back({cpu.Id, cpu.Group, bit});
            }
        }
    }
    else
    {
        if (defaults || selected || cpu_sets) return {};
        // Before Windows CPU sets, the group record supplies the actual
        // active masks, including groups outside the calling thread's mask.
        DWORD length = 0;
        if (::GetLogicalProcessorInformationEx(RelationGroup, nullptr, &length) ||
            ::GetLastError() != ERROR_INSUFFICIENT_BUFFER || !length) return {};
        std::vector<BYTE> buffer(length);
        auto const record = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data());
        if (!::GetLogicalProcessorInformationEx(RelationGroup, record, &length) || length > buffer.size() ||
            length < offsetof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Group.GroupInfo) + count * sizeof(PROCESSOR_GROUP_INFO) ||
            record->Size != length || record->Relationship != RelationGroup || record->Group.ActiveGroupCount != count) return {};
        for (WORD group = 0; group < count; ++group) available[group] = active[group] = record->Group.GroupInfo[group].ActiveProcessorMask;
    }
    for (WORD group : groups)
        if (group >= count || DWORD(std::popcount(active[group])) != ::GetActiveProcessorCount(group)) return {};
    std::vector<WindowsThreadCpus> threads;
    if (n > 1 && !windows_thread_cpus(process, selected, threads)) return {};
    return windows_process_cpus(groups, affinity, system, active, available, ids, process_sets, threads);
}
#endif
inline unsigned affinity_cpus()
{
#ifdef _WIN32
    auto scope = windows_cpu_scope();
    return scope ? scope->processors() : 0;
#elif defined(__linux__)
    pos2gpu::LinuxCpuMask cpus;
    if (cpus.read()) return cpus.count();
    // procfs also lists the per-thread mask in comma-separated hexadecimal words.
    std::ifstream status("/proc/thread-self/status");
    std::string line;
    while (std::getline(status, line)) {
        constexpr std::string_view field = "Cpus_allowed:";
        if (!line.starts_with(field)) continue;
        std::istringstream mask(line.substr(field.size()));
        unsigned count = 0;
        uint32_t word;
        while (mask >> std::hex >> word) {
            count += std::popcount(word);
            if (mask.get() != ',') break;
        }
        if (count) return count;
    }
#endif
    return std::thread::hardware_concurrency();
}
inline unsigned logical_cpus() { return cgroup_cpu_limit(affinity_cpus()); }
inline std::string host_name()
{
#ifdef _WIN32
    wchar_t name[MAX_COMPUTERNAME_LENGTH + 1]{}; DWORD size = MAX_COMPUTERNAME_LENGTH + 1;
    if (!::GetComputerNameW(name, &size)) return {};
    int const bytes = ::WideCharToMultiByte(CP_UTF8, 0, name, int(size), nullptr, 0, nullptr, nullptr);
    if (!bytes) return {};
    std::string result(size_t(bytes), '\0');
    if (!::WideCharToMultiByte(CP_UTF8, 0, name, int(size), result.data(), bytes, nullptr, nullptr)) return {};
    return result;
#else
    char name[256]{};
    if (::gethostname(name, sizeof(name) - 1)) return {};
    return name;
#endif
}
inline std::filesystem::path chia_root(std::filesystem::path supplied)
{
#ifdef _WIN32
    auto const* configured = ::_wgetenv(L"CHIA_ROOT");
    auto const* home = ::_wgetenv(L"USERPROFILE");
#else
    auto const* configured = std::getenv("CHIA_ROOT");
    auto const* home = std::getenv("HOME");
#endif
    if (supplied.empty() && configured && *configured) supplied = configured;
    if (supplied.empty() && home && *home) supplied = std::filesystem::path(home) / ".chia/mainnet";
    auto part = supplied.begin();
    if (home && *home && part != supplied.end() && *part == "~")
    {
        std::filesystem::path expanded(home);
        while (++part != supplied.end()) expanded /= *part;
        supplied = std::move(expanded);
    }
    return supplied.empty() ? supplied : file_io::normalized_absolute(supplied);
}
inline constexpr char chia_executable_not_found[] = "Could not find the Chia CLI. Set --chia-executable FILE to its installed path";
inline std::filesystem::path find_chia_executable()
{
    namespace fs = std::filesystem;
    auto executable = [](fs::path const& candidate) -> fs::path
    {
        std::error_code error;
        auto path = fs::canonical(candidate, error);
        if (error || !fs::is_regular_file(path, error)) return {};
#ifndef _WIN32
        if (::access(path.c_str(), X_OK)) return {};
#endif
        return path;
    };
#ifdef _WIN32
    auto const* search = ::_wgetenv(L"PATH");
    constexpr wchar_t separator = L';';
    fs::path const cli = L"resources/app.asar.unpacked/daemon/chia.exe";
    std::vector<fs::path> installations;
    if (auto const* local = ::_wgetenv(L"LOCALAPPDATA"); local && *local)
        installations.push_back(fs::path(local) / L"Programs/Chia");
    if (auto const* shared = ::_wgetenv(L"ProgramFiles"); shared && *shared)
        installations.push_back(fs::path(shared) / L"Chia");
#else
    auto const* search = std::getenv("PATH");
    constexpr char separator = ':';
#endif
    if (search)
    {
        std::basic_istringstream<fs::path::value_type> entries(search);
        fs::path::string_type entry;
        while (std::getline(entries, entry, separator))
        {
#ifdef _WIN32
            if (entry.size() >= 2 && entry.front() == L'"' && entry.back() == L'"')
                entry = entry.substr(1, entry.size() - 2);
#endif
            fs::path const directory(entry);
            if (!file_io::is_absolute_path(directory)) continue;
#ifdef _WIN32
            // The install root's Chia.exe launches Electron. Its CLI lives
            // under resources, including when the root itself is on PATH.
            std::error_code error;
            auto const installer = fs::is_directory(directory / L"resources/app.asar.unpacked", error) ||
                fs::is_regular_file(directory / L"resources/app.asar", error) ||
                std::any_of(installations.begin(), installations.end(), [&](auto const& root) {
                    return fs::equivalent(directory, root, error);
                });
            auto path = executable(directory / (installer ? cli : fs::path(L"chia.exe")));
#else
            auto path = executable(directory / "chia");
#endif
            if (!path.empty()) return path;
        }
    }
#ifdef _WIN32
    for (auto const& root : installations) if (file_io::is_absolute_path(root))
        if (auto path = executable(root / cli); !path.empty()) return path;
#else
    for (auto const* file : {"/usr/bin/chia", "/usr/local/bin/chia"})
        if (auto path = executable(file); !path.empty()) return path;
    if (auto const* home = std::getenv("HOME"); home && file_io::is_absolute_path(home))
        return executable(fs::path(home) / ".local/bin/chia");
#endif
    return {};
}
inline Json const& required_field(Json const& object, char const* key)
{
    auto const* value = field(object, key);
    if (!value) throw std::runtime_error(std::string("missing inventory field: ") + key);
    return *value;
}
inline std::string hex_string(Json const& value, size_t bytes)
{
    auto id = text(value); if (id.starts_with("0x")) id.erase(0, 2);
    std::transform(id.begin(), id.end(), id.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    profile_require(id.size() == bytes * 2 && id.find_first_not_of("0123456789abcdef") == id.npos,
        "native farm adapter returned an invalid public identifier");
    return id;
}
// Match a farmer's public route, not just the address encoding. The
// references remain valid while the caller retains the RPC response.
struct FarmerContract
{
    Json const& row;
    Json const& config;
    std::optional<uint64_t> version;
};
// The contract address encodes a puzzle hash. Only an observation of the
// matching route can establish the NFT version on the farmer.
struct IncompatiblePlotNft : std::runtime_error
{ using std::runtime_error::runtime_error; };
inline constexpr char og_replot_target[] =
    "An OG pool key (-p) cannot be used for PoS2 replacements. Start a new job with -c POOL_ADDRESS "
    "from a v2 Plot NFT, even for self-pooling.";
inline constexpr char legacy_plot_nft[] =
    "The farmer reports a v1 Plot NFT. PoS2 requires a v2 Plot NFT. Check current.version with "
    "chia plotnft inspect -i ID and select the v2 Pool contract address from chia plotnft show.";
inline constexpr char unknown_plot_nft[] =
    "The farmer did not report the Plot NFT version. Check current.version with chia plotnft inspect -i ID. "
    "For replotting, use a Chia farmer that reports a v2 Plot NFT for this contract.";

template<class Check>
inline std::optional<FarmerContract> farmer_contract(Json const& response, std::string_view hash, Check check)
{
    auto const& pools = required_field(response, "pool_state");
    profile_require(pools.kind == Json::array, "target farmer pool-state view is not an array");
    Json const* selected = nullptr;
    for (auto const& row : pools.items)
    {
        check();
        if (hex_string(required_field(row, "p2_singleton_puzzle_hash"), 32) != hash) continue;
        profile_require(!selected, "target farmer reports duplicate pool-contract routes");
        selected = &row;
    }
    if (!selected) return {};
    auto const& config = required_field(*selected, "pool_config");
    profile_require(hex_string(required_field(config, "p2_singleton_puzzle_hash"), 32) == hash,
        "target farmer pool-contract route is inconsistent");
    FarmerContract result{*selected, config, {}};
    if (auto const* version = field(config, "version"))
    {
        result.version = integer(*version);
        if (*result.version != 1 && *result.version != 2)
            throw IncompatiblePlotNft("target farmer reports an unsupported pooling protocol version. Check the selected v2 Plot NFT with chia plotnft show.");
    }
    return result;
}
// Plot2.size was null for V2 before protocol 0.0.40. Newer harvesters
// supply k. Neither form uses the legacy packed strength in this field.
struct NativeV2Metadata
{
    uint8_t k, strength, collection;
    uint16_t members;
};
inline NativeV2Metadata native_v2_metadata(Json const& row)
{
    auto const& size = required_field(row, "size");
    auto const k = size.kind == Json::null ? 0 : integer(size);
    auto const level = integer(required_field(row, "strength"));
    auto const collection = integer(required_field(row, "meta_group"));
    auto const count = integer(required_field(row, "group_size"));
    profile_require(required_field(row, "plot_id").kind == Json::null && required_field(row, "compression_level").kind == Json::null &&
        (size.kind == Json::null ? level < 0x80 : pos2gpu::supported_plot_parameters(k, level)) &&
        count && count <= UINT16_MAX && collection <= UINT8_MAX, "native V2 registry fields disagree");
    return {uint8_t(k), uint8_t(level), uint8_t(collection), uint16_t(count)};
}
// Normalize both the harvester and the farmer's completed view to the
// packed size/ID pair. Keep any explicit k for independent header checks.
inline void normalize_native_plots(Json& plots, size_t limit = SIZE_MAX)
{
    profile_require(plots.kind == Json::array && plots.items.size() <= limit, "native plot registry exceeds its bound");
    for (auto& row : plots.items)
    {
        auto const* group_id = field(row, "group_plot_id");
        auto const* strength = field(row, "strength");
        if (!group_id && !strength) continue;
        profile_require(group_id && strength, "native plot registry lacks explicit V1/V2 identity fields");
        if (strength->kind == Json::null)
        {
            profile_require(group_id->kind == Json::null && required_field(row, "meta_group").kind == Json::null &&
                required_field(row, "group_size").kind == Json::null && integer(required_field(row, "size")) < 0x80 &&
                integer(required_field(row, "compression_level")) <= 255,
                "native V1 registry fields disagree");
            (void)hex_string(required_field(row, "plot_id"), 32);
            continue;
        }
        auto const metadata = native_v2_metadata(row);
        (void)hex_string(*group_id, 32);
        row.fields.at("plot_id") = std::move(row.fields.at("group_plot_id"));
        auto& packed = row.fields.at("size");
        if (metadata.k) profile_require(row.fields.emplace("group_k", std::move(packed)).second, "duplicate V2 plot size");
        packed.kind = Json::number; packed.scalar = std::to_string(0x80 | metadata.strength);
        row.fields.erase("compression_level");
    }
}
inline void inventory(Json object, FarmingProfile& profile, std::vector<LoadedPlot>* loaded = nullptr)
{
    auto const* success = field(object, "success"); profile_require(success && boolean(*success), "Chia inventory RPC was unsuccessful");
    auto plots = object.fields.find("plots"); profile_require(plots != object.fields.end(), "missing Chia plot inventory");
    normalize_native_plots(plots->second);
    uint64_t v1 = 0, v2 = 0, members = 0;
    for (auto const& plot : plots->second.items)
    {
        auto const* size = field(plot, "size"); profile_require(size, "missing Chia inventory plot size"); auto const encoded = integer(*size);
        profile_require(encoded <= 255, "invalid Chia inventory plot size");
        if (encoded & 0x80)
        {
            profile_require((encoded & 0x7f) >= 2 && (encoded & 0x7f) <= 17, "unsupported Chia inventory plot strength");
            auto const* group_size = field(plot, "group_size");
            profile_require(group_size, "Chia inventory predates plot-group membership support"); auto const count = integer(*group_size);
            profile_require(count && count <= 65535 && count <= UINT64_MAX - members, "invalid Chia inventory group_size");
            ++v2; members += count;
        }
        else { profile_require(encoded >= 18 && encoded <= 50, "unsupported Chia inventory plot size"); ++v1; }
    }
    auto count = [&](char const* name)
    {
        auto const* list = field(object, name); profile_require(list && list->kind == Json::array, "missing Chia inventory failure list");
        for (auto const& path : list->items) profile_require(path.kind == Json::string, "invalid Chia inventory failure list");
        return uint64_t(list->items.size());
    };
    profile.inventory_failed_files = count("failed_to_open_filenames"); profile.inventory_no_key_files = count("not_found_filenames");
    profile.inventory_v1_files = v1; profile.inventory_v2_files = v2; profile.inventory_v2_members = members;
    if (loaded)
        for (auto& plot : plots->second.items)
        {
            auto it = plot.fields.find("filename");
            if (it == plot.fields.end() || it->second.kind != Json::string) continue;
            LoadedPlot row;
            row.path = std::move(it->second.scalar);
            row.size = integer(required_field(plot, "size"));
            if (auto id = field(plot, "plot_id")) row.id = hex_string(*id, 32);
            if (auto bytes = field(plot, "file_size")) row.bytes = integer(*bytes);
            if (row.size & 0x80)
            {
                if (auto k = field(plot, "group_k")) row.group_k = integer(*k);
                row.members = integer(required_field(plot, "group_size"));
                for (auto name : {"meta_group", "collection"})
                    if (auto value = field(plot, name))
                    {
                        auto const index = integer(*value);
                        profile_require(index <= 255 && (!row.collection || *row.collection == index),
                            "invalid or inconsistent collection in Chia inventory");
                        row.collection = index;
                    }
            }
            loaded->push_back(std::move(row));
        }
    profile.inventory_available = true;
    profile.inventory_status = "loaded-plot snapshot only; refresh completion and outside workload costs are unknown";
}
} // namespace profile_detail

inline FarmingProfile detect_farming_profile(ChiaDetectionOptions const& options = {},
    std::vector<LoadedPlot>* loaded = nullptr, profile_detail::ChiaConfig* observed_config = nullptr)
{
    using namespace profile_detail;
    if (loaded) loaded->clear();
    if (observed_config) *observed_config = {};
    profile_require(options.timeout.count() > 0 && options.max_output_bytes && options.max_output_bytes <= 64 * 1024 * 1024 && options.max_memory_bytes,
        "invalid Chia detection timeout, output limit or parsing memory budget");
    FarmingProfile result; result.source = "local-detection"; result.observation_only = true;
    result.assumptions.push_back("Local observations describe the plotting process's usable CPUs and available RAM, including Linux cgroup limits. The running harvester's resource grant must be established separately.");
    auto now = std::time(nullptr); std::tm utc{};
#ifdef _WIN32
    ::gmtime_s(&utc, &now);
#else
    ::gmtime_r(&now, &utc);
#endif
    char timestamp[32]{}; std::strftime(timestamp, sizeof(timestamp), "%Y-%m-%dT%H:%M:%SZ", &utc); result.captured_at = timestamp;
    result.host_name = host_name();
    result.detected_logical_cpus = logical_cpus(); result.detected_available_memory_bytes = available_memory();
    if (result.detected_logical_cpus) result.config.harvester_cores = std::min(result.config.harvester_cores, result.detected_logical_cpus);
    if (options.lookup_workers)
    {
        profile_require(*options.lookup_workers && *options.lookup_workers <= 1024, "invalid explicit harvester lookup worker budget");
        result.config.lookup_workers = *options.lookup_workers;
    }
    auto const root = chia_root(options.root);
    if (root.empty()) { result.config_status = "unavailable: Chia root could not be located"; return result; }
    std::ifstream config_file(root / "config/config.yaml");
    if (!config_file) { result.config_status = "unavailable: Chia config was not found or could not be read"; return result; }
    ChiaConfig config;
    try { config = read_chia_config(config_file, options.max_memory_bytes); }
    catch (std::exception const&) { result.config_status = "unsupported: Chia config exceeds supported detection input"; return result; }
    if (observed_config) *observed_config = config;
    result.config_status = config.status;
    if (config.workers && !options.lookup_workers) result.config.lookup_workers = *config.workers;
    if (options.lookup_workers) result.config_status += "; using explicit lookup worker budget";
    if (!config.local_rpc) { result.inventory_status = "unavailable: Chia self_hostname is not a supported loopback address"; return result; }
    if (options.executable.empty() && !options.discover_chia)
    { result.inventory_status = "unavailable: select the installed reader with --chia-executable FILE."; return result; }
    auto executable = options.executable.empty() ? find_chia_executable() : options.executable;
    if (executable.empty())
    { result.inventory_status = std::string("unavailable: ") + chia_executable_not_found + "."; return result; }
    uint64_t const capture_limit = std::min(options.max_output_bytes, options.max_memory_bytes / 4);
    if (!capture_limit) { result.inventory_status = "unavailable: detection memory budget is too small"; return result; }
    auto version = run_chia(executable, root, "get_version", options.timeout, capture_limit);
    result.inventory_status = process_status(version); if (!result.inventory_status.empty()) return result;
    try
    {
        auto const document = JsonReader(version.output, options.max_memory_bytes).read(); auto const* success = field(document, "success");
        profile_require(success && boolean(*success), "Chia version RPC was unsuccessful");
        auto const* value = field(document, "version"); profile_require(value, "missing Chia version"); result.chia_version = text(*value);
    }
    catch (std::exception const& error)
    {
        result.inventory_status = std::string_view(error.what()).find("memory budget") != std::string_view::npos ?
            "unavailable: Chia version response exceeds the detection parsing memory budget" : "unavailable: invalid Chia version RPC response";
        return result;
    }
    std::string{}.swap(version.output);
    auto const plots = run_chia(executable, root, "get_plots", options.timeout, capture_limit);
    result.inventory_status = process_status(plots); if (!result.inventory_status.empty()) return result;
    try { inventory(JsonReader(plots.output, options.max_memory_bytes).read(), result, loaded); }
    catch (std::exception const& error)
    {
        if (loaded) loaded->clear();
        result.inventory_status = std::string_view(error.what()).find("memory budget") != std::string_view::npos ?
            "unavailable: Chia inventory exceeds the detection parsing memory budget" : "unavailable: invalid or unsupported Chia plot inventory response";
    }
    return result;
}
} // namespace group_grow
