#pragma once
#include "host/ComputeIdentity.hpp"
#include "host/ComputePoolChoice.hpp"
#include <map>
#include <memory>

namespace group_grow::pool
{
struct DiscoveredCompute
{
    std::string name, instance, role;
    Endpoint endpoint;
    std::string pool_id;
    bool pairing = false;
    std::optional<PairingPolicy> policy;
};
struct DiscoveryOptions
{
    std::string pool_id, node_id, name, server_name;
    std::vector<std::string> interfaces;
    // Empty role only browses. With no identity it lists public broker
    // announcements. Other roles advertise an enrolled broker or worker.
    std::string role;
    bool browse_workers = false; // Only status and job inspection need direct worker routes.
    std::vector<Endpoint> listeners;
    bool pairing = false;
    std::function<PairingPolicy()> broker_policy;
    // Nonempty only for the paid-pool service. Keep its announcements,
    // network and queries separate from volunteer brokers and workers.
    std::string market_network;
};
struct AdvertisedBroker
{
    std::vector<Endpoint> endpoints;
    bool pairing = false;
    std::optional<PairingPolicy> policy;
};
struct AdvertisedPool
{
    std::map<std::pair<std::string, std::string>, AdvertisedBroker> brokers;
    std::vector<Endpoint> pairing_routes() const;
    bool describe(PoolChoice&, PairingPolicy minimum, Endpoint const* pinned = nullptr) const;
};
using AdvertisedPools = std::map<std::string, AdvertisedPool>;
std::vector<PoolChoice> pool_choices(AdvertisedPools const&, std::span<PoolIdentity const> saved = {},
    PairingPolicy minimum = PairingPolicy::Open, bool include_fill_source = true);
// Default discovery is confined to active multicast LAN interfaces. Explicit
// names also permit a VPN or loopback interface. Advertisements are untrusted;
// every selected peer must authenticate to the enrolled pool over TLS.
class ComputeDiscovery
{
public:
    explicit ComputeDiscovery(DiscoveryOptions);
    ~ComputeDiscovery();
    ComputeDiscovery(ComputeDiscovery const&) = delete;
    ComputeDiscovery& operator=(ComputeDiscovery const&) = delete;
    std::vector<DiscoveredCompute> services() const;
    // Matching announcements that could not fit the shared candidate table.
    struct OmittedRoutes { bool brokers, workers; };
    OmittedRoutes omitted_routes() const;
    AdvertisedPools pools() const;
    // The local broker's latest announcement on one of its actual interfaces.
    std::optional<DiscoveredCompute> announcement() const;
    // Preserve alternate address families and interfaces for route failover.
    std::vector<Endpoint> brokers() const;
    std::string status() const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace group_grow::pool
