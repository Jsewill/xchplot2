package org.xchplot2.switchboard;

import android.net.ConnectivityManager;
import android.net.InetAddresses;
import android.net.LinkProperties;
import android.net.Network;
import android.net.NetworkCapabilities;
import android.net.RouteInfo;
import android.os.Build;

import java.io.IOException;
import java.net.Inet4Address;

// Pair, watch and lend all use the same route checks. Pin native sockets
// until the worker and its control threads have finished shutting down.
final class PoolNetwork extends ConnectivityManager.NetworkCallback implements AutoCloseable {
    private final ConnectivityManager manager;
    private final Network selected;
    private final String broker;
    private final boolean vpn;
    private boolean registered, bound;
    private volatile String source;
    volatile String failure;
    private static final String CHANGED = "The network changed. Check the broker address and try again.";

    PoolNetwork(ConnectivityManager manager, Network selected, String broker, boolean vpn) {
        this.manager = manager;
        this.selected = selected;
        this.broker = broker;
        this.vpn = vpn;
    }

    static String issue(boolean vpn, NetworkCapabilities caps) {
        if (caps == null) return vpn ? "Connect to your private VPN over Wi-Fi." : "Connect to the computer’s local network.";
        return BrokerRoute.networkIssue(vpn, caps.hasTransport(NetworkCapabilities.TRANSPORT_VPN),
            caps.hasTransport(NetworkCapabilities.TRANSPORT_WIFI), caps.hasTransport(NetworkCapabilities.TRANSPORT_ETHERNET),
            caps.hasTransport(NetworkCapabilities.TRANSPORT_CELLULAR), caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_NOT_METERED));
    }

    static String routeIssue(String broker, boolean vpn, LinkProperties properties, String source) {
        if (BrokerRoute.address(broker, vpn) == null) return "Check the private broker address and connection type.";
        if (!vpn && broker.startsWith("127.0.0.1:")) return null;
        if (properties == null) return CHANGED;
        var host = InetAddresses.parseNumericAddress(broker.substring(0, broker.indexOf(':')));
        RouteInfo best = null;
        for (var route : properties.getRoutes()) {
            if (!route.matches(host)) continue;
            if (best == null || route.getDestination().getPrefixLength() > best.getDestination().getPrefixLength())
                best = route;
        }
        boolean reachable = best != null && (Build.VERSION.SDK_INT < 33 || best.getType() == RouteInfo.RTN_UNICAST);
        if (!vpn) return reachable && !best.hasGateway() ? null :
            "The computer’s address is outside this network. Check the broker address and Wi-Fi.";
        if (!reachable || !BrokerRoute.privateRoute(broker, best.getDestination().getPrefixLength()))
            return "Your VPN needs a private route to this broker. Check the address and VPN settings.";
        for (var link : properties.getLinkAddresses()) {
            if (!(link.getAddress() instanceof Inet4Address)) continue;
            var local = link.getAddress().getHostAddress();
            if (BrokerRoute.vpnSource(local, source)) return null;
        }
        return "This phone needs a private IPv4 address on the selected VPN.";
    }

    void open() throws IOException {
        manager.registerDefaultNetworkCallback(this);
        registered = true;
        if (!selected.equals(manager.getActiveNetwork())) throw new IOException(CHANGED);
        if (!broker.startsWith("127.0.0.1:")) {
            bound = manager.bindProcessToNetwork(selected);
            if (!bound) throw new IOException(CHANGED);
        }
        check(manager.getNetworkCapabilities(selected), manager.getLinkProperties(selected));
        if (failure != null) throw new IOException(failure);
    }

    // Compare the actual native socket source against this network's own
    // addresses before TLS negotiation or advertising the worker listener.
    boolean accepts(String address) {
        source = address;
        check(manager.getNetworkCapabilities(selected), manager.getLinkProperties(selected));
        return failure == null && selected.equals(manager.getActiveNetwork());
    }

    private void check(NetworkCapabilities caps, LinkProperties properties) {
        String problem = issue(vpn, caps);
        if (problem == null) problem = routeIssue(broker, vpn, properties, source);
        if (problem != null) failure = problem;
    }

    @Override public void onAvailable(Network network) {
        if (!selected.equals(network)) failure = CHANGED;
    }

    @Override public void onLost(Network network) {
        if (selected.equals(network)) failure = CHANGED;
    }

    @Override public void onCapabilitiesChanged(Network network, NetworkCapabilities caps) {
        String problem = issue(vpn, caps);
        if (problem != null) failure = problem;
    }

    @Override public void onLinkPropertiesChanged(Network network, LinkProperties properties) {
        String problem = routeIssue(broker, vpn, properties, source);
        if (problem != null) failure = problem;
    }

    @Override public void onBlockedStatusChanged(Network network, boolean blocked) {
        if (blocked) failure = CHANGED;
    }

    @Override public void close() {
        if (registered) manager.unregisterNetworkCallback(this);
        if (bound) manager.bindProcessToNetwork(null);
    }
}
