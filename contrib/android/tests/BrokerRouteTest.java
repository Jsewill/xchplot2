package org.xchplot2.switchboard;

// Run on a host JDK without an Android device or a network.
public final class BrokerRouteTest {
    private static void check(boolean ok, String message) {
        if (!ok) throw new AssertionError(message);
    }

    public static void main(String[] args) {
        for (String host : new String[]{"10.2.3.4", "172.16.2.8", "172.31.2.8", "192.168.1.2"}) {
            check((host + ":18444").equals(BrokerRoute.address(host, false)), "LAN " + host);
            check((host + ":18449").equals(BrokerRoute.address(host + ":18449", true)), "VPN " + host);
        }
        check("127.0.0.1:18449".equals(BrokerRoute.address("127.0.0.1:18449", false)), "USB");
        check(BrokerRoute.address("127.0.0.1", true) == null, "VPN loopback");
        for (String host : new String[]{"100.64.0.1", "100.127.255.254"}) {
            check(BrokerRoute.address(host, false) == null, "No implicit VPN " + host);
            check((host + ":18444").equals(BrokerRoute.address(host, true)), "Shared address " + host);
            check(!BrokerRoute.privateRoute(host, 0) && !BrokerRoute.privateRoute(host, 9), "Broad VPN route");
            check(BrokerRoute.privateRoute(host, 10) && BrokerRoute.privateRoute(host, 32), "VPN route");
        }
        for (String host : new String[]{"100.63.255.255", "100.128.0.0", "192.0.2.5", "172.32.0.1",
                "0.0.0.0", "127.0.0.2", "host", "10.0.0.02", "10.0.0.300", "10.0.0.1:0",
                "10.0.0.1:65536", "10.0.0.1:123/other", "100.64.0.1:443?foo"}) {
            check(BrokerRoute.address(host, true) == null && BrokerRoute.address(host, false) == null, host);
        }
        check(!BrokerRoute.privateRoute("192.168.1.1", 15), "Route outside private range");
        check(BrokerRoute.vpnSource("100.64.0.2", "100.64.0.2"), "VPN source");
        check(!BrokerRoute.vpnSource("100.64.0.2", "192.168.1.3"), "LAN fallback");
        check(!BrokerRoute.vpnSource("198.51.100.8", null), "Public interface");

        check(BrokerRoute.networkIssue(false, false, true, false, false, true) == null, "LAN");
        check(BrokerRoute.networkIssue(false, false, false, true, false, true) == null, "Ethernet");
        check(BrokerRoute.networkIssue(false, true, true, false, false, true) != null, "VPN not chosen");
        check(BrokerRoute.networkIssue(true, true, true, false, false, true) == null, "Wi-Fi VPN");
        check(BrokerRoute.networkIssue(true, false, true, false, false, true) != null, "VPN lost");
        check(BrokerRoute.networkIssue(true, true, false, false, false, true) != null, "Unknown transport");
        check(BrokerRoute.networkIssue(true, true, true, false, true, true) != null, "Mobile handover");
        check(BrokerRoute.networkIssue(true, true, false, false, true, true) != null, "Cellular VPN");
        check(BrokerRoute.networkIssue(true, true, true, false, false, false) != null, "Metered VPN");
    }
}
