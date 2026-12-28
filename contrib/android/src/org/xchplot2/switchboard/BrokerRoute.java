package org.xchplot2.switchboard;

// A pairing chooses one route. A scanned address never chooses it for us.
final class BrokerRoute {
    static String address(String value, boolean vpn) {
        if (!value.contains(":")) value += ":18444";
        if (!value.matches("([0-9]{1,3}\\.){3}[0-9]{1,3}:[0-9]{1,5}")) return null;
        String[] parts = value.split("[.:]");
        for (int i = 0; i < 4; i++)
            if (Integer.parseInt(parts[i]) > 255 || (parts[i].length() > 1 && parts[i].startsWith("0"))) return null;
        int port = Integer.parseInt(parts[4]);
        if (port == 0 || port > 65535) return null;
        if (!vpn && value.startsWith("127.0.0.1:")) return value;
        return prefix(value, vpn) > 0 ? value : null;
    }

    // The VPN must advertise a route within this block. A default route
    // through a consumer VPN does not identify a private broker network.
    private static int prefix(String address, boolean vpn) {
        String[] parts = address.split("\\.");
        int a = Integer.parseInt(parts[0]), b = Integer.parseInt(parts[1]);
        if (a == 10) return 8;
        if (a == 172 && b >= 16 && b <= 31) return 12;
        if (a == 192 && b == 168) return 16;
        if (vpn && a == 100 && b >= 64 && b <= 127) return 10;
        return 0;
    }

    static boolean privateRoute(String broker, int prefixLength) {
        int required = prefix(broker, true);
        return required > 0 && prefixLength >= required;
    }

    static boolean vpnSource(String local, String source) {
        return prefix(local, true) != 0 && (source == null || source.equals(local));
    }

    static String networkIssue(boolean useVpn, boolean vpn, boolean wifi, boolean ethernet,
                               boolean cellular, boolean unmetered) {
        if (useVpn) {
            if (!vpn) return "Connect to your private VPN before using this pool.";
            if (!wifi || cellular || !unmetered)
                return "This VPN needs unmetered Wi-Fi. Check the phone’s Wi-Fi and VPN settings.";
        } else {
            if (vpn) return "VPN active. For a trusted VPN broker, select Use private VPN when pairing.";
            if ((!wifi && !ethernet) || cellular) return "Connect to the same Wi-Fi or wired network as the computer.";
        }
        return null;
    }
}
