#!/usr/bin/env python3
"""One-off generator for synthetic IT helpdesk ticket data (realistic routing use case)."""

from __future__ import annotations

import csv
import random
from pathlib import Path

RNG = random.Random(42)

# Enterprise IT routing: unstructured intake text -> queue / category
TEMPLATES: dict[str, list[str]] = {
    "network": [
        "VPN drops every few minutes on the guest SSID in building {b}; need stable tunnel for SAP.",
        "Latency to the file share from {b} is unusable after 3pm; traceroute stops at the core switch.",
        "Wi-Fi keeps asking for credentials on {os}; certificate warning on the corporate portal.",
        "Cannot reach the internal wiki unless I disable IPv6; DNS resolution fails for *.corp.",
        "Split tunnel seems ignored; all traffic goes through VPN and video calls freeze.",
        "Intermittent packet loss on wired dock; only on VLAN 40; others on same floor are fine.",
        "Remote desktop to the jump host times out; firewall team says policy unchanged.",
        "New office subnet cannot resolve internal names; need DHCP option 15 fixed.",
        "Site-to-site tunnel to the warehouse shows as up but no routes advertised.",
        "Guest network captive portal loops; cannot complete MFA on mobile.",
    ],
    "software": [
        "Excel crashes when opening macro-enabled files from SharePoint; event ID 1000 in log.",
        "Outlook search returns nothing after last update; online mode, cache rebuild did not help.",
        "Teams screen share shows black rectangle on {os}; GPU driver is latest from vendor portal.",
        "Internal CRM web app throws 500 after submitting the quote; happens for EU region only.",
        "Installer for the CAD plugin fails with error 2753; need silent deploy for lab machines.",
        "Antivirus quarantined a false positive on the build agent; pipeline blocked.",
        "PDF viewer embedded in the browser freezes on large drawings; Chrome and Edge.",
        "SAP GUI transaction VA01 locks the session when entering certain material numbers.",
        "Slack desktop high CPU when switching workspaces; happens after hibernate.",
        "Power BI refresh fails with credential error for the on-prem gateway.",
    ],
    "hardware": [
        "Laptop battery drains from 100% to 30% in under an hour; serial {sn}.",
        "Docking station USB ports intermittently disconnect monitors; firmware already updated.",
        "Keyboard repeat key on {b} loaner; need replacement before client visit.",
        "Fan noise constant on high load; thermal paste or fan swap request.",
        "Monitor flicker at 144Hz over DisplayPort; works at 60Hz only.",
        "Printer at {b} jams on duplex; roller kit possibly needed.",
        "Barcode scanner not recognized after reboot; USB-C hub suspected.",
        "Laptop lid sensor thinks closed when open; external display goes dark.",
        "Dock Ethernet link flaps; tried different cable and port.",
        "Spilled liquid near trackpad; need assessment and possible top case.",
    ],
    "access": [
        "Password expired; cannot enroll new MFA device because old phone was lost.",
        "Service account for the nightly ETL job denied; Kerberos delegation question.",
        "Need read access to the finance share; manager approved in ticket system.",
        "SSO loop between Okta and the vendor portal; clears in private window only.",
        "Admin rights request for developer machine; project code PROJ-8842.",
        "Account locked after too many RDP attempts from home IP; suspect stale session.",
        "New hire not in correct AD groups; missing license for Visio.",
        "Certificate for internal Git expired; CI jobs failing clone step.",
        "Elevated access to production logs for incident bridge tonight 18:00-22:00 UTC.",
        "MFA push not arriving; switched networks; need backup codes reset.",
    ],
}


def _fill(template: str) -> str:
    b = RNG.choice(["North", "South", "East", "HQ-3", "Lab-2"])
    os_ = RNG.choice(["Windows 11", "macOS 14", "Ubuntu 22.04"])
    sn = f"{RNG.randint(100000, 999999)}"
    return (
        template.format(b=b, os=os_, sn=sn)
        .replace("  ", " ")
        .strip()
    )


def main() -> None:
    out = Path(__file__).resolve().parent.parent / "data" / "it_helpdesk_tickets.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str]] = []
    tid = 10000
    for category, temps in TEMPLATES.items():
        for _ in range(35):
            t = RNG.choice(temps)
            text = _fill(t)
            rows.append({"ticket_id": str(tid), "text": text, "category": category})
            tid += 1
    RNG.shuffle(rows)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["ticket_id", "text", "category"])
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
