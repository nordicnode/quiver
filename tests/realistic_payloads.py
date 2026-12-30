"""Realistic long tool-result payloads used by the proxy trimming tests and savings report.

Everything is generated deterministically in code, so no large data files are committed.
Each payload has a query that points at a specific record/line/section in its middle, plus
plenty of unrelated material before and after it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass


@dataclass(frozen=True)
class Payload:
    name: str
    query: str
    text: str
    needle: str  # what must survive trimming
    answer: str  # the fact a reader of the result needs to answer ``query``


def json_api_payload() -> str:
    orders = []
    for i in range(140):
        order_id = f"ORD-{i:04d}"
        failed = i % 7 == 3
        error = None
        if i == 73:
            error = ("payment gateway timeout after 30s contacting acquirer; "
                     "checkout service trace 7f3a9c")
        elif failed:
            error = "card declined by issuer (insufficient funds)"
        orders.append({
            "id": order_id,
            "customer": {
                "id": f"CUST-{1000 + i}",
                "name": "Acme Corp" if i == 73 else f"Customer {i}",
                "email": f"billing{i}@customer{i}.example",
                "plan": ["starter", "growth", "enterprise"][i % 3],
            },
            "status": "failed" if error else "paid",
            "currency": "USD",
            "amount_cents": 1200 + i * 37,
            "created_at": f"2026-12-{(i % 28) + 1:02d}T{(i % 24):02d}:15:00Z",
            "description": ("Monthly subscription renewal with usage overage for the "
                            f"analytics workspace of customer {i}, billed automatically."),
            "line_items": [
                {"sku": f"PLAN-{i % 5}", "quantity": 1, "unit_amount_cents": 1200 + i * 37},
                {"sku": "OVERAGE-SEATS", "quantity": i % 6, "unit_amount_cents": 900},
            ],
            "tags": ["billing", "subscription", ["us-east", "eu-west", "ap-south"][i % 3]],
            "error": error,
            "metadata": {"request_id": f"req-{i:05d}", "source": "checkout-web"},
        })
    doc = {
        "object": "list",
        "url": "/v1/orders",
        "has_more": True,
        "data": orders,
        "page": {"cursor": "cursor_eyJwYWdlIjoyfQ==", "limit": 140},
        "total_count": 140,
    }
    return json.dumps(doc, indent=2)


def log_dump_payload() -> str:
    lines = []
    services = ["api-gateway", "checkout", "payments", "inventory", "worker-pool"]
    for i in range(1400):
        minute = (i // 60) % 60
        second = i % 60
        service = services[i % len(services)]
        if i == 640:
            lines.append("2026-12-29T10:26:40.112Z ERROR checkout "
                         "database connection refused host=db-checkout-2 port=5432 retry=3 "
                         "trace=9c41d2")
        elif i == 641:
            lines.append("2026-12-29T10:26:40.220Z ERROR checkout "
                         "request failed after database connection refused (checkout timeout 5s)")
        elif i == 1120:
            lines.append("2026-12-29T10:48:40.004Z WARN payments "
                         "payment gateway slow response p99=2410ms region=eu-west-1")
        elif i % 97 == 0:
            lines.append(f"2026-12-29T10:{minute:02d}:{second:02d}.000Z WARN {service} "
                         f"queue depth elevated depth={i % 17}")
        else:
            lines.append(f"2026-12-29T10:{minute:02d}:{second:02d}.{i % 1000:03d}Z INFO {service} "
                         f"handled request path=/v1/orders/{i} status=200 duration_ms={i % 80}")
    lines.append("2026-12-29T11:00:00.000Z INFO api-gateway shutdown complete")
    return "\n".join(lines) + "\n"


def html_payload() -> str:
    parts = [
        "<!doctype html>",
        '<html lang="en">',
        "<head>",
        '  <meta charset="utf-8">',
        "  <title>Northwind Outfitters - Help Center</title>",
        "</head>",
        "<body>",
        '  <header class="site-header">',
        '    <a class="brand" href="/">Northwind Outfitters</a>',
        '    <nav><a href="/shop">Shop</a> <a href="/help">Help</a> <a href="/account">Account</a></nav>',
        "  </header>",
        '  <main class="help-center">',
    ]
    for i in range(160):
        parts += [
            f'    <section class="help-card" id="article-{i}">',
            f"      <h2>Article {i}: caring for your {['jacket', 'boots', 'pack', 'tent'][i % 4]}</h2>",
            (f"      <p>Our {['jacket', 'boots', 'pack', 'tent'][i % 4]} is built for long seasons outdoors. "
            "Wipe it clean after use, store it dry, and reproof waterproof fabric once a year.</p>"),
            ("      <ul><li>Use mild soap</li><li>Air dry away from direct heat</li>"
            "<li>Check seams before each trip</li></ul>"),
            "    </section>",
        ]
    parts += [
        '    <section class="help-card" id="international-shipping">',
        "      <h2>International shipping and returns policy</h2>",
        ("      <p>We ship to 34 countries. International orders take 7-12 business days and may "
        "incur local duties. Returns from outside the country are accepted within 30 days when "
        "the item is unused, and customers pay return shipping unless the order arrived damaged.</p>"),
        "    </section>",
    ]
    for i in range(160, 260):
        parts += [
            f'    <section class="help-card" id="article-{i}">',
            f"      <h2>Article {i}: sizing and fit guide</h2>",
            ("      <p>Measure your chest and waist, then compare with the size chart. Between sizes "
            "we recommend choosing the larger size for layering in winter.</p>"),
            "    </section>",
        ]
    parts += [
        "  </main>",
        '  <footer class="site-footer"><p>&copy; 2026 Northwind Outfitters. All rights reserved.</p></footer>',
        "</body>",
        "</html>",
    ]
    return "\n".join(parts) + "\n"


def table_payload() -> str:
    lines = ["id,timestamp,user,region,endpoint,status,latency_ms,error"]
    regions = ["us-east-1", "us-west-2", "eu-west-1", "ap-south-1"]
    endpoints = ["/v1/orders", "/v1/checkout", "/v1/cart", "/v1/payments", "/v1/search"]
    for i in range(520):
        user = "alice@example.com" if i == 311 else f"user{i}@example.com"
        region = "eu-west-1" if i == 311 else regions[i % len(regions)]
        endpoint = "/v1/checkout" if i == 311 else endpoints[i % len(endpoints)]
        latency = 2841 if i == 311 else 40 + (i * 17) % 350
        error = "upstream_timeout" if i == 311 else ("" if i % 19 else "rate_limited")
        lines.append(
            f"req-{i:05d},2026-12-29T{(i // 60) % 24:02d}:{i % 60:02d}:00Z,{user},{region},"
            f"{endpoint},{'error' if error else 'ok'},{latency},{error}"
        )
    return "\n".join(lines) + "\n"


def all_payloads() -> list[Payload]:
    return [
        Payload("json_api", "why did the payment gateway timeout happen for Acme Corp order ORD-0073",
                json_api_payload(), "ORD-0073", "payment gateway timeout after 30s contacting acquirer"),
        Payload("log_dump", "find errors about database connection refused in checkout",
                log_dump_payload(), "database connection refused", "db-checkout-2 port=5432"),
        Payload("html", "what is the international shipping and returns policy",
                html_payload(), "International shipping and returns policy", "ship to 34 countries"),
        Payload("table", "why was the checkout request slow for alice@example.com in eu-west-1",
                table_payload(), "alice@example.com,eu-west-1,/v1/checkout",
                "alice@example.com,eu-west-1,/v1/checkout,error,2841,upstream_timeout"),
    ]


def estimate_tokens(text: str) -> int:
    """Rough token estimate used in reports: one token per four characters."""
    return (len(text) + 3) // 4
