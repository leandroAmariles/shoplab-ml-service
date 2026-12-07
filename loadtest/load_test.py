"""Latency of POST /v1/intent with one message per request (specs/LAB-120, research R10).

    uv run python loadtest/load_test.py --url http://localhost:8086

Exits with 1 when the p95 reaches the objective or any request fails.
"""

import argparse
import asyncio
import os
import platform
import sys
import time

import httpx

OBJECTIVE_P95_MS = 50.0

# Fictitious messages in Spanish and Portuguese, one or two per intent.
MESSAGES = [
    "¿cuál es el plazo para devolver un producto?",
    "qual é a política de reembolso?",
    "¿este artículo tiene garantía?",
    "o produto está disponível em estoque?",
    "¿dónde está mi pedido?",
    "meu pedido ainda não chegou",
    "quiero hablar con una persona",
    "quero falar com um atendente",
    "hola, buenos días",
    "obrigado pela ajuda",
]


def percentile(ordered: list[float], quantile: float) -> float:
    return ordered[min(len(ordered) - 1, round(quantile * (len(ordered) - 1)))]


async def run(url: str, requests: int, concurrency: int, warmup: int) -> int:
    latencies: list[float] = []
    failures: list[str] = []

    async with httpx.AsyncClient(base_url=url, timeout=10) as client:

        async def classify(index: int, record: bool) -> None:
            body = {"messages": [{"text": MESSAGES[index % len(MESSAGES)]}]}
            began = time.perf_counter()
            try:
                status = str((await client.post("/v1/intent", json=body)).status_code)
            except httpx.HTTPError as error:
                status = type(error).__name__
            if record:
                latencies.append((time.perf_counter() - began) * 1000)
                if status != "200":
                    failures.append(status)

        async def worker(indexes, record: bool) -> None:
            for index in indexes:
                await classify(index, record)

        async def drive(total: int, record: bool) -> float:
            indexes = iter(range(total))
            began = time.perf_counter()
            await asyncio.gather(*(worker(indexes, record) for _ in range(concurrency)))
            return time.perf_counter() - began

        await drive(warmup, record=False)
        elapsed = await drive(requests, record=True)

    latencies.sort()
    p50, p95, p99 = (percentile(latencies, q) for q in (0.50, 0.95, 0.99))
    passed = p95 < OBJECTIVE_P95_MS and not failures
    print(f"machine: {platform.system()} {platform.release()}, {platform.machine()}, {os.cpu_count()} logical CPUs")
    print(f"requests: {requests}, concurrency: {concurrency}, warm-up: {warmup}, {requests / elapsed:.0f} req/s")
    print(f"latency ms: p50={p50:.1f} p95={p95:.1f} p99={p99:.1f} max={latencies[-1]:.1f}")
    print(f"errors: {len(failures)}" + (f" ({', '.join(sorted(set(failures)))})" if failures else ""))
    print(f"{'PASS' if passed else 'FAIL'}: objective p95 < {OBJECTIVE_P95_MS:.0f} ms without errors")
    return 0 if passed else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://localhost:8086")
    parser.add_argument("--requests", type=int, default=1000)
    parser.add_argument("--concurrency", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=50)
    arguments = parser.parse_args()
    return asyncio.run(run(arguments.url, arguments.requests, arguments.concurrency, arguments.warmup))


if __name__ == "__main__":
    sys.exit(main())
