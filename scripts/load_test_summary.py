import pandas as pd
import matplotlib.pyplot as plt


results = []

for users in [1, 10, 50, 100]:

    df = pd.read_csv(
        f"results/load_{users}_stats.csv"
    )

    row = df[df["Name"] == "Aggregated"].iloc[0]

    results.append({
        "users": users,
        "requests": row["Request Count"],
        "failures": row["Failure Count"],
        "p50_ms": row["50%"],
        "p95_ms": row["95%"],
        "p99_ms": row["99%"],
        "requests_per_second": row["Requests/s"]
    })


summary = pd.DataFrame(results)

summary.to_csv(
    "results/load_test_summary.csv",
    index=False
)

print(summary.to_string(index=False))

offline = pd.read_csv("results/offline_latency.csv")

print("\nOffline latency:")
print(offline.to_string(index=False))

plt.figure(figsize=(9, 5))

for percentile in ["p50", "p95", "p99"]:
    plt.plot(
        summary["users"],
        summary[f"{percentile}_ms"],
        marker="o",
        label=percentile
    )

plt.axhline(
    y=offline.iloc[0]["p95_ms"],
    linestyle="--",
    color="gray",
    label="Offline p95"
)

plt.xlabel("Concurrent users")
plt.ylabel("Latency (ms)")
plt.title("Online vs Offline Inference Latency")
plt.xticks([1, 10, 50, 100])
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "results/load_test_latency.png",
    dpi=200
)

plt.close()

print("\nLoad testing completed successfully!")