"""Calculate exact costs for Gemini Flash models and Claude 3.7."""

def calc(name, in_rate, out_rate, cached_in_rate=None):
    # in_rate, out_rate per million
    cached_rate = cached_in_rate if cached_in_rate is not None else in_rate
    sys_tokens = 13877
    user_tokens = 350
    in_tokens = sys_tokens + user_tokens # 14227
    out_tokens = 70
    embed_tokens = 15
    embed_cost = embed_tokens * (0.02 / 1_000_000)

    # Cached query
    cached_input_cost = (sys_tokens * (cached_rate / 1_000_000)) + (user_tokens * (in_rate / 1_000_000))
    output_cost = out_tokens * (out_rate / 1_000_000)
    cached_total = cached_input_cost + output_cost + embed_cost

    # Uncached query
    uncached_input_cost = in_tokens * (in_rate / 1_000_000)
    uncached_total = uncached_input_cost + output_cost + embed_cost

    # Intent LLM call (if needed ~350 in, ~50 out)
    intent_cost = (350 * (in_rate / 1_000_000)) + (50 * (out_rate / 1_000_000))

    # 65% deterministic intent, 35% LLM intent
    weighted_cached = cached_total + (0.35 * intent_cost)
    weighted_uncached = uncached_total + (0.35 * intent_cost)

    return {
        "name": name,
        "in_rate": in_rate,
        "out_rate": out_rate,
        "cached_rate": cached_rate,
        "cached_query": cached_total,
        "uncached_query": uncached_total,
        "weighted_cached": weighted_cached,
        "weighted_uncached": weighted_uncached,
        "cost_1k": weighted_cached * 1000,
        "cost_10k": weighted_cached * 10000,
    }

models = [
    calc("Gemini 2.0 Flash (OpenRouter standard)", 0.10, 0.40, 0.025),
    calc("Gemini 1.5 Flash (OpenRouter / Google)", 0.075, 0.30, 0.01875),
    calc("Gemini 2.5 Flash (Latest High-Perf Flash)", 0.30, 2.50, 0.075),
    calc("Claude 3.7 Sonnet (In case 3.7 was meant)", 3.00, 15.00, 0.30),
]

usd_to_inr = 87.0

print(f"{'Model':<40} | {'Input/Output /1M':<18} | {'Per Query (Cached)':<20} | {'1,000 Queries (USD)':<20} | {'1,000 Queries (INR)'}")
print("-" * 115)
for m in models:
    cached_q = m['weighted_cached']
    cost_1k = m['cost_1k']
    cost_inr = cost_1k * usd_to_inr
    rates = f"${m['in_rate']:.3f} / ${m['out_rate']:.3f}"
    print(f"{m['name']:<40} | {rates:<18} | ${cached_q:<19.5f} | ${cost_1k:<19.2f} | INR {cost_inr:<15.2f}")
