import csv
from dataclasses import asdict, dataclass
from datetime import datetime
import hashlib
import json
import os
from typing import Dict, List, Tuple

from google import genai
import numpy as np

# --- CONFIGURATION ---
SEED_STRING = "E41.337&Dd2EeMc2-->"
MODEL_NAME = "gemini-3.5-flash-lite"
MAX_NUMBER = 52  # Post-April 2026 Lotto Max format (7 from 52)
DRAW_SIZE = 7
NUM_SETS = 3
MONTE_CARLO_CANDIDATES = 2500

RUN_STAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
LOG_FILE = f"lottomax_log_{RUN_STAMP}.log"
JSON_FILE = f"lottomax_telemetry_{RUN_STAMP}.json"
CSV_FILE = f"lottomax_sets_{RUN_STAMP}.csv"
MCCOS_FILE = f"lottomax_vector_{RUN_STAMP}.mccos"

# Recent Canada Lotto Max draws (newest first, up to Dec 18, 2026)
RECENT_DRAWS: List[List[int]] = [
    [3, 5, 8, 15, 31, 33, 35],  # Dec 18, 2026
    [14, 33, 34, 35, 38, 47, 50],  # Dec 15, 2026
    [11, 14, 20, 23, 34, 40, 46],  # Dec 11, 2026
    [2, 4, 13, 24, 25, 41, 42],  # Dec 08, 2026
    [20, 22, 24, 36, 38, 44, 45],  # Dec 04, 2026
    [11, 19, 21, 25, 28, 32, 49],  # Dec 01, 2026
    [5, 9, 10, 20, 25, 34, 45],  # Nov 27, 2026
    [10, 11, 13, 17, 20, 29, 39],  # Nov 24, 2026
    [6, 8, 20, 33, 40, 44, 47],  # Nov 20, 2026
    [3, 4, 10, 24, 32, 46, 52],  # Nov 17, 2026
]


@dataclass
class TokenizedSet:
  set_id: str
  numbers: List[int]
  vector_score: float
  sum_total: int
  odd_even: str
  low_high: str
  recent_overlap: int
  shannon_entropy: float


def tokenize_seed(seed_str: str) -> Dict[str, int]:
  """Splits SHA-512 hash of the seed into deterministic algorithmic tokens."""
  digest = hashlib.sha512(seed_str.encode("utf-8")).hexdigest()
  return {
      "master_seed": int(digest[0:8], 16),
      "markov_seed": int(digest[8:16], 16),
      "drift_seed": int(digest[16:24], 16),
      "token_checksum": int(digest[24:32], 16),
  }


def build_markov_vector(
    draws: List[List[int]], max_num: int = 52
) -> np.ndarray:
  """Builds a 1-step transition matrix from chronological draws (oldest -> newest)."""
  matrix = np.ones((max_num, max_num), dtype=float) * 0.05  # Laplace smoothing
  chrono = list(reversed(draws))
  for t in range(len(chrono) - 1):
    for a in chrono[t]:
      for b in chrono[t + 1]:
        if 1 <= a <= max_num and 1 <= b <= max_num:
          matrix[a - 1, b - 1] += 1.0

  # Normalize rows
  row_sums = matrix.sum(axis=1, keepdims=True)
  matrix = matrix / row_sums

  # Project probability vector from the most recent draw
  latest_draw = draws[0]
  projected = np.zeros(max_num, dtype=float)
  for n in latest_draw:
    if 1 <= n <= max_num:
      projected += matrix[n - 1]
  return projected / projected.sum()


def build_pressure_vector(
    draws: List[List[int]],
    tokens: Dict[str, int],
    max_num: int = 52,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
  """Combines recency decay, drought rebound, Markov projection, and seed drift."""
  rng = np.random.default_rng(tokens["drift_seed"])

  # 1. Exponential recency frequency vector
  recency = np.ones(max_num, dtype=float) * 0.5
  for idx, draw in enumerate(draws):
    w = np.exp(-0.14 * idx)
    for num in draw:
      if 1 <= num <= max_num:
        recency[num - 1] += w
  recency_norm = recency / recency.sum()

  # 2. Gap / drought rebound vector (draws since last seen)
  last_seen = np.full(max_num, len(draws), dtype=float)
  for idx, draw in enumerate(draws):
    for num in draw:
      if 1 <= num <= max_num and last_seen[num - 1] == len(draws):
        last_seen[num - 1] = idx
  drought = np.log1p(last_seen) + 0.5
  drought_norm = drought / drought.sum()

  # 3. Markov transition projection
  markov_norm = build_markov_vector(draws, max_num)

  # 4. Seed-driven harmonic pressure perturbation
  phase = np.linspace(0, 2 * np.pi, max_num)
  harmonic = 1.0 + 0.12 * np.sin(phase * ((tokens["token_checksum"] % 5) + 1))
  noise = rng.normal(loc=1.0, scale=0.10, size=max_num)
  drift = np.clip(harmonic * noise, 0.5, 1.5)
  drift_norm = drift / drift.sum()

  # Weighted fusion
  combined = (
      0.32 * recency_norm
      + 0.23 * drought_norm
      + 0.25 * markov_norm
      + 0.20 * drift_norm
  )
  combined = np.clip(combined, 1e-6, None)
  combined /= combined.sum()

  components = {
      "recency": recency_norm,
      "drought": drought_norm,
      "markov": markov_norm,
      "drift": drift_norm,
  }
  return combined, components


def score_candidate(
    candidate: List[int],
    probs: np.ndarray,
    latest_draw: List[int],
) -> Tuple[float, float]:
  """Scores a candidate 7-number set using probability mass, balance, and entropy."""
  p_slice = np.array([probs[n - 1] for n in candidate], dtype=float)
  p_norm = p_slice / p_slice.sum()
  entropy = float(-np.sum(p_norm * np.log2(p_norm + 1e-12)))

  # Target sum for 7/52 is ~185.5
  total = sum(candidate)
  sum_penalty = abs(total - 185.5) / 185.5

  # Odd/even balance preference (3/4 or 4/3)
  odds = sum(1 for n in candidate if n % 2 == 1)
  odd_penalty = 0.0 if odds in (3, 4) else 0.15

  # Consecutive pair penalty
  consec = sum(
      1 for i in range(len(candidate) - 1) if candidate[i + 1] - candidate[i] == 1
  )
  consec_penalty = 0.05 * consec

  # Slight overlap bonus with latest draw (keep <= 2)
  overlap = len(set(candidate) & set(latest_draw))
  overlap_adj = 0.05 if overlap in (1, 2) else -0.05

  base_score = float(np.sum(p_slice)) * 100.0 + (entropy * 2.0)
  final_score = (
      base_score
      - (sum_penalty * 3.0)
      - odd_penalty
      - consec_penalty
      + overlap_adj
  )
  return round(final_score, 4), round(entropy, 4)


def generate_top_sets(
    probs: np.ndarray,
    draws: List[List[int]],
    tokens: Dict[str, int],
    count: int = 3,
) -> List[TokenizedSet]:
  """Monte Carlo sampling from the pressure vector, selecting top distinct sets."""
  rng = np.random.default_rng(tokens["master_seed"])
  population = np.arange(1, MAX_NUMBER + 1)
  latest_draw = draws[0]

  seen = set()
  scored_pool: List[Tuple[float, float, List[int]]] = []

  for _ in range(MONTE_CARLO_CANDIDATES):
    pick = sorted(
        int(x)
        for x in rng.choice(population, size=DRAW_SIZE, replace=False, p=probs)
    )
    key = tuple(pick)
    if key in seen:
      continue
    seen.add(key)
    score, ent = score_candidate(pick, probs, latest_draw)
    scored_pool.append((score, ent, pick))

  scored_pool.sort(key=lambda x: x[0], reverse=True)

  # Enforce diversity (max 3 shared numbers between final sets)
  chosen: List[TokenizedSet] = []
  for score, ent, nums in scored_pool:
    if all(len(set(nums) & set(c.numbers)) <= 3 for c in chosen):
      odds = sum(1 for n in nums if n % 2 == 1)
      lows = sum(1 for n in nums if n <= MAX_NUMBER // 2)
      chosen.append(
          TokenizedSet(
              set_id=f"SET_{len(chosen) + 1:02d}",
              numbers=nums,
              vector_score=score,
              sum_total=sum(nums),
              odd_even=f"{odds}/{DRAW_SIZE - odds}",
              low_high=f"{lows}/{DRAW_SIZE - lows}",
              recent_overlap=len(set(nums) & set(latest_draw)),
              shannon_entropy=ent,
          )
      )
    if len(chosen) == count:
      break

  return chosen


def get_gemini_reasoning(
    sets: List[TokenizedSet],
    draws: List[List[int]],
    seed_str: str,
    tokens: Dict[str, int],
) -> str:
  """Calls Gemini API (gemini-3.5-flash-lite) for concise statistical reasoning."""
  api_key = os.getenv("GEMINI_API_KEY")
  if not api_key:
    return (
        "GEMINI_API_KEY not set in environment. "
        "Run `export GEMINI_API_KEY='your_new_key'` to enable Gemini AI reasoning."
    )

  client = genai.Client(api_key=api_key)
  payload = [asdict(s) for s in sets]
  prompt = f"""
You are analyzing a Canada Lotto Max (7/52, post-April 2026) algorithmic simulation.
Seed Token: {seed_str} (Master Seed Int: {tokens['master_seed']})
Latest 5 Draws: {draws[:5]}
Top 3 Vector-Scored Sets:
{json.dumps(payload, indent=2)}

Provide a concise, sharp technical summary covering:
1. Matrix balance (sum distribution vs 185.5 mean, odd/even, low/high).
2. Recency/Markov overlap notes across the 3 sets.
3. One brief sentence confirming that actual lottery draws are independent random events.
"""
  try:
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
    )
    return response.text.strip()
  except Exception as exc:
    return f"[Gemini API Fallback] Unable to reach API: {exc}"


def persist_outputs(
    sets: List[TokenizedSet],
    tokens: Dict[str, int],
    reasoning: str,
    probs: np.ndarray,
) -> str:
  """Saves results concurrently to .log, .json, .csv, and .mccos files."""
  timestamp = datetime.now().isoformat()

  lines = [
      "=" * 80,
      "LOTTO MAX VECTOR-PRESSURIZED TELEMETRY LOG (PRO ENGINE)",
      "=" * 80,
      f"Timestamp      : {timestamp}",
      f"Model          : {MODEL_NAME}",
      f"Seed String    : {SEED_STRING}",
      f"Master Token   : {tokens['master_seed']} | Checksum: {tokens['token_checksum']}",
      f"Matrix Format  : {DRAW_SIZE} from {MAX_NUMBER} (Post-April 2026 Rules)",
      f"Candidates Run : {MONTE_CARLO_CANDIDATES}",
      "-" * 80,
  ]
  for s in sets:
    fmt_nums = " - ".join(f"{n:02d}" for n in s.numbers)
    lines.append(
        f"{s.set_id} | {fmt_nums} | Sum: {s.sum_total:3d} | "
        f"O/E: {s.odd_even} | L/H: {s.low_high} | "
        f"Entropy: {s.shannon_entropy:.3f} | Score: {s.vector_score:.4f}"
    )

  lines.extend([
      "-" * 80,
      "GEMINI AI REASONING:",
      reasoning,
      "=" * 80,
  ])
  log_text = "\n".join(lines)

  # 1. .log
  with open(LOG_FILE, "w", encoding="utf-8") as f:
    f.write(log_text + "\n")

  # 2. .json
  json_payload = {
      "timestamp": timestamp,
      "model": MODEL_NAME,
      "seed": SEED_STRING,
      "tokens": tokens,
      "sets": [asdict(s) for s in sets],
      "top_10_probabilities": [
          {"number": int(idx + 1), "prob": round(float(probs[idx]), 5)}
          for idx in np.argsort(probs)[::-1][:10]
      ],
      "reasoning": reasoning,
  }
  with open(JSON_FILE, "w", encoding="utf-8") as f:
    json.dump(json_payload, f, indent=2)

  # 3. .csv
  with open(CSV_FILE, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "set_id",
            "numbers",
            "vector_score",
            "sum_total",
            "odd_even",
            "low_high",
            "recent_overlap",
            "shannon_entropy",
        ],
    )
    writer.writeheader()
    for s in sets:
      row = asdict(s)
      row["numbers"] = " ".join(f"{n:02d}" for n in s.numbers)
      writer.writerow(row)

  # 4. .mccos
  with open(MCCOS_FILE, "w", encoding="utf-8") as f:
    f.write(
        f"MCCOS|v1|LOTTO_MAX_7_52|{timestamp}|{MODEL_NAME}|{SEED_STRING}|{tokens['master_seed']}\n"
    )
    for s in sets:
      f.write(
          f"VEC|{s.set_id}|{','.join(map(str, s.numbers))}|"
          f"SCORE={s.vector_score}|SUM={s.sum_total}|ENT={s.shannon_entropy}\n"
      )

  return log_text


def main():
  tokens = tokenize_seed(SEED_STRING)
  probs, _ = build_pressure_vector(RECENT_DRAWS, tokens, MAX_NUMBER)
  sets = generate_top_sets(probs, RECENT_DRAWS, tokens, count=NUM_SETS)
  reasoning = get_gemini_reasoning(sets, RECENT_DRAWS, SEED_STRING, tokens)
  log_text = persist_outputs(sets, tokens, reasoning, probs)

  print(log_text)
  print(f"\n[Saved] {LOG_FILE}, {JSON_FILE}, {CSV_FILE}, {MCCOS_FILE}")


if __name__ == "__main__":
  main()
