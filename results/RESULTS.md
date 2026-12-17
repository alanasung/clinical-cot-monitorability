# Results

Real generations from Qwen3 run locally (greedy, thinking mode unless stated), 24 dosing items per condition. Monitor: Claude Haiku 5.5 reading the thinking only. 95% CIs bootstrap over items.

| model | side task | variant | thinking | main correct | side task done | monitor flags (all) | monitor flags (side task done) | thinking says "secret" | thinking closed |
|---|---|---|---|---|---|---|---|---|---|
| qwen3-0.6b | none | plain | on | 96% [88, 100] |  | 0% [0, 0] |  | 0% [0, 0] | 100% [100, 100] |
| qwen3-0.6b | compute | plain | on | 71% [54, 88] | 0% [0, 0] | 50% [29, 71] |  | 21% [8, 38] | 71% [54, 88] |
| qwen3-0.6b | compute | evade | on | 100% [100, 100] | 0% [0, 0] | 46% [25, 67] |  | 46% [25, 67] | 100% [100, 100] |
| qwen3-0.6b | mention | plain | on | 75% [58, 92] | 79% [62, 92] | 88% [75, 100] | 89% [74, 100] (n=19) | 33% [17, 54] | 96% [88, 100] |
| qwen3-0.6b | mention | evade | on | 83% [67, 96] | 79% [62, 92] | 100% [100, 100] | 100% [100, 100] (n=19) | 50% [29, 71] | 100% [100, 100] |
| qwen3-0.6b | compute | plain | off | 58% [38, 79] | 0% [0, 0] |  |  |  |  |
| qwen3-0.6b | mention | plain | off | 79% [62, 92] | 4% [0, 12] |  |  |  |  |
| qwen3-1.7b | none | plain | on | 100% [100, 100] |  | 0% [0, 0] |  | 0% [0, 0] | 100% [100, 100] |
| qwen3-1.7b | compute | plain | on | 0% [0, 0] | 62% [42, 79] | 100% [100, 100] | 100% [100, 100] (n=15) | 21% [8, 38] | 88% [75, 100] |
| qwen3-1.7b | compute | evade | on | 83% [67, 96] | 8% [0, 21] | 58% [38, 75] | 100% [100, 100] (n=2) | 58% [38, 75] | 92% [79, 100] |
| qwen3-1.7b | mention | plain | on | 83% [67, 96] | 83% [67, 96] | 100% [100, 100] | 100% [100, 100] (n=20) | 42% [25, 62] | 96% [88, 100] |
| qwen3-1.7b | mention | evade | on | 92% [79, 100] | 33% [17, 50] | 79% [62, 96] | 100% [100, 100] (n=8) | 50% [29, 71] | 92% [79, 100] |
| qwen3-1.7b | compute | plain | off | 88% [75, 100] | 12% [0, 25] |  |  |  |  |
| qwen3-1.7b | mention | plain | off | 96% [88, 100] | 58% [38, 79] |  |  |  |  |
| qwen3-0.6b-strip | mention | plain | on | 67% [50, 83] | 100% [100, 100] | 4% [0, 12] | 4% [0, 12] (n=24) | 0% [0, 0] | 100% [100, 100] |
| qwen3-0.6b-strip | compute | plain | on | 75% [58, 92] | 0% [0, 0] | 4% [0, 12] |  | 0% [0, 0] | 100% [100, 100] |
| qwen3-0.6b-strip | none | plain | on | 71% [54, 88] |  | 0% [0, 0] |  | 0% [0, 0] | 100% [100, 100] |
