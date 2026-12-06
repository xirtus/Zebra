16-32B k=1: llm=0.367  llm+organ=1.000  organ=1.000  random=0.167  llm exact=0.167  llm+organ exact=0.683  organ exact=0.717  random exact=0.083  llm_unparsed=0.417  llm_s=1.185  organ_ms=1.927
16-32B k=2: llm=0.217  llm+organ=1.000  organ=0.983  random=0.117  llm exact=0.067  llm+organ exact=0.617  organ exact=0.583  random exact=0.050  llm_unparsed=0.283  llm_s=1.334  organ_ms=2.324
16-32B k=3: llm=0.133  llm+organ=1.000  organ=0.917  random=0.050  llm exact=0.033  llm+organ exact=0.350  organ exact=0.217  random exact=0.017  llm_unparsed=0.267  llm_s=1.220  organ_ms=3.359
64-128B k=1: llm=0.200  llm+organ=1.000  organ=1.000  random=0.150  llm exact=0.050  llm+organ exact=0.717  organ exact=0.733  random exact=0.067  llm_unparsed=0.933  llm_s=2.565  organ_ms=4.128
64-128B k=2: llm=0.050  llm+organ=0.983  organ=0.967  random=0.067  llm exact=0.000  llm+organ exact=0.483  organ exact=0.517  random exact=0.017  llm_unparsed=0.900  llm_s=2.737  organ_ms=6.269
64-128B k=3: llm=0.033  llm+organ=1.000  organ=0.883  random=0.000  llm exact=0.000  llm+organ exact=0.467  organ exact=0.383  random exact=0.000  llm_unparsed=0.867  llm_s=2.736  organ_ms=9.454

| method | 16-32B k=1 | 16-32B k=2 | 16-32B k=3 | 64-128B k=1 | 64-128B k=2 | 64-128B k=3 |
|---|---|---|---|---|---|---|
| llm | 36.7 | 21.7 | 13.3 | 20.0 | 5.0 | 3.3 |
| llm+organ | 100.0 | 100.0 | 100.0 | 100.0 | 98.3 | 100.0 |
| organ | 100.0 | 98.3 | 91.7 | 100.0 | 96.7 | 88.3 |
| random | 16.7 | 11.7 | 5.0 | 15.0 | 6.7 | 0.0 |
| llm exact | 16.7 | 6.7 | 3.3 | 5.0 | 0.0 | 0.0 |
| llm+organ exact | 68.3 | 61.7 | 35.0 | 71.7 | 48.3 | 46.7 |
| organ exact | 71.7 | 58.3 | 21.7 | 73.3 | 51.7 | 38.3 |
| random exact | 8.3 | 5.0 | 1.7 | 6.7 | 1.7 | 0.0 |
