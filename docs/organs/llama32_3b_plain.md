16-32B k=1: llm=0.200  llm+organ=1.000  organ=1.000  random=0.200  llm exact=0.133  llm+organ exact=0.833  organ exact=0.800  random exact=0.033  llm_unparsed=0.433  llm_s=0.946  organ_ms=1.757
16-32B k=2: llm=0.133  llm+organ=1.000  organ=0.967  random=0.067  llm exact=0.033  llm+organ exact=0.400  organ exact=0.400  random exact=0.000  llm_unparsed=0.400  llm_s=0.998  organ_ms=2.617
16-32B k=3: llm=0.033  llm+organ=1.000  organ=0.900  random=0.000  llm exact=0.000  llm+organ exact=0.567  organ exact=0.400  random exact=0.000  llm_unparsed=0.400  llm_s=0.996  organ_ms=2.987
64-128B k=1: llm=0.333  llm+organ=1.000  organ=1.000  random=0.533  llm exact=0.200  llm+organ exact=0.733  organ exact=0.600  random exact=0.333  llm_unparsed=0.800  llm_s=2.947  organ_ms=3.400
64-128B k=2: llm=0.167  llm+organ=1.000  organ=1.000  random=0.000  llm exact=0.033  llm+organ exact=0.433  organ exact=0.400  random exact=0.000  llm_unparsed=0.733  llm_s=2.876  organ_ms=6.088
64-128B k=3: llm=0.033  llm+organ=0.933  organ=0.900  random=0.067  llm exact=0.000  llm+organ exact=0.300  organ exact=0.300  random exact=0.000  llm_unparsed=0.667  llm_s=2.661  organ_ms=8.024

| method | 16-32B k=1 | 16-32B k=2 | 16-32B k=3 | 64-128B k=1 | 64-128B k=2 | 64-128B k=3 |
|---|---|---|---|---|---|---|
| llm | 20.0 | 13.3 | 3.3 | 33.3 | 16.7 | 3.3 |
| llm+organ | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 93.3 |
| organ | 100.0 | 96.7 | 90.0 | 100.0 | 100.0 | 90.0 |
| random | 20.0 | 6.7 | 0.0 | 53.3 | 0.0 | 6.7 |
| llm exact | 13.3 | 3.3 | 0.0 | 20.0 | 3.3 | 0.0 |
| llm+organ exact | 83.3 | 40.0 | 56.7 | 73.3 | 43.3 | 30.0 |
| organ exact | 80.0 | 40.0 | 40.0 | 60.0 | 40.0 | 30.0 |
| random exact | 3.3 | 0.0 | 0.0 | 33.3 | 0.0 | 0.0 |
