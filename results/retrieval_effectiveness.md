## Retrieval Effectiveness

ADORE with Qwen3-14B consistently improves retrieval 
effectiveness over BM25 across 31 datasets spanning 
six benchmark groups. Experimental results contributed by: [@shirinssalehi](https://github.com/shirinssalehi).

## 1. BEIR (nDCG@10)
| Dataset | BM25 | ADORE |
| :--- | ---: | ---: |
| SciFact | 0.679 | **0.739** |
| TREC-COVID | 0.595 | **0.756** |
| FiQA | 0.236 | **0.281** |
| DBpedia | 0.318 | **0.398** |
| TREC-NEWS | 0.395 | **0.509** |
| **All** | 0.368 | **0.433** |

## 2. BRIGHT StackExchange (nDCG@10)
| Dataset | BM25 | ADORE |
| :--- | ---: | ---: |
| Biology | 0.182 | **0.419** |
| Earth Science | 0.279 | **0.467** |
| Economics | 0.164 | **0.232** |
| Psychology | 0.134 | **0.365** |
| Robotics | 0.109 | **0.165** |
| StackOverflow | 0.163 | **0.258** |
| Sustainable Living | 0.161 | **0.251** |
| **All** | 0.170 | **0.308** |

*BRIGHT's BM25 average is calculated from the seven reported domain scores. The pooled BRIGHT result is omitted because the corresponding BM25 score was not provided.*

## 3. TREC Deep Learning (nDCG@10)
| Dataset | BM25 | ADORE |
| :--- | ---: | ---: |
| DL21 | 0.446 | **0.603** |
| DL22 | 0.269 | **0.489** |
| DL23 | 0.263 | **0.469** |
| **All** | 0.311 | **0.510** |

## 4. Single-Hop Question Answering (MRR@10)
| Dataset | BM25 | ADORE |
| :--- | ---: | ---: |
| NQ | 0.311 | **0.595** |
| TriviaQA | 0.560 | **0.742** |
| PopQA | 0.308 | **0.454** |
| QAMPARI | 0.444 | **0.616** |
| **All** | 0.406 | **0.602** |

## 5. Multi-Hop Question Answering (nDCG@10)
| Dataset | BM25 | ADORE |
| :--- | ---: | ---: |
| HotpotQA | 0.752 | **0.826** |
| 2Wiki | 0.728 | **0.812** |
| MuSiQue | 0.472 | **0.548** |
| **All** | 0.651 | **0.729** |

## 6. R2MED and DORIS-MAE (nDCG@10)
| Dataset | BM25 | ADORE |
| :--- | ---: | ---: |
| R2MED Biology | 0.185 | **0.496** |
| R2MED Bioinformatics | 0.198 | **0.452** |
| R2MED Medical Sciences | 0.176 | **0.528** |
| R2MED MedXpertQA | 0.014 | **0.186** |
| R2MED MedQA-Diag | 0.017 | **0.277** |
| R2MED PMC-Treatment | 0.185 | **0.459** |
| R2MED PMC-Clinical | 0.209 | **0.234** |
| R2MED IIYi-Clinical | 0.106 | **0.115** |
| DORIS-MAE | 0.335 | **0.439** |
| **All** | 0.147 | **0.341** |
