# Service machines on a schedule, or when they show wear?

*Personal portfolio project on public data. Not work for a client or employer.*

**Short answer: when they show wear.** On NASA's simulated engine data, a rule based on sensor readings cost 36% less than the best fixed schedule, with fewer breakdowns.

## Step 1. Predict how long an engine has left

Tested on 100 engines the model had never seen. "Cycles" are flights.

| Method | Average error | Error when under 50 cycles are left |
| --- | --- | --- |
| Age only | 25 cycles | 31 cycles |
| **Sensors** | **9 cycles** | **4 cycles** |

![Predictions](figures/predictions.png)

The sensor model is most accurate close to failure, which is when it matters. It was still too optimistic by 20 or more cycles for 5 of the 100 engines.

## Step 2. Turn it into a decision

A prediction saves nothing by itself, so three rules are compared. **A breakdown is assumed to cost 5 times a planned service.** Each rule was set on half the engines and scored on the other half, 200 times.

| Rule | Cost per 1,000 cycles | Breakdowns | Engine life used |
| --- | --- | --- | --- |
| Run until it fails | 24.2 | 100% | 100% |
| Fixed schedule (about every 134 cycles) | 8.3 | 3% | 68% |
| **Service when about 10 cycles are left** | **5.3** | **1%** | **95%** |

![Lifetimes](figures/survival.png)

Engines lasted from 128 to 362 cycles. A fixed schedule must protect the weakest engine, so it throws away a third of the life of the others.

**Does it depend on the cost guess?** Not much. The saving is 28% if a breakdown costs 2 times a service, and 36% if it costs 20 times.

## Limits

- **Simulated data**, one operating condition, one type of fault. Real machines are messier.
- It assumes service can happen within about 10 cycles. If parts take longer to arrive, the rule must trigger earlier.
- Sensors and their upkeep are treated as free.

## Run it

```bash
pip install -r requirements.txt
python maintenance.py    # under a minute
```

## Credits

Data: Saxena and Goebel, [CMAPSS Jet Engine Simulated Data](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data), NASA, set FD001.
